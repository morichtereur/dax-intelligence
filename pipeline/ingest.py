import os
import hashlib
import sys
from pathlib import Path
from dotenv import load_dotenv
import chromadb

sys.path.insert(0, str(Path(__file__).parent))
from pdf_utils import extract_text_by_page, get_original_page_offset, resaved_by_macos
from chunking import detect_section, chunk_pages, passages

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
OCR_CACHE = Path(__file__).parent.parent / "data" / "ocr_cache"

client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_or_create_collection(
    name="dax_reports",
    metadata={"hnsw:space": "cosine"}
)

# What the semantic search reads. The chunk itself is what the model is given.
passage_index = client.get_or_create_collection(
    name="dax_passages",
    metadata={"hnsw:space": "cosine"}
)


def index_passages(source: str, chunk_ids: list[str], docs: list[str], metas: list[dict]) -> int:
    ids, texts, owners = [], [], []
    for chunk_id, doc, meta in zip(chunk_ids, docs, metas):
        for i, text in enumerate(passages(doc)):
            ids.append(f"{chunk_id}_{i}")
            texts.append(text)
            owners.append({"chunk_id": chunk_id, "company": meta["company"],
                           "year": meta["year"], "source": source})
    passage_index.delete(where={"source": source})
    for i in range(0, len(ids), 2000):
        passage_index.upsert(ids=ids[i:i + 2000], documents=texts[i:i + 2000], metadatas=owners[i:i + 2000])
    return len(ids)


def index_missing_passages() -> None:
    """Add passages for reports indexed before they existed, without reading PDFs."""
    done = {m["source"] for m in passage_index.get(include=["metadatas"])["metadatas"]}
    everything = collection.get(include=["metadatas"])["metadatas"]
    for source in sorted({m["source"] for m in everything} - done):
        data = collection.get(where={"source": source}, include=["documents", "metadatas"])
        n = index_passages(source, data["ids"], data["documents"], data["metadatas"])
        print(f"  {source}: {n} passages")


def shifted(breaks: str, by: int) -> str:
    return " ".join(f"{int(p) + by}:{i}" for p, i in (b.split(":") for b in breaks.split()))


def add_page_breaks() -> None:
    """Page breaks for an index built before they were kept. Reads the PDFs, computes no
    embeddings, and touches a report only if its text still is what was indexed."""
    for pdf in sorted(RAW_DIR.glob("*.pdf")):
        data = collection.get(where={"source": pdf.name}, include=["documents", "metadatas"])
        order = sorted(range(len(data["ids"])), key=lambda i: data["metadatas"][i]["chunk_index"])
        if not order or all(m.get("page_breaks") for m in data["metadatas"]):
            continue
        chunks = chunk_pages([p for p in extract_text_by_page(pdf, OCR_CACHE) if p["text"].strip()])
        if [c["text"] for c in chunks] != [data["documents"][i] for i in order]:
            print(f"  {pdf.name}: text differs from the index, left as it is. Ingest it again.")
            continue
        by = get_original_page_offset(pdf) - 1
        collection.update(
            ids=[data["ids"][i] for i in order],
            metadatas=[{**data["metadatas"][i], "page_breaks": shifted(c["page_breaks"], by)}
                       for i, c in zip(order, chunks)],
        )
        print(f"  {pdf.name}: {len(chunks)} chunks")


def ingest_pdf(pdf_path: Path):
    parts = pdf_path.stem.split("_")
    company = parts[0]
    year = parts[-1]

    print(f"Ingesting {pdf_path.name}...")
    if resaved_by_macos(pdf_path):
        print("  NOTE: this PDF was saved again by macOS, which can break its fonts. Use the original download.")
    pages = extract_text_by_page(pdf_path, OCR_CACHE)

    n_ocr = sum(p["method"] == "ocr" for p in pages)
    n_lost = sum(p["method"] == "unreadable" for p in pages)
    if n_ocr:
        print(f"  {n_ocr} pages had an unreadable text layer and were OCRed")
    if n_lost:
        print(f"  WARNING: {n_lost} of {len(pages)} pages are unreadable and were NOT indexed. "
              f"Install tesseract and poppler (brew install tesseract poppler), then re-run.")
    pages = [p for p in pages if p["text"].strip()]

    if not pages:
        print(f"  WARNING: No text extracted — may be scanned/image PDF")
        return

    total_pages = pages[-1]["page"]
    # 1 for a normal, untrimmed report; >1 only if this file was produced by
    # trim_pdf.py, in which case it recovers the real page this trimmed
    # file's page 1 corresponds to in the original filing.
    offset = get_original_page_offset(pdf_path)
    chunks = chunk_pages(pages)

    ids, docs, metas = [], [], []
    for i, chunk in enumerate(chunks):
        chunk_id = hashlib.md5(f"{pdf_path.name}_{i}".encode()).hexdigest()
        section = detect_section(chunk["text"])

        ids.append(chunk_id)
        docs.append(chunk["text"])
        metas.append({
            "company": company,
            "year": year,
            "chunk_index": i,
            "total_chunks": len(chunks),
            # real page range this chunk's text actually spans (word-level
            # page tracking, not a linear chunk-index/total-chunks guess),
            # shifted by the file's own offset so citations always point at
            # the original report's printed pagination.
            "approx_page": chunk["start_page"] + offset - 1,
            "end_page": chunk["end_page"] + offset - 1,
            "page_breaks": shifted(chunk["page_breaks"], offset - 1),
            "section": section,
            "source": pdf_path.name
        })

    # Re-ingesting can yield fewer chunks than before; drop the old ones so no
    # stale chunk outlives the text it came from.
    collection.delete(where={"source": pdf_path.name})
    collection.upsert(documents=docs, ids=ids, metadatas=metas)
    index_passages(pdf_path.name, ids, docs, metas)
    if offset > 1:
        print(f"  → {len(chunks)} chunks | {total_pages} local pages "
              f"(original report pages {offset}-{offset + total_pages - 1}) | {company} {year}")
    else:
        print(f"  → {len(chunks)} chunks | {total_pages} pages | {company} {year}")

if __name__ == "__main__":
    if "--passages" in sys.argv:
        index_missing_passages()
        sys.exit()
    if "--page-breaks" in sys.argv:
        add_page_breaks()
        sys.exit()
    print(f"Looking for PDFs in: {RAW_DIR.resolve()}\n")
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    print(f"Found {len(pdfs)} PDFs: {[p.name for p in pdfs]}\n")

    if not pdfs:
        print("No PDFs found — check path above")
    else:
        failed = []
        for pdf in pdfs:
            try:
                ingest_pdf(pdf)
            except Exception as e:
                print(f"  ERROR skipping {pdf.name}: {e}")
                failed.append(pdf.name)
        print(f"\n✓ Done. Total chunks in ChromaDB: {collection.count()}")
        if failed:
            print(f"  Failed: {failed}")
