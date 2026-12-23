import os
from functools import cache
from itertools import zip_longest

from dotenv import load_dotenv
import chromadb
from rank_bm25 import BM25Okapi

from app.ranking import fuse, named_companies
from app.tokens import tokenize

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

# Similarity of the best passage in the index. Measured on this corpus with
# all-MiniLM-L6-v2: the 53 gold questions and the 15 comparison queries score 0.60
# or more, questions about something else entirely 0.23 to 0.44. The exception is the
# German Volkswagen 2024 report asked in English, at 0.50. In between also sits a
# question like "What does Tesla say about its battery supply chain?" (0.58), which
# three carmakers in the corpus almost answer. Below the first limit the model is
# not asked, below the second the memo carries a warning.
MIN_RELEVANCE = 0.47
LOW_CONFIDENCE = 0.60

client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_or_create_collection(
    name="dax_reports",
    metadata={"hnsw:space": "cosine"}
)

passage_index = client.get_or_create_collection(
    name="dax_passages",
    metadata={"hnsw:space": "cosine"}
)

_bm25_cache: dict[str, tuple[BM25Okapi, list[dict]]] = {}


def _where(company_filter: str | None, year_filter: str | None) -> dict | None:
    clauses = []
    if company_filter:
        clauses.append({"company": company_filter})
    if year_filter:
        clauses.append({"year": year_filter})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _get_bm25_index(company_filter: str | None, year_filter: str | None) -> tuple[BM25Okapi, list[dict]]:
    """BM25 catches the exact numbers, tickers and section headers that
    embeddings are weak on ("EBIT margin", "p.68") — built once per scope
    (company/year combination) and cached for the process lifetime, since
    the underlying report set doesn't change during a session."""
    key = f"{company_filter or '__all__'}::{year_filter or '__all__'}"
    if key not in _bm25_cache:
        where = _where(company_filter, year_filter)
        data = collection.get(where=where, include=["documents", "metadatas"])
        chunk_list = [
            {"id": _id, "text": doc, "meta": meta}
            for _id, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])
        ]
        tokenized = [tokenize(c["text"]) for c in chunk_list]
        _bm25_cache[key] = (BM25Okapi(tokenized), chunk_list)
    return _bm25_cache[key]


def _to_chunk(id_: str, text: str, meta: dict, score: float | None, via: str) -> dict:
    return {
        "id": id_,
        "text": text,
        "company": meta.get("company"),
        "year": meta.get("year"),
        "section": meta.get("section"),
        # Real word-level page range from pipeline/chunking.py (not the
        # linear chunk-index/total-chunks estimate the original pipeline
        # used) — approx_page is kept as the field name so every existing
        # consumer (llm.py, app.py, export.py) needs no signature change,
        # but the value itself is now exact, and end_page lets citation
        # checks verify against the chunk's real span instead of a fixed
        # +/-3 fudge factor.
        "approx_page": meta.get("approx_page"),
        "end_page": meta.get("end_page", meta.get("approx_page")),
        "page_breaks": meta.get("page_breaks"),
        "source": meta.get("source"),
        "score": score,
        "via": via,
    }


def _semantic(query: str, limit: int, where: dict | None) -> dict[str, float]:
    """Chunk id -> similarity of its best passage, best first."""
    if collection.count() and not passage_index.count():
        raise RuntimeError("The index has no passages yet. Run: python pipeline/ingest.py --passages")
    # Several of the closest passages can come from one chunk, so ask for more.
    n = min(limit * 6, passage_index.count() or 1)
    found = passage_index.query(query_texts=[query], n_results=n, where=where,
                                include=["metadatas", "distances"])
    best: dict[str, float] = {}
    for meta, distance in zip(found["metadatas"][0], found["distances"][0]):
        if meta["chunk_id"] not in best and len(best) < limit:
            best[meta["chunk_id"]] = round(1 - distance, 3)
    return best


def retrieve(query: str, n_results: int = 8, company_filter: str = None, year_filter: str = None) -> list[dict]:
    """The best chunks for a query, best first, from two searches that fail
    differently: by meaning over short passages, by keyword over whole chunks.

    A question that names several companies is searched once per company, so that
    one of them cannot take all the places.

    A cross-encoder used to re-rank the result. It made the search worse, because
    it reads 512 tokens and a chunk has about 1,040 (see README)."""
    if not company_filter:
        named = named_companies(query, get_companies())[:n_results]
        if len(named) > 1:
            share, extra = divmod(n_results, len(named))
            found = [_retrieve(query, share + (i < extra), c, year_filter) for i, c in enumerate(named)]
            return [c for tier in zip_longest(*found) for c in tier if c]
    return _retrieve(query, n_results, company_filter, year_filter)


def _retrieve(query: str, n_results: int, company_filter: str | None, year_filter: str | None) -> list[dict]:
    where = _where(company_filter, year_filter)
    limit = max(n_results * 4, 32)

    semantic = _semantic(query, limit, where)
    if not semantic or max(semantic.values()) < MIN_RELEVANCE:
        return []

    bm25, chunk_list = _get_bm25_index(company_filter, year_filter)
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:limit]
    keyword = [chunk_list[i]["id"] for i in order if scores[i] > 0]
    best = fuse(list(semantic), keyword, n_results)

    found = collection.get(ids=best, include=["documents", "metadatas"])
    stored = {id_: (doc, meta) for id_, doc, meta in zip(found["ids"], found["documents"], found["metadatas"])}
    in_keyword = set(keyword)
    chunks = []
    for id_ in best:
        doc, meta = stored[id_]
        via = "both" if id_ in semantic and id_ in in_keyword else "embedding" if id_ in semantic else "keyword"
        chunk = _to_chunk(id_, doc, meta, semantic.get(id_), via)
        chunk.pop("id")
        chunks.append(chunk)
    return chunks


@cache
def get_companies() -> list[str]:
    results = collection.get(include=["metadatas"])
    companies = sorted(set(m["company"] for m in results["metadatas"]))
    return companies


def get_years() -> list[str]:
    results = collection.get(include=["metadatas"])
    years = sorted(set(m["year"] for m in results["metadatas"] if m.get("year")))
    return years


def relevant_companies(query: str, n_results: int = 8, company_filter: str = None,
                        max_companies: int = 4) -> list[str]:
    """Distinct companies among the top retrieved chunks, ranked by their
    best-matching chunk — used by the eval harness (precision/recall against
    a gold set names companies, not chunks) rather than by the app itself,
    which reads chunk-level results directly."""
    chunks = retrieve(query, n_results=n_results, company_filter=company_filter)
    companies = []
    for c in chunks:
        if c["company"] not in companies:
            companies.append(c["company"])
    return companies[:max_companies]
