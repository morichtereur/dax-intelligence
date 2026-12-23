# DAX Intelligence

[![Tests](https://github.com/morichtereur/dax-intelligence/actions/workflows/test.yml/badge.svg)](https://github.com/morichtereur/dax-intelligence/actions/workflows/test.yml)

**Ask questions across 30 annual reports from 15 DAX companies and get a short memo in which code has checked every citation: the page was really retrieved, and the cited figure really stands on it. If the model names the wrong page of an excerpt, code corrects the number.**

### [Read recorded answers](https://morichtereur.github.io/dax-dashboard/)

The app itself is not hosted, because it needs the reports and an index of them.

## Results

**Search.** 53 questions, each with one answer printed in one report. A hit means the right report's passage with that answer comes back.

| | first | top 3 | top 8 | MRR |
|---|---|---|---|---|
| Company and year selected, with re-ranker | 0.40 | 0.72 | 0.91 | 0.57 |
| Company and year selected, now | **0.62** | **0.83** | **0.98** | **0.73** |
| Whole corpus, with re-ranker | 0.17 | 0.51 | 0.83 | 0.37 |
| Whole corpus, now | **0.42** | **0.74** | **0.92** | **0.59** |

The full search had never been scored before, and it turned out to be worse than its keyword half alone (0.51 in first place). [Three reasons](#what-was-wrong-with-the-search)

**Answers.** The same 53 questions asked with company and year selected, gpt-oss-120b on Databricks Free Edition:

| | |
|---|---|
| Right answers | **52 of 53** |
| Wrong, and flagged by the citation check | 0 |
| Wrong, and not flagged | 1 |
| Right, but flagged | 3 |

The wrong one gives the net sales of a part of Merck KGaA instead of the group. The figure is on the cited page, so the check cannot object. In the run itself two right answers counted as declined, because the model wrote its source in a form the code did not recognise. I extended the code and checked the recorded answers again. The model varies between runs, so one or two answers can change. [Every answer](eval/results/answers_databricks-gpt-oss-120b.json)

**Right page.** How many of the right answers cite a page that prints the answer, looked up in the reports themselves:

| | page as the model gave it | after correction by code |
|---|---|---|
| 53 questions, 52 right | 28 | **48** |
| Unseen reports, 13 right | 10 | **12** |

An excerpt spans two or three pages, and the model often names the first. The old check allowed one page of difference, so it did not notice. Code now looks up which page prints the figure and corrects the citation (`exact_pages` in `app/llm.py`). Four of the five that remain have a name or a year as their answer, and only figures are looked up. In the fifth the model rewrote a figure in a way the check does not accept. This was measured on the recorded answers, without asking the model again.

**Unseen reports.** Siemens, Infineon and Siemens Energy published their 2026 reports after the search was finished. I [fixed the rules](eval/holdout_2026.md) before reading them and the [15 questions](eval/gold_2026.json) before the run. Nine questions come from pages drawn at random. One run, same model:

| | |
|---|---|
| Right answers on unseen reports | **13 of 15** |
| Declined | 2 |
| Wrong | 0 |

- **Both declined questions had been found and lost again.** Keyword search ranked the right page first. The combined ranking prefers passages that both searches find, so it fell out of the top eight. The first hit of each search is now always kept, and the same questions give [15 of 15](eval/results/answers_2026_repaired_databricks-gpt-oss-120b.json). That repair was made knowing the questions, so 13 of 15 stays the result. Searching all reports at once, one of the 15 now drops out of the top eight.

[Every answer](eval/results/answers_2026_databricks-gpt-oss-120b.json)

**Citation check.** 3,000 figures quoted from the 30 reports, then the same figures with one digit changed:

| | |
|---|---|
| True figures accepted | 100% |
| Changed figures caught | 90% (before: 0%) |

The check used to confirm the page and not the claim. One answer recorded in August said a program cost "roughly €350 million" and was shown as verified. The figure is on none of the cited pages; the model had apparently added it up. Most changed figures that still pass are short ones like "5%", which often stand somewhere else on the same page.

## What was wrong with the search

- **Most of the text was invisible.** Reports were cut into chunks of 800 words, about 1,040 tokens. The embedding model reads 256 and ignores the rest without a warning. Semantic search now works on passages of 160 words, and each points back to its chunk.
- **The re-ranker made it worse.** It reads 512 tokens, so it judged half a chunk. It is gone, and with it the dependency on PyTorch. Both searches are combined by rank instead (reciprocal rank fusion).
- **The order was overwritten.** After ranking, results were sorted by similarity score again. Keyword hits have none, so they always came last.

- **One company took all the places.** "How do Siemens and SAP frame their AI investment strategy?" returned eight excerpts from SAP. A question that names several companies is now searched once per company.

## What was wrong with the PDFs

**Two reports had been indexed as gibberish.** For BASF 2024 and Mercedes-Benz 2024, pypdf returned `9ig]bYgg IYj]Yk` where the page prints words, and nothing raised an error. All 8 questions on those two reports failed. The company-level eval could not see it, because each company's other year still answered. I added a readability check for every page and read 950 pages by OCR.

**A third report was damaged in its figures only.** On 153 of 434 pages of BMW 2025 the digits came back as `/one.tf/zero.tf`. The words were fine, so the check let them pass. I noticed because an answer claimed that BMW discloses no investment amounts.

**The cause was my own copy.** macOS had saved the files again when I stored them, which re-encoded their fonts. The files these three companies publish are readable on every page. With them in place, OCR is needed for 31 of about 11,400 pages. Seventeen other reports are still macOS copies, without damage that a scan of all pages could find. The ingest now also recognises digits returned by name and warns about PDFs that macOS has saved again.

## Limits

- **Damage is detected by its typical signs.** Unreadable words, digits returned by name and wrong characters are found. A single wrong figure in a table would not be.
- **A name has no page check.** "Fit for Growth" or "KPS Capital Partners" keep the page the model gave, as long as it was among the excerpts.
- **One model.** The answers were always asked with company and year selected.
- **The 53 questions are not independent.** I wrote them while fixing these problems and compared search variants on them. The 15 on unseen reports are independent, but few.
- **A figure from the wrong year passes.** The check looks for the number, not for its meaning. If the page prints this year's and last year's dividend, both count as found.
- **One German report.** The Volkswagen 2024 file is the German edition. An English question finds it with the company selected, not across all reports.
- **Scores move with the PDF library.** Another pypdf version extracts slightly different text, which shifts one or two questions.

## What it does

- Query 15 DAX companies across two fiscal years at once
- Get answers with company and page citations, checked before they are shown
- Compare how companies frame the same topic, or how one company's framing changed over a year
- Filter by company, fiscal year, or query across everything at once
- Click a citation's page number to open the source PDF at that exact page
- Export any answer as a print-ready PDF memo

**Example queries:**
- "How do Siemens and SAP frame their AI investment strategy?"
- "Which companies disclosed structural cost reduction programs?"
- "What do CFOs say about macroeconomic risks in 2025?"
- "How did Munich Re's view on geopolitical risk change between 2024 and 2025?"

## How it works

```mermaid
flowchart LR
    A["PDF reports"] --> B["Readable?<br/>otherwise OCR"]
    B --> C["Chunks with<br/>real page numbers"]
    C --> D["Keyword search<br/>BM25, whole chunks"]
    C --> E["Semantic search<br/>passages of 160 words"]
    D --> F["Combine<br/>by rank"]
    E --> F
    F --> G{"Close enough?"}
    G -->|no| H["Model is not asked"]
    G -->|yes| I["Model writes<br/>and cites"]
    I --> J["Check pages<br/>and figures"]
```

- **No support, no answer.** Questions the reports cover score 0.60 or more in similarity, unrelated ones 0.44 or less. Below 0.47 the model is never asked, below 0.60 the memo carries a warning.
- **Citations are checked by code**, not by a second model: `app/llm.py` for the page, `app/figures.py` for the figures. What fails is marked in the text, with the reason.
- **Page numbers are real.** Each chunk keeps the page every word came from.
- **The model is configuration.** Anthropic, AWS Bedrock or Databricks behind one interface (`app/provider.py`).

**Why not send whole PDFs through a citations API?** That is more precise per citation. It also requires trimming every report by hand first, because PDF input is capped at 600 pages. Here a new report only has to be dropped into a folder.

## Companies covered (FY2024 & FY2025)

Allianz · BASF · Bayer · Beiersdorf · BMW · DHL · Henkel · Infineon · Mercedes-Benz · Merck KGaA · Munich Re · SAP · Siemens · Siemens Energy · Volkswagen

## Quickstart

    git clone https://github.com/morichtereur/dax-intelligence
    cd dax-intelligence
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env
    brew install tesseract poppler        # OCR for reports with a broken text layer
    # Add PDF reports to data/raw/ named Company_Report_YYYY.pdf
    python3 pipeline/ingest.py        # an older index: add --page-breaks once
    streamlit run app/app.py

## Eval

    pip install -r requirements-dev.txt
    pytest tests/                     # no key, index or report needed
    make eval-pages-full              # search, needs the index
    make eval-figures                 # citation check, needs the reports
    make eval-answers                 # 53 answers, calls the configured model
    python eval/eval_answers.py --recheck eval/results/answers_databricks-gpt-oss-120b.json   # pages and check only, no model
    python eval/eval_answers.py --gold eval/gold_2026.json   # the 15 on the 2026 reports

For Databricks, install `requirements-databricks.txt` and set `LLM_PROVIDER=databricks` and `GENERATION_MODEL=databricks-gpt-oss-120b`. Its Free Edition is enough.

## Stack

Python, ChromaDB (all-MiniLM-L6-v2), BM25, Anthropic API, AWS Bedrock, Databricks, Streamlit, pypdf, tesseract, reportlab

MIT licence. Built by [Moritz Richter](https://www.linkedin.com/in/moritz-richter-28297119a/) · Finance & Strategy Consultant · Zürich · [Portfolio](https://morichtereur.github.io/)
