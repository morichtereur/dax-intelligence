.PHONY: install ingest run test eval-pages eval-pages-full eval-figures eval-answers eval-retrieval eval-grounding dashboard dashboard-recheck dashboard-rerender

VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

install:  ## Create the venv and install runtime + dev dependencies
	python3 -m venv $(VENV)
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -r requirements.txt -r requirements-dev.txt

ingest:  ## Chunk and index every PDF in data/raw/
	$(PY) pipeline/ingest.py

run:  ## Launch the Streamlit app
	$(VENV)/bin/streamlit run app/app.py

test:  ## Unit tests — synthetic fixtures, no API key or real reports needed
	$(VENV)/bin/pytest tests/ -q

eval-pages:  ## Page-level hit@k / MRR, keyword lane only (free, no index needed)
	$(PY) eval/eval_pages.py

eval-pages-full:  ## Page-level hit@k / MRR through the app's own retriever (free, needs the index)
	$(PY) eval/eval_pages.py --full

eval-figures:  ## Share of wrong figures the citation check catches (free, needs data/raw/)
	$(PY) eval/eval_figures.py

eval-answers:  ## Answers to the gold questions, checked by code — calls the configured model
	$(PY) eval/eval_answers.py

eval-retrieval:  ## precision@k / recall@k against eval/gold_queries.json (free, local)
	$(PY) eval/eval_retrieval.py

eval-grounding:  ## Citation grounding + faithfulness judge — COSTS REAL API CALLS
	$(PY) eval/eval_grounding.py

dashboard:  ## Record runs against the real index into dashboard.html — COSTS REAL API CALLS
	$(PY) scripts/build_dashboard.py

dashboard-recheck:  ## Run the current citation check over the recorded answers — free, needs data/raw/
	$(PY) scripts/build_dashboard.py --recheck

dashboard-rerender:  ## Rebuild dashboard.html from the recorded runs — free, no index or key needed
	$(PY) scripts/build_dashboard.py --from-cache
