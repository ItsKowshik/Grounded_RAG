# grounded-rag-eval

A small retrieval-augmented question-answering system that answers only from a document set, cites its sources, refuses when the documents don't cover the question, and ships with an evaluation harness that measures all three.

The point of the repo is the evaluation, not the model. Most RAG demos show a chat box. This one asks how often the right document is retrieved, how often the system should have refused, and where it fails.

## What it does

```
question ──► evidence check ──► retrieve (BM25 + TF-IDF, rank fusion) ──► generate ──► validate citations
                 │ low                                                        │
                 └──► refuse                              extractive | Ollama | OpenAI-compatible
```

- **Retrieval:** BM25, TF-IDF and reciprocal rank fusion of both. An optional dense retriever (E5 via sentence-transformers) plugs into the same interface.
- **Generation:** an extractive baseline that cannot hallucinate, plus pluggable Ollama and OpenAI-compatible backends. The prompt tells the model to cite `[doc_id]` and to refuse when the context is silent.
- **Guardrails:** refusal when retrieval evidence is weak, removal of citations the model invented, and a lexical groundedness score per answer.
- **Interfaces:** CLI, FastAPI service, Docker image.
- **Evaluation:** Recall@1/3/5 and MRR at document level, answer-vs-refuse accuracy with the threshold tuned on a dev split and reported on a held-out test split.

## Quick start

```bash
pip install -r requirements-dev.txt
python -m pytest -q                          # 28 tests
python -m ragkit.cli ask "What is the rule of 72 used for?"
python -m ragkit.cli eval                    # writes results/eval.json
uvicorn ragkit.api:app --port 8000           # then POST /ask {"question": "..."}
```

Use a real LLM instead of the extractive baseline:

```bash
# local, through Ollama
RAG_GENERATOR=ollama OLLAMA_MODEL=llama3.2 python -m ragkit.cli ask "How do I cancel a direct debit?"

# any OpenAI-compatible endpoint
RAG_GENERATOR=openai OPENAI_API_KEY=... OPENAI_MODEL=gpt-4o-mini python -m ragkit.cli ask "..."
```

If the LLM call fails, the pipeline falls back to the extractive generator and flags `fell_back` in the response.

Use your own documents: put `.md` files in a folder (first `# ` line is the title) and set `RAG_DOCS=path/to/folder`. Add questions to a JSONL file (`{"id", "question", "gold_doc", "kind"}`, with `gold_doc: null` for questions the corpus cannot answer) and pass `--qa`.

## Data

`data/docs/` holds 14 short original explainers on personal-finance topics (compound interest, chargebacks, FX fees, phishing, overdrafts and so on), written for this repo.
`data/eval/qa.jsonl` holds 64 questions:

| kind | n | description |
|---|---|---|
| direct | 42 | wording close to the source document |
| paraphrase | 14 | little word overlap with the source |
| unanswerable | 8 | not covered by the corpus, should be refused |

## Results

Measured with `python -m ragkit.cli eval` on the data above.

Direct questions, n=42:

| retriever | recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|---|
| bm25 | 0.952 | 1.000 | 1.000 | 0.976 |
| tfidf | 0.952 | 1.000 | 1.000 | 0.976 |
| hybrid | 0.952 | 1.000 | 1.000 | 0.976 |

Paraphrased questions, n=14:

| retriever | recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|---|
| bm25 | 0.571 | 0.714 | 0.857 | 0.693 |
| tfidf | 0.571 | 0.786 | 0.857 | 0.699 |
| hybrid | 0.571 | 0.786 | 0.857 | 0.691 |

Refusal on the held-out test split (n=32, threshold 0.140 tuned on the dev split): accuracy 0.875, refusal precision 0.500, refusal recall 0.250, 1 question wrongly refused, 3 wrongly answered.

What the numbers say:

- Lexical retrieval is near perfect when the question reuses the document's words and drops sharply when it doesn't (recall@1 0.952 vs 0.571). That gap is the case for dense retrieval.
- Fusing BM25 and TF-IDF adds nothing here. They are both bag-of-words models and fail on the same questions.
- The refusal signal is weak. A TF-IDF similarity threshold catches clearly off-topic questions but lets through near-topic ones.

## Known failures

- `How do mortgages work for first-time buyers?` is answered with an irrelevant passage about compounding debt. The corpus mentions borrowing, so the evidence score clears the threshold. A similarity threshold cannot tell "related" from "answers the question".
- Paraphrased questions often miss at rank 1 because retrieval is lexical.
- The corpus is small and the eval set is small. Treat differences of a few points as noise, and the test split (32 questions, 4 unanswerable) as indicative, not conclusive.

## Not yet measured

- **Dense retrieval.** `DenseRetriever` (E5-small-v2) is implemented behind the same interface and is not in the results above because the model could not be downloaded when this was built. Run `pip install -r requirements-dense.txt && python -m ragkit.cli eval --dense` and add the rows to this README.
- **LLM backends.** The Ollama and OpenAI-compatible generators are unit-tested with mocked HTTP responses only, not against a live model. Groundedness is scored with a lexical proxy, not an LLM judge or human review.
- **Docker image.** The Dockerfile has not been built here.

## Next steps

1. Add the dense and hybrid-with-dense rows and compare against the lexical gap above.
2. Replace the TF-IDF refusal signal with a dense similarity score or an LLM judge, and re-measure refusal recall.
3. Add an answer-level metric: keyword or LLM-judge faithfulness on a labelled subset.

## Layout

```
ragkit/        corpus, retrievers, generate, pipeline, evalkit, api, cli
data/docs/     14 source documents
data/eval/     qa.jsonl
tests/         28 tests (retrieval, fusion, metrics, citations, fallback, API)
results/       eval.json from the last run
```

MIT licence.
