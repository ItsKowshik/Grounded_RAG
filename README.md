#   Grounded-RAG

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
python -m pytest -q                          # 55 tests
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

Values are the mean with a 95% bootstrap interval in brackets (1,000 resamples of the questions, fixed seed).

Direct questions, n=42:

| retriever | recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|---|
| bm25 | 0.952 [0.88, 1.00] | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 0.976 [0.94, 1.00] |
| tfidf | 0.952 [0.88, 1.00] | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 0.976 [0.94, 1.00] |
| hybrid | 0.952 [0.88, 1.00] | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 0.976 [0.94, 1.00] |

Paraphrased questions, n=14:

| retriever | recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|---|
| bm25 | 0.571 [0.29, 0.79] | 0.714 [0.43, 0.93] | 0.857 [0.64, 1.00] | 0.693 [0.50, 0.88] |
| tfidf | 0.571 [0.29, 0.79] | 0.786 [0.57, 1.00] | 0.857 [0.64, 1.00] | 0.699 [0.52, 0.88] |
| hybrid | 0.571 [0.29, 0.79] | 0.786 [0.57, 1.00] | 0.857 [0.64, 1.00] | 0.691 [0.50, 0.88] |

Refusal on the held-out test split (n=32, threshold 0.140 tuned on the dev split): accuracy 0.875, refusal precision 0.500, refusal recall 0.250, 1 question wrongly refused, 3 wrongly answered.

What the numbers say:

- Lexical retrieval is near perfect when the question reuses the document's words and drops sharply when it doesn't (recall@1 0.952 vs 0.571). That gap is the case for dense retrieval.
- Fusing BM25 and TF-IDF adds nothing here. They are both bag-of-words models and fail on the same questions. With 14 paraphrased questions the intervals are wide (recall@1 runs from about 0.29 to 0.79) and overlap completely across the three retrievers, so the small differences between them are not evidence of anything.
- The refusal signal is weak. A TF-IDF similarity threshold catches clearly off-topic questions but lets through near-topic ones.

## Answer judge (faithfulness)

`ragkit/judge.py` adds an answer-level check next to the lexical groundedness score. A judge reads the question, the answer and the retrieved sources and says whether every claim is supported.

- `LexicalJudge`: no model. An answer is faithful when its sentences' content words appear in the sources.
- `LLMJudge`: asks a chat model for a JSON verdict (`{"faithful": true|false, "reason": "..."}`). The model call is injected, with Ollama and OpenAI-compatible backends provided. Unparseable replies and failed calls are reported as `None` and counted separately, never scored as a pass or a fail.

The judge is graded too, because an unchecked judge is just another opinion. `python -m ragkit.cli judge` takes each answered question and scores two things: the pipeline's real answer, which should be called faithful, and a planted answer (the answer to a different question, paired with this question's sources), which should be called unfaithful.

Measured with the lexical judge on the 64-question set (55 answered):

| check | result |
|---|---|
| real answers called faithful | 55 of 55 (1.00) |
| planted answers caught | 48 of 55 (0.87) |
| unparsed verdicts | 0 |

The real-answer result is expected: the extractive generator copies sentences from its sources, so it passes by construction. The planted result is the informative one, and a lexical check misses 13% of them, mostly where the wrong answer shares vocabulary with the right sources. The LLM judge has been tested with scripted replies only (prompt content, JSON parsing, failure handling). It has not been run against a live model.

## Tool-using agent (LangGraph)

`ragkit/agent.py` wraps the pipeline in a small LangGraph graph: plan, act (repeated while steps remain), finish. Two tools are available: `search_docs` (the cited RAG answer or a refusal) and `compound_interest` (a calculator, so numbers are computed and not guessed).

```bash
pip install -r requirements-agent.txt
python -m ragkit.cli agent "What is compound interest, and what would \$1,000 at 5% become after 10 years?"
```

The default planner is rule-based, so the graph runs with no model. `LLMPlanner` takes a chat function instead, validates the plan it returns (known tools only, at most two steps, arguments present) and falls back to a plain document search when the reply is invalid. A tool error is returned as an observation and does not crash the graph. The LLM planner is tested with scripted replies only, and the agent is small by design: it shows the graph structure and tool boundary, and it is not a general-purpose agent.

## Deploying

`deploy/azure/README.md` has the Azure Container Apps commands, and `.github/workflows/deploy-azure.yml` runs them on manual trigger. Neither has been run, so this repository makes no claim to be deployed on Azure.

## Known failures

- `How do mortgages work for first-time buyers?` is answered with an irrelevant passage about compounding debt. The corpus mentions borrowing, so the evidence score clears the threshold. A similarity threshold cannot tell "related" from "answers the question".
- Paraphrased questions often miss at rank 1 because retrieval is lexical.
- The corpus is small and the eval set is small. Treat differences of a few points as noise, and the test split (32 questions, 4 unanswerable) as indicative, not conclusive.

## Not yet measured

- **Dense retrieval.** `DenseRetriever` (E5-small-v2) is implemented behind the same interface and is not in the results above because the model could not be downloaded when this was built. Run `pip install -r requirements-dense.txt && python -m ragkit.cli eval --dense` and add the rows to this README.
- **LLM backends.** The Ollama and OpenAI-compatible generators, the LLM judge and the LLM planner are tested with mocked replies only, not against a live model. The lexical judge is the only judge that has been measured.
- **Docker image and Azure.** The Dockerfile has not been built here (no Docker daemon was available), and nothing has been deployed to Azure.

## Next steps

1. Add the dense and hybrid-with-dense rows and compare against the lexical gap above.
2. Replace the TF-IDF refusal signal with a dense similarity score or an LLM judge, and re-measure refusal recall.
3. Run the LLM judge against a live model and compare it with the lexical judge on the planted answers.
4. Build the image, deploy it with the Azure instructions, and record the result.

## Layout

```
ragkit/        corpus, retrievers, generate, pipeline, evalkit, judge, agent, api, cli
deploy/azure/  Azure Container Apps instructions (not yet run)
data/docs/     14 source documents
data/eval/     qa.jsonl
tests/         55 tests (retrieval, fusion, metrics, citations, fallback, API, judge, agent)
results/       eval.json and judge.json from the last runs
```

MIT licence.
