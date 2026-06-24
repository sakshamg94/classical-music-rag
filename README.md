# Classical Music RAG 🎶

> **rāga** (*rāgam* in Carnatic music) — a melodic framework in Indian classical
> music: a set of notes with rules for ascent, descent, and ornamentation that
> together evoke a particular mood. The 72 *melakarta* ragas are the parents from
> which thousands of derived *janya* ragas grow.
>
> *Oh no — I was going to talk about RAGs (retrieval-augmented generation)… but
> let's mix the two ;)*

A compact, **provider-agnostic RAG reference implementation** built to develop
first-principles depth in two things that separate a production retrieval system
from a demo: **retrieval design** and **evaluation infrastructure** — with a
corpus of *ragas* so the two senses of the word share one repo.

The corpus is a set of Wikipedia articles on Carnatic (South Indian classical)
music — composers (the Trinity and major vocalists), ragas, and janya ragas —
chosen because they are dense in the entity types the system filters on (Person,
Location, Year).

> The point of this project is not the corpus. It is to implement, from scratch,
> the pieces most RAG tutorials skip: hybrid retrieval with rank fusion, an
> optional cross-encoder reranker, entity-constrained retrieval, and — the
> centerpiece — a **three-layer evaluation harness** that measures retrieval and
> generation quality *separately*, plus online health metrics. These are the
> metrics RAGAS automates; here they are implemented by hand so the behavior is
> inspectable and the tradeoffs are measured rather than assumed.

## Runs out of the box, no API key

Ingestion, structure-aware chunking, BM25 retrieval, and **every retrieval
metric** run with zero credentials:

```bash
pip install -r requirements.txt
python eval/run_eval.py          # BM25 retrieval + Recall@k / Precision@k / MRR
pytest -q                        # 10 invariant + metric tests
```

Add an API key (any OpenAI-compatible endpoint) to enable dense/hybrid
retrieval, answer generation, and the LLM-judged generation metrics:

```bash
cp .env.example .env             # fill in RAG_API_KEY, RAG_BASE_URL, models
python eval/run_eval.py          # now runs hybrid retrieval + generation
```

## Architecture

```
INGEST (offline):  MediaWiki API → structure-aware chunking → [dense vectors + BM25 index]
QUERY  (online):   entity filter → hybrid retrieve (dense+BM25, RRF) → rerank(optional)
                   → threshold → grounded generation (refuse if unsupported) → cite sources
```

| Stage | Implementation | Key decision |
|---|---|---|
| Ingestion | `ingest.py` — MediaWiki API, not HTML scraping | Structured wikitext; drop boilerplate sections |
| Chunking | section-level, leaf headings only | Respects author structure; avoids nested-section duplication |
| Embedding | `embed.py` — batched, L2-normalized, content-hash cached | Cosine = dot product; never re-embed unchanged text |
| Index | `index.py` — in-memory numpy + from-scratch BM25 (formula below) | Brute-force is correct at this scale; ANN is documented, not premature |
| Retrieval | `retrieve.py` — dense / hybrid+RRF, entity filter, reranker hook | Filter **before** ranking; fuse ranks not scores |
| Generation | `generate.py` — grounded, few-shot, structured JSON | Answer only from context; refuse with `None` otherwise |
| Eval | `eval/` — three layers, metrics from scratch | Retrieval measured separately from generation |

The lexical scorer is **Okapi BM25**, implemented from scratch in `index.py` for
a query term $t$ in document $d$ (with term frequency $f(t,d)$, document length
$|d|$, average length $\text{avgdl}$, and $N$ documents, $n_t$ of which contain
$t$):

$$\text{BM25}(d, q) = \sum_{t \in q} \text{IDF}(t)\cdot
\frac{f(t,d)\,(k_1 + 1)}{f(t,d) + k_1\!\left(1 - b + b\,\dfrac{|d|}{\text{avgdl}}\right)},
\quad
\text{IDF}(t) = \ln\!\frac{N - n_t + 0.5}{n_t + 0.5} + 1$$

with defaults $k_1 = 1.5$ (term-frequency saturation) and $b = 0.75$
(length normalization).

## Why these choices (the production-grade reasoning)

**Hybrid retrieval + RRF.** Dense embeddings catch paraphrases; BM25 catches
exact tokens — a raga name, a year, a proper noun — that a single fixed-size
embedding can blur. Similarity itself is cosine, which on L2-normalized vectors
reduces to a dot product:

$$\text{cosine}(q, d) = \frac{q \cdot d}{\lVert q\rVert\,\lVert d\rVert}
\;\xrightarrow[\text{normalized}]{}\; q \cdot d.$$

The two rankings are fused with **reciprocal rank fusion**, which needs no score
calibration because BM25 scores and cosine similarities live on incomparable
scales — fusing *ranks* sidesteps that entirely:

$$\text{RRF}(d) = \sum_{r \in \text{rankers}} \frac{1}{k + \text{rank}_r(d)},
\qquad k = 60 \text{ (default damping constant).}$$

A document ranked highly by *both* retrievers scores above one that only one
retriever liked.

**Filter before rank (ACL analogy).** Entity filters are this project's stand-in
for per-user ACL filtering at retrieval time — the single most forgotten
production RAG requirement. Filtering happens *before* ranking so the system
ranks within the eligible pool and can still return `k` results, instead of
post-filtering a top-k down to nothing. The filter is a hard invariant, tested in
`tests/test_filters.py`: **no filtered result may lack the requested entities.**

**Substring filter — and its honest limits.** Matching is case-insensitive
substring: simple, explainable, zero-dependency. Its failure modes are real
(type confusion, word boundaries, aliases like "PRC" vs "China") and the upgrade
path is documented: NER or LLM entity-tagging at index time, stored as typed
metadata.

**Refusal is first-class.** Unanswerable questions are handled twice: a
similarity threshold drops weak retrievals, and the generator is instructed —
and shown a few-shot refusal example — to answer `None` when context is
insufficient. Defense in depth; neither layer alone is reliable.

## Evaluation: the centerpiece

RAG failures are usually *retrieval* failures wearing a generation costume, so
the harness measures the two stages **separately**. All metrics are implemented
from first principles in `eval/metrics.py`.

### Metric structure at a glance

| Layer | Metric | Needs | Range | Implemented in |
|---|---|---|---|---|
| Retrieval | Recall@k | labeled relevant chunk | [0, 1] | `metrics.recall_at_k` |
| Retrieval | Precision@k | labeled relevant chunk | [0, 1] | `metrics.precision_at_k` |
| Retrieval | MRR | labeled relevant chunk | [0, 1] | `metrics.reciprocal_rank` |
| Generation | Faithfulness | context + answer + judge | [0, 1] | `metrics.faithfulness` |
| Generation | Answer relevance | question + answer + judge | [0, 1] | `metrics.answer_relevance` |
| Generation | Context precision | question + snippets + judge | [0, 1] | `metrics.context_precision` |
| Judge | Judge–human agreement | judge scores + human labels | [0, 1] | `metrics.judge_agreement` |
| Online | No-retrieval rate | query traces | [0, 1] | `production_metrics.no_retrieval_rate` |
| Online | Hallucination rate | traces + judge | [0, 1] | `production_metrics.hallucination_rate` |
| Online | Citation accuracy | traces + judge | [0, 1] | `production_metrics.citation_accuracy` |

**Layer 1 — Retrieval** (needs labeled question → relevant chunk). For a query
with relevant-chunk set $R$ and ranked retrieved list, where $\text{rel}_i = 1$
if the chunk at rank $i$ is relevant:

$$\text{Recall@}k = \frac{|\{\text{relevant chunks}\} \cap \{\text{top-}k\}|}{|R|}
\qquad
\text{Precision@}k = \frac{1}{k}\sum_{i=1}^{k}\text{rel}_i$$

$$\text{MRR} = \frac{1}{|Q|}\sum_{q=1}^{|Q|}\frac{1}{\text{rank}_q},
\quad\text{where } \text{rank}_q \text{ is the position of the first relevant chunk for query } q.$$

Recall@k is the headline number: **no generator recovers a chunk it never
received.** Precision@k measures noise in the top-k; MRR rewards ranking the
right chunk near the top.

**Layer 2 — Generation** (needs context + produced answer; LLM-judged). With a
judge scoring claim-support, relevance, and per-snippet usefulness:

$$\text{Faithfulness} = \frac{\#\{\text{answer claims supported by context}\}}{\#\{\text{answer claims}\}}
\qquad
\text{Context precision} = \frac{1}{|S|}\sum_{s \in S}\mathbb{1}[\,\text{judge}(s)\ge \tau\,]$$

where $S$ is the set of retrieved snippets and $\tau$ the usefulness threshold
(default $0.5$). Faithfulness is the hallucination check *within* RAG; answer
relevance asks whether the answer addresses the question; context precision asks
whether the retrieved chunks were actually needed — low context precision means
noisy context, raising hallucination risk and cost.

**Judge validation.** The subjective metrics use an LLM judge, which is itself a
model with biases. `judge_agreement()` measures the judge against human labels on
a calibration set; report it alongside any judged metric. **An unvalidated judge
is not evidence.**

**Layer 3 — Production / online** (`eval/production_metrics.py`, over a stream of
logged queries, not a golden set):
- **No-retrieval rate** — how often retrieval returns nothing usable (index gaps,
  distribution shift).
- **Hallucination rate** — sampled answered queries whose answer contradicts its
  own retrieved context.
- **Citation accuracy** — does the cited snippet actually support the answer?

Offline metrics tell you whether you *can* ship; online metrics tell you whether
the live system is *still* healthy.

## Ablations: folklore → measured numbers

`python eval/ablations.py` sweeps retrieval mode (bm25 / dense / hybrid), top-k,
and chunk granularity, emitting a markdown table. The shape to expect and the
reason:

| Knob ↑ | Recall | Precision | Latency | Why |
|---|---|---|---|---|
| larger k | ↑ | ↓ | ↑ | more chances to include the gold chunk, more noise + tokens |
| larger chunks | mixed | ↓ | ~ | fewer vectors but diluted embeddings (a fact contributes less to one big vector) |
| dense → hybrid | ↑ on exact-token queries | ↑ | minor | BM25 recovers names/years/IDs embeddings blur |
| + reranker | ~ | ↑↑ | +50–200ms | cross-encoder reads query+chunk together |

Expected **Recall@k** shape (rises and saturates as k grows — more chances to
include the gold chunk, with diminishing returns):

```
Recall@k
 1.0 |                    ● ─────── ●
     |            ●
 0.8 |      ●
     |   ●
 0.6 | ●
     +———————————————————————————————→ k
       1    3    5    10   20

hybrid ─── usually dominates dense and bm25 individually,
           especially on exact-token queries (names, years, raga names).
```

(Run it yourself; numbers depend on the live corpus and your embedding model.
With a key set, paste the real markdown table `ablations.py` emits right here.)

## What breaks at 10×–1000× scale (and the fix)

This repo is deliberately right-sized for ~20 pages. The honest scaling story:

1. **In-memory numpy → ANN / vector DB** (HNSW or IVF) once you pass ~10⁵–10⁶
   vectors; brute-force dot products stop being sub-millisecond.
2. **Linear substring filtering → indexed entity metadata** (NER at index time)
   so filters stay cheap over millions of candidates.
3. **Full re-ingestion → incremental pipeline** keyed on content hashes /
   revision IDs; tombstone deleted docs immediately.
4. **Notebook/script → a service** with batching, retries, rate-limit handling,
   and per-step tracing.
5. **One embedding model forever → versioned indexes** so you can A/B and migrate
   models without downtime.

## Project layout

```
src/carnatic_rag/   config, ingest, embed, index, retrieve, generate, search
eval/               metrics.py, production_metrics.py, run_eval.py, ablations.py, golden_set.json
notebooks/          demo.ipynb (sanitized end-to-end walkthrough)
tests/              test_filters.py (hard invariants), test_metrics.py
```

## Security

No credentials live in source. All secrets come from environment variables;
`.env` is gitignored and `.env.example` shows only the *shape*. If a key has ever
been committed anywhere, rotate it — a leaked key is leaked permanently.

## License

MIT. See `LICENSE`.
