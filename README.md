# LLM retrieval research

A reproducible study of how retrieval approaches compare for LLM applications. It runs the same methods over a seeded synthetic Obsidian-style Markdown vault at three sizes and over a public multi-hop slice, and it benchmarks the storage back ends behind those methods separately. The findings are in the report, https://orhan-said.github.io/llm-retrieval-research/, which is also committed as `results/report/index.html`. This README gives the headline numbers and says how to reproduce them.

<!-- results:start -->
## Headline results

Measured on an Apple M3 Max (16 cores, 64 GB). The raw rows that carry a timestamp were written from 2026-12-09 to 2026-12-11 (UTC), and the environment record was taken on 2026-12-09. During the storage benchmark other work kept the load average between 15 and 24. This block is written by `python -m lrr.report.readme` from `results/summary/`. Intervals, paired comparisons, per-type tables and the limits of each number are in the report.

Evidence recall@5: the share of the notes a question needs that are in the top five results. Whether a gap of a few hundredths is measurable depends on the pair, so the report gives each comparison a paired 95% interval over the same questions (160 on the vault, 150 on MuSiQue). On the small vault, reranked hybrid search is measurably ahead of plain hybrid search (+0.063, 95% interval +0.020 to +0.110) but not measurably ahead of BM25 (+0.029, -0.006 to +0.066), and link expansion is not measurably ahead of the reranker (+0.006, -0.034 to +0.044). On the largest vault link expansion is ahead of the reranker (+0.089, +0.049 to +0.133). About 88% of that lead is on link-following questions and about 67% on the opaque-id questions alone; on factoid, multi-hop and cross-note questions the intervals include zero. In the report's opinion, part of this lead likely comes from how the synthetic vault grows, which was not tested. On the MuSiQue slice the order of BM25 and dense search reverses (-0.124 for BM25, -0.171 to -0.079).
| Method | Small vault (395 notes) | Largest vault (31,600 notes) | MuSiQue slice |
|---|---|---|---|
| BM25 keyword | 0.689 | 0.625 | 0.478 |
| Dense vectors (naive RAG) | 0.565 | 0.412 | 0.602 |
| Hybrid BM25 + dense | 0.655 | 0.654 | 0.559 |
| Hybrid + reranker | 0.718 | 0.673 | 0.660 |
| Hybrid + reranker, 80 candidates | 0.713 | 0.676 | 0.653 |
| Parent document (small-to-big) | 0.593 | 0.421 | 0.612 |
| Link-graph expansion | 0.725 | 0.762 | no links |
| Link expansion, outlinks only | 0.698 | 0.720 | no links |
| Personalised PageRank on links | 0.678 | 0.665 | no links |

Storage at 34,400 chunks (768-dimension vectors, 180 queries, 5 builds, 5 rounds). Latency is the median round, with the fastest and slowest round in brackets; recall is the median build, with the lowest and highest build in brackets. Every timed round queries the last build, so a row's latency and its recall can come from different builds:

| Store | Query, ms | Recall@10 vs exact scan | Build, s | On disk, MB |
|---|---|---|---|---|
| NumPy matrix (in memory), exact | 2.64 [2.18, 2.68] | 1.00 | 0.03 | 106 |
| sqlite-vec, exact | 70.4 [67.7, 71.9] | 1.00 | 4.03 | 118 |
| LanceDB, no index, exact | 15.0 [14.7, 15.3] | 1.00 | 0.10 | 106 |
| Qdrant, default collection, exact | 4.26 [4.09, 4.65] | 1.00 | 3.98 | 143 |
| pgvector, no index, exact | 90.1 [87.1, 91.5] | 1.00 | 1.24 | 145 |
| LanceDB IVF_HNSW_SQ, ef100 | 3.49 [3.40, 3.82] | 0.80 [0.80, 0.81] | 2.30 | 141 |
| Qdrant, default collection, default | 3.26 [3.19, 3.67] | 0.89 [0.86, 0.90] | 3.98 | 143 |
| Qdrant, default collection, ef1024 | 6.39 [6.11, 6.59] | 0.99 [0.99, 0.99] | 3.98 | 143 |
| pgvector HNSW (m 16), ef40 | 1.94 [1.76, 2.11] | 0.62 [0.56, 0.66] | 21.87 | 286 |
| pgvector HNSW (m 16), ef1000 | 9.18 [7.61, 9.46] | 0.81 [0.75, 0.87] | 21.87 | 286 |

- Keyword search at the same size: SQLite FTS5 (BM25) finds 0.625 of the evidence in its top five in 35.9 ms (median round); Postgres `ts_rank` finds 0.456 in 28.3 ms.
- Link graph with 31,600 notes: a two-hop neighbourhood takes 0.15 ms from a SQLite edge table and 3.62 ms from Neo4j (median rounds).
- Answers. claude-haiku-5-5 answered the 160 answerable vault questions and the 150 MuSiQue questions 3 times in each arm, scored by exact match. On the small vault the whole vault in one prompt and three agents scored 0.979 to 1.000, at a ceiling that does not rank them. The whole vault fits in one prompt, and every answerable question names a note title word for word. The one-shot arms and text-to-SQL scored 0.335 to 0.554, and when the top five held a note of every evidence group the generator was right 98% to 100% of the time, so the gap is in retrieval. On MuSiQue the agent over hybrid search scored 0.531 against at most 0.280 for one-shot arms, +0.251 over reranked hybrid search (95% interval +0.182 to +0.322).
- Cost of answers, by this project's own metering at list prices: dense search 0.233 USD per 1,000 answerable vault questions, the agents 4.2 to 5.2 times that, and the whole vault in one prompt 26 times. Its 105,022 input tokens per question on average lie above the 100,000-token line of the long-prompt rate.
- Judge. gpt-5.4-nano agreed with exact match on 95.5% of 3,290 answers. A second judge of the same vendor, gpt-5.4-mini, ranked faithfulness only weakly alike over 120 answers (rank correlation 0.495). No person has graded the answers yet.

### Follow-up experiments

The first edition of the report ended with nine things to try next. Each was then built as an experiment under `src/lrr/next`, with its settings and decision rules fixed in the code before its full run. One line follows for each follow-up that has a result. The report's section "Follow-up experiments" gives the rules, the intervals and the caveats, and its section "What to try next" says what is still open.

- A real vault. On 30 questions about the documentation of the Obsidian Tasks plugin, BM25 against dense search reads -0.058 in recall@5 (95% interval -0.167 to +0.042), and link expansion against the reranked hybrid reads -0.092 (-0.233 to +0.033). Neither difference is measurable with 30 questions. Language models of one vendor wrote the questions, and those models or code checked them, not a person.
- The vault grown on the same subjects. One short sentence naming an asked-about project went into enough notes of the largest vault that each project's name sits in the same share of chunks as on the small vault. Over 160 questions link expansion's recall@5 lead over the reranked hybrid changed by -0.049 (95% interval -0.089 to -0.014) against the published largest vault and is still +0.040 (+0.012 to +0.073), which the rule fixed before the run reads as a lead that shrinks and stays ahead. On the 13 opaque-id questions it changed by -0.731 (-0.846 to -0.615) to +0.000, which the rule reads as a lead that shrinks and is no longer measurable, because both methods score zero on all 13. The reranked hybrid already scored 0.000 there on the published largest vault, so the change is link expansion's own score falling from 0.731 to 0.000, below the 0.269 it scored on the small vault. On the large vault the same kind of sentence changed the opaque-id lead by -0.038 (-0.115 to +0.000), not measurable on 13 questions. The sentence also makes the word project far more common, and every opaque-id question contains it, so the run does not separate the names' rarity from that word's spread. The vault is synthetic, and only these two comparisons carry a verdict.
- The link used when ranking. With the sentence that holds the link shown to the reranker, the answer note reached the top five for 13, 13 and 13 of the 13 alias questions on the small, large and largest vault, against 7, 7 and 6 for link expansion. The rule fixed before the run asked for a measurable raise at every size and was met at 1 of 3 sizes, so the report does not count the gain as shown. Timed over 5 rounds of 60 questions at each size, a retrieval call with the link sentence, which leaves out writing the answer, took a median of 1.163, 1.156 and 1.145 times link expansion's time on the same question on the small, large and largest vault, above 1 in every round, while a bonus for the notes the top result links to made no measurable difference in time.
- The query-passage gap. Embedding each passage with its note title and heading path in front changed dense recall@5 on the largest vault from 0.412 to 0.477, a change of +0.065 (95% interval +0.020 to +0.113) over 160 questions. In a probe of pgvector's HNSW index at its default setting on the largest vault, the 180 vault questions lost less of their own exact ten nearest passages (recall@10 against an exact scan) without bge's query instruction than with it, +0.047 (95% interval +0.012 to +0.080, Holm-adjusted p 0.031), while dropping the instruction changed their dense recall@5 by -0.001 (95% interval -0.023 to +0.022, 160 questions), no difference worth reporting. The header's effect on that loss is not measurable at this sample (+0.042, 95% interval -0.015 to +0.100, Holm-adjusted p 0.333). Mixing 180 held-out passages with a random direction to lower their relative contrast changed their recall@10 by -0.041 (95% interval -0.072 to -0.011, Holm-adjusted p 0.023 in the mechanism family), lower in every build, yet over 180 pairs matched on relative contrast the questions found less of their exact ten than such passages, a change of -0.270 (95% interval -0.325 to -0.219), so contrast explains only part of the loss. Embedding a seeded sample of 3,440 of the largest vault's chunks took a median of 13.51 s with the header (rounds from 13.30 to 13.70 s) against 12.96 s without it (12.81 to 13.36 s) over 5 rounds. The round ranges overlap, and no rule fixed before the run tests the cost, so 5 rounds do not make the difference a measured one.
- BM25 inside Postgres. Two extensions ran, pg_textsearch and ParadeDB's pg_search. The test fixed before the run asked each to match SQLite FTS5's recall@5 within 0.03 at every vault size, and 0 of the 2 passed it. A hybrid written as one SQL statement with pgvector met its bar against the study's hybrid at every size for 1 of the 2 extensions. 35 of the 258 checks failed, 25 plan checks and 10 build checks, and the report lists them. Timed on the largest vault over 5 rounds of 180 questions, each against the last of 5 builds of its index, pg_textsearch answered a keyword query in a median of 1.77 ms and ParadeDB in 2.79 ms, on two servers configured differently, so these figures do not rank one extension above the other, and both were faster in every round than SQLite FTS5 in process at 19.7 ms. On the small vault FTS5 was faster than both in every round. On the largest vault the hybrid written as one SQL statement with an exact pgvector scan took 42.7 ms with pg_textsearch and 45.7 ms with ParadeDB, again on the two servers configured differently, against 22.4 ms for the study's in-process hybrid, about twice as long in every round, with the embedding of the question left out of each time and nearly all of the server's execution time in the vector scan. On the small and large vault the one-statement hybrids took more than twice the study's time in every round.
- Global questions. Over 18 questions about each vault as a whole, the best mean recall@10 of 9 retrieval methods was 0.422 on the small vault and 0.082 on the large one. The most that any ten notes can cover is 0.658 and 0.163 on average. Answering them, community summaries scored measurably lower than map-reduce over BM25 chunks in the same batches. The difference in mean score, on a scale from 0 to 1, was -0.436 (95% interval -0.629 to -0.266) on the small vault and -0.370 (-0.631 to -0.188) on the large one.
- Filters, writes and concurrency. Under 7 metadata filters on the 34,400 chunk vectors of the largest vault, every exact store, embedded or server, and pgvector at its defaults, whose planner never used its HNSW index under a filter, returned the exact filtered top ten for all 180 questions, while LanceDB's index at its default found 0.70 to 0.81 of it under the one-tenth and one-half filters and Qdrant's default collection 0.93 to 0.94 under the one-half filters, medians of 3 builds. After inserts, updates and deletes every store returned 100 of 100 sampled written rows per phase in each of 5 repeats and no deleted row, but a LanceDB reader in another process saw none of 100 sampled new rows at its default read consistency in its worst repeat and all 100 in every repeat with it set to zero. The filter and write benchmarks ran at one size on a busy shared machine, so their latencies and write rates are not compared between stores. A third benchmark, run later with a quiet check before each round, sent 16 client processes at once to each store on one 16-core machine, which the clients shared with the Docker VM that runs both servers, and in the median of 5 rounds over the 180 questions pgvector HNSW served 9,776 queries per second at a recall@10 of 0.635, LanceDB's index, searched inside the clients, 7,070 at 0.670, Qdrant 4,244 at 0.901 and an exact NumPy scan 1,210 at 1.000, where each recall is the median over rounds that each built the indexes afresh and by the follow-up's account only Qdrant recalled measurably more than the other two indexes. In each of the 5 rounds both server stores served more queries per second than every exact scan inside the clients (NumPy, sqlite-vec and LanceDB without an index), which return the exact top ten and so do more work per query, but only pgvector HNSW served more than LanceDB's index, so the result met neither the condition fixed before the run for saying that parallel clients separate the server stores from the embedded ones nor the one for saying that they do not.
- A router. A classifier on the question's embedding sent 104 of the 150 MuSiQue questions, none of which a frontmatter query can answer, to the structured query, and so failed the rule fixed before the run. With hand-written queries, a router that always picked the better path would make the answer reachable for at most 11 more of the 160 answerable questions on the small vault. In the answer runs the classifier in front of link expansion answered measurably more of the 180 vault questions than link expansion alone, +0.039 (95% interval +0.011 to +0.072), which passes the rule that the router follow-up fixed before the run for that comparison, on templated vault questions only.
- Not in this block is the judge against a person, whose sheet of 252 answers on 112 cards waits for a person to grade it.
<!-- results:end -->

## What is measured

Retrieval methods (`registry` in `src/lrr/run_retrieval.py`, `ARMS` in `src/lrr/run_generation.py`):

- Without an LLM: BM25, dense, hybrid with reciprocal rank fusion (RRF), hybrid plus the cross-encoder reranker (over 30 candidates, and over 80 as a control for pool size), parent-document, link-graph expansion (with and without backlinks), personalised PageRank on the links.
- With an LLM: HyDE, multi-query, knowledge-graph RAG, three agentic loops (`agentic_search`, `agentic_vault`, `agentic_hybrid`), text-to-SQL over frontmatter and links.
- Baselines: closed book (no retrieval) and the whole corpus in the prompt.
- Embedders: `bge-base` for every run, `bge-small` for `vault-S` and `musique`.

Corpora:

- `vault-S`, `vault-L`, `vault-XL`: a generated vault with 5, 40 and 400 divisions. S is a strict subset of L, and L of XL.
- `musique`: a slice of MuSiQue-Ans dev (70 two-hop, 50 three-hop, 30 four-hop questions). It has no links or frontmatter, so the link-graph, agentic-vault and text-to-SQL methods run on the vaults only.

Storage back ends (`src/lrr/bench/`):

- Vectors: NumPy, sqlite-vec, LanceDB (exact scan and HNSW), Qdrant (default settings, and with every segment indexed), pgvector (no index, HNSW with defaults, HNSW with m 32 and ef_construction 200).
- Keywords: SQLite FTS5 and Postgres full-text search.
- Link graph: an in-memory dict, a SQLite edge table and Neo4j.

The repository also holds a read-only MCP server for a vault (`mcp-vault/`) and the report page built from the results.

## Reproduce

### Prerequisites

- git, and a clone of this repository (`git clone https://github.com/Orhan-Said/llm-retrieval-research.git`). A ZIP download can rebuild the report, but the rows it writes carry the code version `unknown`, which `lrr.summary`, the follow-ups and the report build refuse.
- [uv](https://docs.astral.sh/uv/) and Python 3.12 (`.python-version`; `pyproject.toml` requires `>=3.12,<3.13`).
- Docker with Compose, for Postgres with pgvector, Qdrant and Neo4j. The storage benchmark uses the 8 GB Docker VM that `docker-compose.yml` is tuned for.
- Node >= 24 (`mcp-vault/package.json` sets `engines`), for the MCP server and the Playwright tests.
- For the paid stages only: an Anthropic key and an OpenAI key in `.env` (copy `.env.example`).

The benchmarks record timings. Run them on an otherwise idle machine, one at a time; the scripts already run their steps in sequence.

```bash
uv sync
(cd mcp-vault && npm ci)
(cd report && npm ci && npx playwright install chromium)
```

### Without API keys

Build the vaults. The questions are generated from the small vault, and `data/vault/S` and `data/questions/vault.jsonl` are already committed, so the first two commands only regenerate them.

```bash
uv run python -m lrr.vault.build --size S     # data/vault/S, plus MANIFEST.json with the content hash
uv run python -m lrr.vault.questions          # data/questions/vault.jsonl
uv run python -m lrr.vault.build --size L     # data/vault/L (not committed)
uv run python -m lrr.vault.build --size XL    # data/vault/XL (not committed)
```

Build the MuSiQue slice. This downloads the dev file from a pinned Hugging Face mirror and checks its SHA-256.

```bash
uv run python -m lrr.musique                  # data/musique/paragraphs.jsonl, data/questions/musique.jsonl
```

Start the storage services of the main study by name. A plain `docker compose up -d` would also start the two Postgres servers of a follow-up and build an image from a folder that only `scripts/fetch_next.sh` creates (see [What the follow-ups need](#what-the-follow-ups-need)).

```bash
docker compose up -d postgres qdrant neo4j
```

Run everything that needs no key in the order that keeps timings clean (about two hours on an M3 Max, per the script). It runs the storage benchmark, the recall probe, the storage summaries, the retrieval runs with index timing and their summaries, and records the environment.

```bash
./scripts/run_llm_free.sh
```

The same work, step by step:

```bash
./scripts/bench_storage.sh                    # results/raw/bench/{vectors,lexical,graph}__{S,L,XL}.jsonl
uv run python -m lrr.bench.probe_ann --size XL  # results/raw/bench/ann_probe__XL.jsonl (three builds per store)
uv run python -m lrr.bench.summary            # results/summary/bench_{vectors,lexical,graph}.csv and ann_probe.csv
./scripts/run_retrieval.sh                    # retrieval, method-latency and index-build rows, then results/summary/retrieval*.csv and index_build.csv
uv run python -m lrr.env                      # results/environment.json
```

Keep that order on a fresh checkout: the recall probe writes into `results/raw/bench/`, which the storage benchmark creates, and stops with an error after its builds if the folder is missing.

`bench_storage.sh` reads `SIZES`, `KINDS`, `BUILDS` and `ROUNDS` from the environment (defaults: all sizes, all kinds, 5 builds, 5 rounds). `run_retrieval.sh` reads `CORPORA`, `SMALL_CORPORA`, `LATENCY_ROUNDS`, `PER_TYPE`, `REPEATS` and `STAGES`. `STAGES="quality small"` runs only the scores, which do not depend on machine load; `STAGES="latency index summary"` runs the timings and writes the tables.

Build the report page, refresh the results block at the top of this README, and export the report's charts as images. The page takes the token counts of vaults L and XL from their `MANIFEST.json` files, so build those vaults first (above). Without them, the rebuilt page differs from the committed one only in those two numbers of its embedded data, which no sentence or chart shows.

```bash
uv run python -m lrr.report.build             # results/report/index.html
uv run python -m lrr.report.readme            # the block between the results markers in README.md
(cd report && node tests/figures.mjs)         # results/charts/*.png, screenshots of the report's charts
```

### With API keys

Every stage of `scripts/run_llm.sh` takes a spend cap and can be run again: a question that already has an answer is not paid for twice, and a failed row is retried. Costs come from the token counts the APIs return and the list prices in `src/lrr/prices.py`.

How the cap works:

- An answer or judge run starts from the dollars already recorded in its output files, failed and interrupted attempts included, so a second run with the same cap does not spend the cap again.
- A question starts only if a reservation for it fits under the cap beside the ones in flight. A question that costs more than its reservation can take the total past the cap by that excess.
- The graph stage (`lrr.arms.kg`) still caps one invocation at a time and checks before each chunk.
- A run that stops at its cap with questions left prints one line naming how many answers of which arms it did not start (one per question and repeat), and exits with status 3. The script stops there, before the next run and before the summaries, so no table is written from a partial run without notice. Run the `answers` or `judge` stage again with a higher `MAX_USD` to resume. The pilot's caps are fixed, so running it again stops at the same place: go on to the `answers` and `judge` stages, which write the same files and count what the pilot spent.
- Questions start in a fixed balanced order (`src/lrr/sampling.py`): turns over the question types, then over the families inside a type, then over subtypes. A run cut short has therefore asked every type about equally, and `--limit N` takes the first N of the same order.
- `generation.csv` and `ragas.csv` carry `planned` and `complete` columns. In `generation.csv`, `planned` is how many questions an arm was meant to be asked, and `complete` says whether every one has a row in every repeat that was planned; a call that failed counts as asked and scores as a wrong answer until a rerun answers it. In `ragas.csv`, `complete` says whether a rerun would grade nothing more: every planned answer has a score or was given up after three failed attempts. An arm, a repeat or a metric that a spend cap kept from every row still gets a line, with `n` 0 and empty scores, because each invocation records what it meant to do in a plan file. The report names the arms that fell short.

Keys are read from `.env` first, and a different value exported in the shell does not replace them. The generator's client calls `https://api.anthropic.com` and the judge's `https://api.openai.com/v1`. A base URL, proxy, extra headers, organization or project set in the shell is not used.

The generator is an Anthropic model (`claude-haiku-5-5`) and the judge is an OpenAI model (`gpt-5.4-nano`, with `gpt-5.4-mini` on an agreement sample). This is on purpose: a judge never grades answers from its own vendor family, and `lrr.prices.check_independent` refuses a same-vendor pair.

```bash
cp .env.example .env                          # then add ANTHROPIC_API_KEY and OPENAI_API_KEY
./scripts/run_llm.sh pilot                    # ten questions per arm, agent arms first; fixed caps, $0.99 in all
MAX_USD=<cap> ./scripts/run_llm.sh graph      # knowledge-graph triples for vault-S (needed by the kg_rag arm)
MAX_USD=<cap> ./scripts/run_llm.sh answers    # every arm, 3 repeats, vault-S and musique
MAX_USD=<cap> ./scripts/run_llm.sh judge      # Ragas scores on repeat 0, plus the agreement sample
```

`MAX_USD` caps the whole stage: the script splits it between the stage's runs (answers: 70% vault, 30% public set; judge: 60%, 30%, and 10% for the second judge), and each run stops at its share. The pilot's caps are fixed: graph $0.10, vault answers $0.44, public-set answers $0.30, judge $0.15. A stage that finishes ends by running `lrr.summary_generation` and `lrr.summary_judge`. Rebuild the report and the README block afterwards.

## Follow-up experiments

The first edition of the report ended with nine things to try next, and each became an experiment of its own, which the report describes in its section on the follow-ups. Each follow-up lives in `src/lrr/next/<slug>/`, writes its raw rows to `results/raw/next/<slug>/` and its tables to `results/summary/next_<slug>__<table>.csv`, and never writes into the folders of the published runs. Where a follow-up compares with a published method, it runs that method again at its own code and records whether the published per-question scores came back.

Each follow-up had a written design before its full run, and the report and the code comments call it the design. Its constants and decision rules are in the follow-up's package, most of them in its `settings.py`. The router has no such file and keeps them in the modules that use them (`routing.py`, `classifier.py`, `compose.py`, `latency.py` and `ceiling.py`). The design documents themselves are not published. Where the report quotes a rule of the design that the code does not hold, the page is the only record of it.

### What the follow-ups need

The follow-ups read the vaults, the MuSiQue slice and the published raw rows, so build and run those first (see [Without API keys](#without-api-keys)).

`scripts/fetch_next.sh` downloads what the follow-ups need and the main study does not, each item pinned and checked. By the script's own estimate the download is about 0.8 GB, and the new image and model take about 2 GB on disk. It needs the network. It fetches:

- the `docs` folder of the Obsidian Tasks plugin (`https://github.com/obsidian-tasks-group/obsidian-tasks`) at commit `57b1fcb08b3261388c667c818e1e8009ff9931e9`, as a sparse clone in `data/raw/obsidian-tasks`, the real vault of `real_vault`;
- the release zip of pg_textsearch 1.6.1 from the project's GitHub release (`timescale/pg_textsearch`), with the Debian package for PostgreSQL 17 on arm64 inside, which it checks against its SHA-256 and unzips into `data/raw/pg_textsearch`, and then it builds the `postgres-textsearch` image from `docker/postgres-textsearch/Dockerfile`;
- the ParadeDB image, at the digest `docker-compose.yml` pins;
- `intfloat/e5-base-v2` from the Hugging Face Hub, at the revision `src/lrr/embed.py` pins.

On another CPU architecture, change the package name in the script and in the Dockerfile, and record the new checksum.

```bash
./scripts/fetch_next.sh                             # data/raw/obsidian-tasks, data/raw/pg_textsearch, two images, e5-base-v2
docker compose up -d postgres-textsearch paradedb   # for pg_bm25 only
```

`docker-compose.yml` adds two Postgres 17 servers for `pg_bm25`. `postgres-textsearch` (pgvector and pg_textsearch, port 55433) runs with the settings of the `postgres` service. `paradedb` (ParadeDB with pg_search and pgvector, port 55434) sets no options of its own and runs with the settings its image ships, so the two servers are not tuned alike. `embed_gap` and `store_ops` use the `postgres` and `qdrant` services of the main study under names of their own (`gap_` and `ops_`), and check that the storage benchmark's tables and collections are unchanged when they end. A plain `docker compose up -d` now starts the two new services as well and builds the textsearch image, whose build context `fetch_next.sh` creates. Without the follow-ups, start the three services of the main study by name (`docker compose up -d postgres qdrant neo4j`).

Only the paid stage of `global_q` calls a model API, and it needs `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` in `.env`. `judge_cal` reads the rows of the main study's paid answer and judge stages, and the `compose` stage of `router` reads its answer rows, so both need those runs first, but neither makes a call. The question protocol of `real_vault` calls no model either. The person who runs it hands its packets to model sessions outside this code. Every other command needs no key.

### Runs pinned to a commit

Rows and tables under `results/` come from committed code. The follow-ups' tables and their result rows carry `commit` and `code` fields that name it (see History under Reproducibility notes). The stored context files do not. `lrr.next.common` refuses to write a row or a table there when its code version carries `+dirty`. A trial run sets `LRR_NEXT_RESULTS` to a scratch folder, which takes rows from any code, and uses the trial options of its command (`--limit` and the like).

`scripts/pinned.sh` runs a command from a clean copy of one commit, so that edits in the main checkout cannot reach a long run. The copy is a git worktree in a folder you name. The script checks that the copy sits at the commit with `src/` and `uv.lock` unchanged, links the main checkout's ignored data folders and `.env` into it, and runs the command there with the main checkout's Python environment and `HF_HUB_OFFLINE=1` unless the shell sets it. The copy writes its results inside itself. `collect` copies `results/raw/next/`, `results/summary/next_*.csv` and `results/environment_next.json` back into the main checkout, where you commit them. Through a pinned copy, a command drops `uv run`:

```bash
./scripts/pinned.sh ~/lrr-pinned <commit> -- python -m lrr.next.router.run --stage llm-free
./scripts/pinned.sh ~/lrr-pinned <commit> -- python -m lrr.next.router.summary
./scripts/pinned.sh ~/lrr-pinned <commit> -- python -m lrr.next.environment   # results/environment_next.json
./scripts/pinned.sh ~/lrr-pinned collect                                      # copies the follow-up results into the main checkout
```

One folder holds one commit. The script refuses a folder at another commit, so a new commit needs a new folder. Run a follow-up's summary in the same pinned copy as its runs, because a table takes the code version of the raw rows behind it, and the summary of `link_rank` refuses rows from code other than its own.

Timed passes run one at a time on an otherwise idle machine, never beside another follow-up, a benchmark or a build. Each subsection below names its timed passes and its paid commands. In the blocks, a trailing comment names what a command writes; a bare file name sits under `results/raw/next/<slug>/`.

### A real vault (`real_vault`)

It asks whether the keyword and link results of the synthetic vaults hold on prose and links that people keep, with the documentation of the Obsidian Tasks plugin as the vault and thirty questions with known source notes.

The questions come from a protocol that the package runs between batches of model work, and the package calls no model. `protocol draw` makes the seeded draw of thirty question slots, once. `protocol check` reads the reply files present, decides each slot, draws a replacement for each discarded slot and writes a packet for every reply still needed. A packet is a Markdown file, `data/raw/real_vault/packets/<role>/<name>.md`, with the instructions, the notes the session may read, and the path and JSON shape of its reply, `data/raw/real_vault/replies/<role>/<name>.json`. Give each packet to one fresh model session that sees nothing else, and run `check` again after each batch until no slot is waiting. The packets and replies stay in `data/raw/real_vault/`, which git ignores. The committed log, `data/questions/tasks_docs_log.jsonl`, keeps every reply, with each quote replaced by its offsets in the pinned file and a SHA-256 of the passage.

The roles:

- `writer` writes one slot's question from its drawn notes, with the shortest answer, a one-sentence reference and an exact quote of at most 40 words from each evidence note. A refused reply gets one second attempt (`<name>_a2`).
- `answerer` answers the question from the evidence notes alone.
- `necessity`, for the two-note types, answers from the notes of one evidence group, and passes when that group alone does not give the answer.
- `comparer` decides whether two answers say the same thing, when the automatic match cannot tell.
- `challenger` searches every note of the vault for another note that states the fact of an evidence group.
- `adjudicator`, after `run v1-trial`, judges each note outside the evidence that one of the nine methods ranked in its top five, and names the group whose fact it states.

A reply file holds one JSON object in the shape of its role, which the packet also prints:

```text
writer                    {"question": "...", "answer": "...", "reference": "...", "spans": [{"note": "<note id>", "quote": "<exact words>"}]}
writer, backlink slot     {"question": "...", "answer_ids": ["<linking note id>"], "reference": "..."}
writer, no fair question  {"unwritable": "<reason>"}
answerer, necessity       {"answer": "... or NOT_FOUND", "ids": ["<note id>"]}
comparer                  {"same": true}
challenger                {"alternatives": [{"group": 0, "note": "<note id>", "quote": "<exact words>"}]}
adjudicator               {"judgements": [{"note": "<note id>", "groups": [{"group": 0, "quote": "<exact words>"}]}]}
```

For the committed set, `claude-opus-5-5` wrote the questions and `claude-sonnet-5-5` took the five checking roles. The four backlink questions had no model check, because their answer is the list of pages that link to the named page, and the code checks that list against the links of the vault. Both models come from Anthropic, so the writer and every checker come from one vendor. `assemble` takes the models from `--model ROLE=NAME` and the vendor from `--vendor`, and every question records them in `written_by` and `checked_by`. The protocol writes no result rows, so it runs in the main checkout. The adjudicator packets go to fresh sessions too, before the second `assemble`.

```bash
uv run python -m lrr.next.real_vault.protocol draw      # data/raw/real_vault/draw.json, log.jsonl and the first writer packets
uv run python -m lrr.next.real_vault.protocol check     # after each batch of replies: decisions, replacements, the next packets, log.jsonl
uv run python -m lrr.next.real_vault.protocol assemble --version 1 --vendor anthropic \
  --model writer=claude-opus-5-5 --model answerer=claude-sonnet-5-5 \
  --model necessity=claude-sonnet-5-5 --model comparer=claude-sonnet-5-5 \
  --model challenger=claude-sonnet-5-5                  # data/questions/tasks_docs_v1.jsonl and tasks_docs_log.jsonl
uv run python -m lrr.next.real_vault.run v1-trial       # data/raw/real_vault/pool/v1_top5.jsonl, the top five of the nine methods; no result rows
uv run python -m lrr.next.real_vault.protocol pool      # adjudicator packets and data/raw/real_vault/pool/shown.json
uv run python -m lrr.next.real_vault.protocol assemble --version 2 --vendor anthropic \
  --model adjudicator=claude-sonnet-5-5                 # data/questions/tasks_docs.jsonl and the log; tasks_docs_2k.jsonl if pooling leaves a question out
```

Commit the question files, then run the retrieval through a pinned copy of that commit, which reads them from the commit:

```bash
./scripts/pinned.sh ~/lrr-pinned <commit> -- python -m lrr.next.real_vault.run final   # corpus, pools, power, overlap, protocol, reproduce/vault-S__<method>, reproduction, tasks-docs__<condition>__q<version>__<method>, pool_input
./scripts/pinned.sh ~/lrr-pinned <commit> -- python -m lrr.next.real_vault.summary     # next_real_vault__{corpus,pools,protocol,overlap,retrieval,pairs,power,reproduction}.csv
```

`run final` checks that the Tasks docs checkout in `data/raw/obsidian-tasks` is at the pinned Tasks commit with nothing under `docs` changed, and stops if `bm25` does not give back the published vault-S rows. When the question files include `tasks_docs_2k.jsonl`, it scores that file as one more condition. Nothing here is a timed pass, and nothing calls a paid API.

### The vault grown on the same subjects (`same_subject`)

It asks whether link expansion's lead on the largest vault survives when the notes added to a larger vault mention the projects the questions ask about, so that a project's name stops getting rarer as the vault grows.

```bash
uv run python -m lrr.next.same_subject.run --stage published   # vault-S, vault-L and vault-XL again: retrieval/, reproduce/, df/, index/
uv run python -m lrr.next.same_subject.run --stage primary     # each primary variant built, proved and run: proof/, mentions/, vaults/, retrieval/, df/, index/
uv run python -m lrr.next.same_subject.run --stage sweep       # the sweep variants, the same files
uv run python -m lrr.next.same_subject.summary                 # next_same_subject__{vaults,df,proof,reproduce,index_build,retrieval,pairs,conditions,contrasts,subsets,two_note,sweep,decision}.csv
uv run python -m lrr.next.same_subject.vectors                 # vectors.jsonl and next_same_subject__vectors.csv: cached against fresh passage vectors of the unchanged chunks
```

A variant runs only after the `bm25` re-run of the vault it stands beside gave back the published rows at the same code. The variant vaults go to `data/cache/next/same_subject/`. Nothing here is a timed pass, and nothing calls a paid API. The run times each index build step once, to document the runtime only, and the summary puts those times in `next_same_subject__index_build.csv`. Report that table only from a run that had the machine to itself.

### The link used when ranking (`link_rank`)

It tests the two cheap fixes the first edition named for the alias questions, alone and together: showing the reranker the sentence that holds the link, and a score bonus for notes linked from the top result.

```bash
for corpus in vault-S vault-L vault-XL; do
  uv run python -m lrr.next.link_rank.run --corpus $corpus --stages quality   # <corpus>__<method>__bge-base for six methods, <corpus>__sweep__bge-base, checks__<corpus>
done
for corpus in vault-S vault-L vault-XL; do
  uv run python -m lrr.next.link_rank.run --corpus $corpus --stages latency --rounds 5 --per-type 15   # latency__<corpus>__bge-base, stages__<corpus>__bge-base, checks_latency__<corpus>
done
uv run python -m lrr.next.link_rank.summary   # next_link_rank__{quality,pairs,decisions,answer_rank,sweep,latency,stages,checks}.csv
```

The `latency` stage is the timed pass. Without `--stages`, one command runs both stages. Nothing is paid.

### The query-passage gap (`embed_gap`)

It asks whether the gap between questions and passages in the vector index closes in the embedding, with the query instruction removed, with passages indexed under their note title and heading, or with the e5 model that prefixes both sides, and which property of a query costs recall.

```bash
uv run python -m lrr.next.embed_gap.run checks --sizes S L XL --write-cache   # checks; new vectors go to data/cache/embeddings
uv run python -m lrr.next.embed_gap.run cost --size XL                        # cost__vault-XL
uv run python -m lrr.next.embed_gap.run retrieval --sizes S L XL              # retrieval__<corpus>__<cell>__<method>, multichunk__<corpus>
docker compose stop neo4j postgres-textsearch paradedb                        # the probe runs beside postgres and qdrant only
docker compose up -d postgres qdrant
uv run python -m lrr.next.embed_gap.run probe --size XL --builds 5            # probe__vault-XL, probe__vault-L, probe__musique
uv run python -m lrr.next.embed_gap.run geometry --size XL                    # geometry__vault-XL, geometry__vault-L, geometry__musique
uv run python -m lrr.next.embed_gap.summary                                   # next_embed_gap__{retrieval,retrieval_pairs,lead_pairs,diagnostic_retrieval,diagnostic_pairs,reproduce,probe,probe_pairs,reproduce_probe,templates,geometry_links,geometry,cost}.csv
```

`cost` is the timed pass. The probe measures recall, not time, but it runs for hours and refuses to start unless exactly the `postgres` and `qdrant` services are running. `run all` runs the five steps in one invocation. Nothing is paid.

### BM25 inside Postgres (`pg_bm25`)

It compares BM25 inside Postgres, through pg_textsearch and ParadeDB, with SQLite FTS5 and Postgres's `ts_rank`, for keyword search alone and fused with an exact pgvector scan in one SQL statement, to see whether Postgres can serve hybrid search alone.

```bash
docker compose up -d postgres-textsearch paradedb
for size in S L XL; do
  uv run python -m lrr.next.pg_bm25.quality --size $size   # rankings__<part>__<size>, checks__<part>__<size>, servers__<part>__<size>, reproduce__<size>
done
for size in S L XL; do
  uv run python -m lrr.next.pg_bm25.timed --size $size --part lexical   # lexical__<size>, explain__lexical__<size>, checks__timed-lexical__<size>
  uv run python -m lrr.next.pg_bm25.timed --size $size --part hybrid    # hybrid__<size>, explain__hybrid__<size>, checks__timed-hybrid__<size>
done
uv run python -m lrr.next.pg_bm25.summary   # next_pg_bm25__{quality,pairs,decisions,decomposition,interactions,agreement,lexical,hybrid_timing,checks,reproduce,engines}.csv
```

The `timed` commands are the timed passes. The quality passes time nothing and can run beside other work. Each `quality` and `timed` command holds an advisory lock on both servers and drops its tables when it ends, so they run one at a time. Nothing is paid.

### Global questions (`global_q`)

It asks how well map-reduce over community summaries of the link graph answers global questions about the corpus as a whole, such as the recurring causes of incidents, against a long-context baseline and a retrieval reference, on vault-S and vault-L.

Without a model call:

```bash
uv run python -m lrr.next.global_q.questions --corpus vault-S vault-L                         # questions__<corpus>
uv run python -m lrr.next.global_q.communities --corpus vault-S vault-L --rounds 5 --runs 5   # communities__<corpus>, timing__communities__<corpus>
uv run python -m lrr.next.global_q.coverage --corpus vault-S vault-L                          # coverage__<corpus>__<method>, reproduce__<corpus>__<method>
uv run python -m lrr.next.global_q.costs --corpus vault-S vault-L                             # costs__<corpus>
uv run python -m lrr.next.global_q.summary_nollm                                              # next_global_q__{coverage,communities,costs,reproduce}.csv
```

Paid, one corpus per command:

```bash
uv run python -m lrr.next.global_q.stage --corpus vault-S --max-usd 4.00   # preflight__, summaries__, answers__ and judge__ files of vault-S
uv run python -m lrr.next.global_q.stage --corpus vault-L --max-usd 8.00   # the same files of vault-L
uv run python -m lrr.next.global_q.summary_nollm                           # again, to write next_global_q__retention.csv and fill the measured and build costs
uv run python -m lrr.next.global_q.summary                                 # next_global_q__{answers,contrasts,sensitivity,division}.csv
```

`communities` with `--rounds` above 0 is the timed pass (`--rounds 0` skips the timing). `stage` is paid and needs both keys. It runs the preflight call, the community summaries, the answer arms, the re-reduce and the judge of one corpus in order, under one cap. The command requires `--max-usd`, which caps every paid file of the corpus together, so a rerun resumes without paying twice. The design planned $4.00 for vault-S and $8.00 for vault-L, and you can read the vault-S results before paying for vault-L. A stage that stops at its cap exits with status 3. The step commands that `stage` calls (`preflight`, `summaries`, `run`, `rereduce`, `judge`) require `--max-usd` as well.

`measured_usd_per_q` in `next_global_q__costs.csv` is the mean cost of an arm's answers over all 24 questions of a vault, the 18 corpus-wide ones and the 6 that each ask about one division, while `usd_per_q` in the rows of `next_global_q__answers.csv` whose `scope` is `corpus`, the cost per answer that the report shows, covers only the 18 corpus-wide questions.

### Filters, writes and concurrency (`store_ops`)

It measures filtered vector search, inserts, updates and deletes with the freshness that readers see, and several clients querying at once, in the vector stores of the storage benchmark on the XL vectors.

```bash
docker compose up -d postgres qdrant
uv run python -m lrr.next.store_ops.run_filtered --size XL --builds 3 --rounds 5 --replace   # filtered__XL
uv run python -m lrr.next.store_ops.run_writes --size XL --repeats 5 --replace               # writes__XL
uv run python -m lrr.next.store_ops.run_concurrency --size XL --rounds 5 --replace           # concurrency__XL
uv run python -m lrr.next.store_ops.summary_filtered --size XL   # next_store_ops__{filtered,filtered_pairs,filter_cost,reproduce}.csv
uv run python -m lrr.next.store_ops.summary_ops --size XL        # next_store_ops__{writes_throughput,writes_phases,writes_pairs,concurrency,mixed}.csv
```

The three runners are timed passes and run one after another. Each checks as it ends that the tables and collections it did not create kept their row counts, so a second runner working beside it makes that check fail. `run_concurrency` also waits before each round until other work has stayed below its limits for 30 seconds. `--busy` skips that wait and writes `concurrency_busy__XL`, whose tables (`concurrency_busy`, `mixed_busy`) are never reportable. `run_writes` records the load beside every write rate, and the summary compares its rates within a store only. The local stores go to `data/index/next/store_ops/`. Nothing is paid.

### The judge against a person (`judge_cal`)

It asks how often each judge model's answer-accuracy verdict, and exact match, agree with a person who grades whether an answer is correct.

```bash
uv run python -m lrr.next.judge_cal.demo --out <folder>                      # a demo sheet of made-up answers, to try the page
uv run python -m lrr.next.judge_cal.sample                                   # sheet/<sheet>.html and sheet/<sheet>__key.jsonl
open results/raw/next/judge_cal/sheet/<sheet>.html                           # the person grades and exports a JSON file
uv run python -m lrr.next.judge_cal.ingest --graded <file> --grader g1       # graded/<sheet>__g1.json, grades__<sheet>__g1.jsonl
uv run python -m lrr.next.judge_cal.sample --retest-of <sheet> --grader g1   # 12 hours or more later: a retest sheet of 30 cards
uv run python -m lrr.next.judge_cal.ingest --graded <file> --grader g1       # the retest grades
uv run python -m lrr.next.judge_cal.summary                                  # next_judge_cal__{status,agreement,confusion,contrast}.csv
```

A person grades the sheet, an HTML file that loads nothing from the network, and exports the grades. By a rough estimate of the design, which the code does not record, a full first sheet takes 60 to 100 minutes, in one sitting or several, and the retest sheet of 30 cards takes 15 to 25 minutes. `sample` builds the retest sheet only once 12 hours have passed since `ingest` read the first grades. The person grades before opening anything under `results/raw/judge` or the judge summaries, gets the sheet's HTML file alone and not the key beside it (the key maps every answer to its arm, judge scores and exact match), and goes by a label such as `g1`, never by name. The key and the answer rows the sheet was drawn from are public in this repository, so the blinding rests on the grader not opening `results/raw/` before grading. `sample` draws from the main study's paid answer and judge runs (`./scripts/run_llm.sh answers` and `judge`), and until they exist it writes nothing. This follow-up makes no paid call of its own and has no timed pass. The only time it records is the person's seconds per card.

### A router (`router`)

It asks whether a router that sends counting, filtering and ordering questions to a query over frontmatter and links, and the rest to text retrieval, does better than the best single method.

```bash
uv run python -m lrr.next.router.run --stage llm-free   # training, model, gold, routes, retrieval__<corpus>__<method>, reproduce, ceiling
uv run python -m lrr.next.router.latency --rounds 5     # latency
uv run python -m lrr.next.router.run --stage compose    # composed, composed_check, llm_router, once the main paid run has answer rows
uv run python -m lrr.next.router.summary                # next_router__{routing,router_pairs,sweep,training,gold,reproduce,ceiling,ceiling_pairs,latency}.csv
```

`latency` is the timed pass. The `llm-free` stage also times each gold query and each database build once, and the `gold` table reports those times as `median_ms` and `build_s`, so run that stage alone as well when those two columns are to be reported. The `compose` stage makes no call. It reads the text2sql and text-arm answer rows of the main study's paid run, and before that run exists it says so and exits with status 0. Once it has written rows, the summary adds the composed tables (`composed_check`, `composed`, `composed_pairs`, `wrong_route`, `llm_router`).

## Which command produces which file

| File | Written by |
|---|---|
| `data/vault/{S,L,XL}/` | `python -m lrr.vault.build --size {S,L,XL}` |
| `data/questions/vault.jsonl` | `python -m lrr.vault.questions` |
| `data/musique/paragraphs.jsonl`, `data/questions/musique.jsonl` | `python -m lrr.musique` |
| `results/raw/bench/vectors__{S,L,XL}.jsonl` | `python -m lrr.bench.run_vectors --size ...` (called by `scripts/bench_storage.sh`) |
| `results/raw/bench/lexical__{S,L,XL}.jsonl` | `python -m lrr.bench.run_lexical --size ...` (called by `scripts/bench_storage.sh`) |
| `results/raw/bench/graph__{S,L,XL}.jsonl` | `python -m lrr.bench.run_graph --size ...` (called by `scripts/bench_storage.sh`) |
| `results/raw/bench/ann_probe__{size}.jsonl` | `python -m lrr.bench.probe_ann --size ...` |
| `results/raw/retrieval/{corpus}__{method}__{embedder}.jsonl` | `python -m lrr.run_retrieval --corpus ... --embedder ...` |
| `results/raw/retrieval_latency/{corpus}__{embedder}.jsonl` | `python -m lrr.retrieval.latency --corpus ... --embedder ...` |
| `results/raw/index/{corpus}__{embedder}.jsonl` | `python -m lrr.index_stats --corpus ...` |
| `results/raw/kg/{corpus}__triples.jsonl` | `python -m lrr.arms.kg --corpus ... --max-usd ...` |
| `results/raw/generation/{corpus}__{arm}__r{repeat}.jsonl` | `python -m lrr.run_generation --corpus ... --arms ... --max-usd ...` |
| `results/raw/generation/contexts__{corpus}.jsonl` | `python -m lrr.run_generation` (the context texts the rows refer to) |
| `results/raw/generation/plans/invocations.jsonl`, `results/raw/judge/plans/invocations.jsonl` | `python -m lrr.run_generation`, `python -m lrr.judge` (one line per arm an invocation opened: what it was meant to ask or grade) |
| `results/raw/judge/{corpus}__{arm}__r{repeat}__{judge}.jsonl` | `python -m lrr.judge --corpus ... --arms ... --max-usd ...` |
| `results/summary/bench_vectors.csv`, `bench_lexical.csv`, `bench_graph.csv`, `ann_probe.csv` | `python -m lrr.bench.summary` |
| `results/summary/retrieval.csv`, `retrieval_vs_dense.csv`, `retrieval_pairs.csv`, `retrieval_conditions.csv`, `retrieval_latency.csv`, `index_build.csv` | `python -m lrr.summary` |
| `results/summary/generation.csv`, `generation_vs_dense.csv`, `costs.csv` | `python -m lrr.summary_generation` |
| `results/summary/ragas.csv`, `judge_agreement.csv`, `judge_vs_exact_match.csv` | `python -m lrr.summary_judge` |
| `results/environment.json` | `python -m lrr.env` |
| `results/report/index.html` | `python -m lrr.report.build` |
| `results/charts/*.png` | `node tests/figures.mjs` in `report/` (after the report is built) |
| The results block in `README.md` | `python -m lrr.report.readme` |
| `data/raw/obsidian-tasks/`, `data/raw/pg_textsearch/`, the `lrr-postgres-textsearch` image, the ParadeDB image, `intfloat/e5-base-v2` in the model cache | `./scripts/fetch_next.sh` |
| `data/raw/real_vault/` (draw state, log, packets, top-five lists; the model sessions write the replies) | `python -m lrr.next.real_vault.protocol draw`, `check` and `pool`, `python -m lrr.next.real_vault.run v1-trial` |
| `data/questions/tasks_docs_v1.jsonl`, `data/questions/tasks_docs.jsonl`, `data/questions/tasks_docs_log.jsonl`, and `data/questions/tasks_docs_2k.jsonl` when pooling leaves a question out | `python -m lrr.next.real_vault.protocol assemble --version {1,2} --vendor ... --model ROLE=NAME ...` |
| `results/raw/next/real_vault/` | `python -m lrr.next.real_vault.run final` |
| `results/summary/next_real_vault__{corpus,pools,protocol,overlap,retrieval,pairs,power,reproduction}.csv` | `python -m lrr.next.real_vault.summary` |
| `results/raw/next/same_subject/` (variant vaults in `data/cache/next/same_subject/`) | `python -m lrr.next.same_subject.run --stage {published,primary,sweep}` |
| `results/summary/next_same_subject__{vaults,df,proof,reproduce,index_build,retrieval,pairs,conditions,contrasts,subsets,two_note,sweep,decision}.csv` | `python -m lrr.next.same_subject.summary` |
| `results/raw/next/same_subject/vectors.jsonl` and `results/summary/next_same_subject__vectors.csv` | `python -m lrr.next.same_subject.vectors` (the summary leaves this table in place) |
| `results/raw/next/link_rank/` | `python -m lrr.next.link_rank.run --corpus ... --stages {quality,latency}` |
| `results/summary/next_link_rank__{quality,pairs,decisions,answer_rank,sweep,latency,stages,checks}.csv` | `python -m lrr.next.link_rank.summary` |
| `results/raw/next/embed_gap/` | `python -m lrr.next.embed_gap.run {checks,cost,retrieval,probe,geometry}` |
| `results/summary/next_embed_gap__{retrieval,retrieval_pairs,lead_pairs,diagnostic_retrieval,diagnostic_pairs,reproduce,probe,probe_pairs,reproduce_probe,templates,geometry_links,geometry,cost}.csv` | `python -m lrr.next.embed_gap.summary` |
| `results/raw/next/pg_bm25/` | `python -m lrr.next.pg_bm25.quality --size ...`, `python -m lrr.next.pg_bm25.timed --size ... --part {lexical,hybrid}` |
| `results/summary/next_pg_bm25__{quality,pairs,decisions,decomposition,interactions,agreement,lexical,hybrid_timing,checks,reproduce,engines}.csv` | `python -m lrr.next.pg_bm25.summary` |
| `results/raw/next/global_q/` | `python -m lrr.next.global_q.questions`, `communities`, `coverage` and `costs` (no model), `python -m lrr.next.global_q.stage --corpus ... --max-usd ...` (paid) |
| `results/summary/next_global_q__{coverage,communities,retention,costs,reproduce}.csv`, `next_global_q__{answers,contrasts,sensitivity,division}.csv` | `python -m lrr.next.global_q.summary_nollm`, `python -m lrr.next.global_q.summary` |
| `results/raw/next/store_ops/filtered__XL.jsonl`, `writes__XL.jsonl`, `concurrency__XL.jsonl` (`concurrency_busy__XL.jsonl` with `--busy`) | `python -m lrr.next.store_ops.run_filtered`, `run_writes`, `run_concurrency` (each with `--size XL`) |
| `results/summary/next_store_ops__{filtered,filtered_pairs,filter_cost,reproduce}.csv`, `next_store_ops__{writes_throughput,writes_phases,writes_pairs,concurrency,mixed,concurrency_busy,mixed_busy}.csv` | `python -m lrr.next.store_ops.summary_filtered --size XL`, `python -m lrr.next.store_ops.summary_ops --size XL` |
| `results/raw/next/judge_cal/` (sheets with their keys, graded exports, grade rows) | `python -m lrr.next.judge_cal.sample`, `python -m lrr.next.judge_cal.ingest --graded ... --grader ...` |
| `results/summary/next_judge_cal__{status,agreement,confusion,contrast}.csv` | `python -m lrr.next.judge_cal.summary` |
| `results/raw/next/router/` | `python -m lrr.next.router.run --stage {llm-free,compose}`, `python -m lrr.next.router.latency` |
| `results/summary/next_router__{routing,router_pairs,sweep,training,gold,reproduce,ceiling,ceiling_pairs,latency}.csv`, and `next_router__{composed_check,composed,composed_pairs,wrong_route,llm_router}.csv` once the compose stage has rows | `python -m lrr.next.router.summary` |
| `results/environment_next.json` | `python -m lrr.next.environment` |

Prefix every `python -m` with `uv run`, or, for the follow-up rows, with `./scripts/pinned.sh <folder> <commit> --` (see [Runs pinned to a commit](#runs-pinned-to-a-commit)). `retrieval_conditions.csv`, `generation_vs_dense.csv`, `judge_agreement.csv` and `judge_vs_exact_match.csv` are only written when the data they compare exists. `retrieval_pairs.csv` compares two methods on one corpus; `retrieval_conditions.csv` compares one method with itself on a larger vault or with the smaller embedding model. Both are paired over the same questions. One table of the report has no file: for the opaque-id and alias questions, which name one note and are answered by a note it links to, `src/lrr/report/two_note.py` counts from `results/raw/retrieval/` how often each method has the start note, the answer note, both or neither in its top five.

## Repository layout

```text
src/lrr/          Python package
  vault/          vault generator, question builders, Markdown parser
  retrieval/      shared index and the retrieval methods
  arms/           generation arms: simple, agentic (LangGraph), kg, text2sql
  bench/          storage back ends, measuring harness, benchmark runners, summaries
  report/         report builder and its data loading
  next/           follow-up experiments, one package each, and what they share (common.py, environment.py)
mcp-vault/        read-only MCP server for a vault (TypeScript) and its Playwright API tests
report/           report templates, styles, chart code and Playwright page checks
scripts/          shell entry points for each group of runs, the verify gate, fetch_next.sh and pinned.sh
docker/           the Dockerfile of the Postgres image with pg_textsearch
tests/            pytest suite
data/             vaults, question sets, MuSiQue paragraphs, embedding and index caches
results/          raw rows, summary CSVs, environment record, built report
docker-compose.yml  Postgres + pgvector, Qdrant, Neo4j, and the two Postgres servers of pg_bm25
.github/workflows/pages.yml  copies results/report/index.html to GitHub Pages on each push to main that changes it
LICENSE           MIT, for the code
LICENSE-CONTENT   CC BY 4.0, for the report, the charts, the generated vault and the result files
NOTICE            third-party data and its licences
CITATION.cff      how to cite the study
```

## Tests

```bash
uv run pytest                                  # unit tests; no Docker, no API keys
docker compose up -d postgres qdrant neo4j && LRR_DOCKER_TESTS=1 uv run pytest tests/test_bench_docker.py
(cd mcp-vault && npx playwright test)          # starts two copies of the server on data/vault/S
uv run python -m lrr.report.build && (cd report && npx playwright test)
./scripts/verify.sh                            # import check, pyright, ruff, pytest with coverage, mcp-vault and report page checks, secrets scan
```

The Docker tests are off unless `LRR_DOCKER_TESTS=1`, and they rebuild the tables the storage benchmark uses, so do not run them between benchmark runs. The report checks open `results/report/index.html` from disk, so build it first. The three tests in `tests/test_vault_mcp.py` that start the real MCP server are skipped until `npm ci` has run in `mcp-vault`. The tests need a git checkout, because the code version comes from git, and in a copy of the tree without `.git`, such as a zip download, it reads `unknown` and 8 tests in `tests/test_next_global_q_costs.py`, `tests/test_next_global_q_paid.py` and `tests/test_next_global_q_run.py` fail with "code 'unknown' does not name a code version".

## Data and licences

- The vault is generated by this repository from a fixed seed and contains no third-party text. `data/vault/S` is committed; `data/vault/L` and `data/vault/XL` are in `.gitignore` and are rebuilt by `lrr.vault.build`.
- MuSiQue is CC BY 4.0 (https://github.com/StonyBrookNLP/musique). `src/lrr/musique.py` downloads the dev file from a Hugging Face mirror at a pinned revision. The paragraph file in `data/musique/` is not committed (`.gitignore`), but text from MuSiQue is. `data/questions/musique.jsonl` holds the sampled questions and answers, and `results/raw/generation/contexts__musique.jsonl` holds the paragraphs that the answer runs retrieved. The paragraphs are Wikipedia text, so the files under `data/` and `results/raw/` whose name contains `musique` are distributed under CC BY-SA 4.0, with the attribution in `NOTICE`.
- Models: `BAAI/bge-base-en-v1.5` and `BAAI/bge-small-en-v1.5` are MIT; the reranker `BAAI/bge-reranker-v2-m3` is Apache-2.0. They are downloaded at run time.
- The real vault of the follow-up `real_vault` is the documentation of the Obsidian Tasks plugin (https://github.com/obsidian-tasks-group/obsidian-tasks), MIT, copyright (c) 2021 Clare Macrae, Ilyas Landikov and Martin Schenck. `scripts/fetch_next.sh` checks out its `docs` folder at commit `57b1fcb08b3261388c667c818e1e8009ff9931e9` into `data/raw/obsidian-tasks`, which git ignores, and `src/lrr/next/real_vault/settings.py` pins the same commit; the loader stops when the checkout sits at another commit or a file under `docs` has changed. The checkout keeps the upstream `LICENSE` file. The MIT licence asks that its copyright and permission notice go with every copy or substantial portion of the documentation, so keep the notice with anything that copies its text, such as the checkout and the packets under `data/raw/real_vault/packets/`, which hold whole notes.
- The repository commits three question files of the real vault: `data/questions/tasks_docs_v1.jsonl` (the questions kept after the model checks), `data/questions/tasks_docs.jsonl` (version 2, after pooled adjudication, the primary set) and `data/questions/tasks_docs_log.jsonl` (the protocol log, with every slot and reply). The second `assemble` writes a fourth file, `data/questions/tasks_docs_2k.jsonl`, only when pooled adjudication finds one note that alone answers a two-note question. That file holds every question, the left-out ones with their original evidence groups, and `run final` scores it as one more condition. The committed set has no such file. `claude-opus-5-5` wrote the questions and `claude-sonnet-5-5` checked every question except the four backlink questions, whose answer the code checks against the pages that link to the named page. Every question records the models of its roles and their vendor. The files derive from the documentation, so the attribution above applies to them. They hold each evidence quote as offsets into the pinned files with a SHA-256 of the passage, not as text.
- The follow-up `embed_gap` adds the embedding model `intfloat/e5-base-v2`, which is MIT, at the revision `src/lrr/embed.py` pins. `scripts/fetch_next.sh` downloads it.
- The follow-up `pg_bm25` runs two Postgres extensions, with the licences that `LICENCES` in `src/lrr/next/pg_bm25/settings.py` records for its engines table: pg_textsearch 1.6.1 (PostgreSQL licence), installed from its Debian package into the local image `lrr-postgres-textsearch:1.6.1-pg17` (the package carries no licence text of its own), and ParadeDB's pg_search (AGPL-3.0), in the ParadeDB image that `docker-compose.yml` pins by digest. The repository holds neither; `scripts/fetch_next.sh` fetches both.
- The other follow-ups use the generated vaults and the MuSiQue slice. `same_subject` writes its variant vaults to `data/cache/next/same_subject/`, which git ignores.
- The code is under the MIT licence (`LICENSE`). The report, the charts, the generated vault, the question files this repository writes and the result files are under CC BY 4.0. `LICENSE-CONTENT` lists them, and everything it does not list is under MIT. The files derived from MuSiQue are under CC BY-SA 4.0. `NOTICE` lists them and gives the third-party attributions. To cite the study, use `CITATION.cff`.

## Reproducibility notes

- Seeds: the vault, the MuSiQue sample, the bootstrap and the judge's long-context sample all use `20261209`. The vault sizes share that seed, and `data/vault/S/MANIFEST.json` records a content hash.
- Pinned versions: embedder and reranker revisions are set in `src/lrr/embed.py`, the MuSiQue mirror revision and file hash in `src/lrr/musique.py`, and container images by tag in `docker-compose.yml`. `python -m lrr.env` writes `results/environment.json` with the machine, package versions, image digests, model revisions and the git commit.
- Statistics (`src/lrr/stats.py`): each mean of a score between 0 and 1 carries a 95% Wilson score interval over questions, computed from the sum of the scores and the number of questions. Method comparisons are paired bootstraps on the same questions (10,000 draws), with a two-sided p-value that counts the observed sample as one more draw, so it is never zero. The p-values are not adjusted for the number of comparisons. The report says one method beats another only when the paired 95% interval excludes zero, and the build stops if a sentence claims more.
- Provenance: every raw row of these kinds (retrieval, method latency, index timing, storage benchmark, recall probe, answers) records the git commit and a code version. The judge rows, the knowledge-graph triples and the stored contexts record neither. The rows that score questions add a hash of the question file, and retrieval rows also record the chunking, the time and the load average. The code version is a hash of `src/` and `uv.lock` as committed, leaving out `src/lrr/report/`, which only reads the summaries and writes the page. It gains `+dirty` and a digest of the changes when the tree had any. It stays the same across commits that change only text or the page builder, so results survive an edit to the README or the report. `lrr.summary` and `lrr.bench.summary` refuse to combine files written by different code, files that disagree on chunking or questions, files without a code version, and a retrieval file whose method no longer exists. Of the 107 summary CSVs, 98 carry `code` and `commit` columns. `generation.csv` carries `code` only, and `costs.csv`, `generation_evidence.csv`, `generation_hops.csv`, `generation_pairs.csv`, `generation_vs_dense.csv`, `judge_agreement.csv`, `judge_vs_exact_match.csv` and `ragas.csv` carry neither.
- The report names the code versions behind its tables. `python -m lrr.report.build` stops when a table came from uncommitted code or carries no code version; `--draft` builds anyway and marks the page as a draft, and `--results DIR --out FILE` builds from another results folder.
- Checks on the text: before release an audit recomputed the report's comparison sentences from the raw rows, and a second check tried to overturn each finding. The 77 findings that stood were resolved in commit `c2f6e7b` of the development history, and each change was checked against the raw rows again. A second pass opened each of the 43 sources the page cites (the BM25 monograph only as far as its abstract) and changed 16 sentences that credited a source with more than it says, most often with one of this study's own settings. Neither pass is an independent review, because nobody outside the project has checked the report.
- History: the public history of this repository starts from one commit that holds the whole tree, and the development history before it is not published. The commit ids in this README, in the report, in `results/environment.json` and `results/environment_next.json` and in the `commit` field of the raw rows and the summary tables therefore do not resolve here, and the commit dates that showed each follow-up's settings were committed before its results are not public. The Python code under `src/` differs from the last development commit only in comments and docstrings, one of which is the help text of `lrr.next.real_vault.protocol`. Outside `src/`, the tests differ in comments and docstrings, except that three tests in `tests/test_vault_mcp.py` have a wider skip condition and one test and its table have new names. The manifests (`pyproject.toml`, the two `package.json` files and their lock files) carry licence, author, readme and link metadata, and the report's templates, one style rule and one browser test changed. The code version covers `src/` and `uv.lock` only, and the edits under `src/` are enough to change it, so no stored `code` value equals the code version of this tree. Two summaries show it. `python -m lrr.next.link_rank.summary` stops on the committed rows ("summarize at the code that wrote them") until that follow-up's passes are run again, and `python -m lrr.next.judge_cal.summary` stamps its status table with the new code version. A third summary, `python -m lrr.next.global_q.summary_nollm`, reads a vault as well as the rows, so it needs vault L built first and stops with a `KeyError` on a note title without it. In the first commit its tables came from a run made before the paid stage wrote its rows. So `next_global_q__costs.csv` had no measured cost and showed 0.0 as the build cost of the community arms, `next_global_q__retention.csv` was missing, and the report said that the retention table was not in that edition. The commit that added `next_global_q__retention.csv` replaced those tables with the ones of a run made after the paid stage, with vault L built, and the report has shown the retention table since. The other summaries rebuild the committed tables from the committed raw rows unchanged.
- Redacted identifiers: the raw rows differ from the development history in one way. The error text of 280 rows holds `req_REDACTED` where the provider's request id stood, and 2 rows hold `org-REDACTED` where an organisation id stood. The redaction changed no score, count or table. The judge-calibration frame digest in the status table (`ffcf235c1495e`) was taken over the rows before that change, so `frame_digest` over the published rows gives `fe25d444c9221`, and a sheet drawn again from the published rows gets new card, item and sheet ids.
- The code version in a summary table names the code that wrote its raw rows. The raw rows committed on 2026-12-09 were written by code `b567c34b13`. The summary tables were then recomputed from those rows at commit `9f32538`, which keeps six decimals in the summaries instead of four and adds comparisons (questions ahead and behind, contrasts between vault sizes, the recall of the build that was timed). Every cell of the earlier tables agrees with the new ones at its earlier precision. Rows written from that commit on carry a new code version, and `lrr.summary` refuses to combine them with the committed files of the same corpus and embedding model, so rerun a corpus in full or leave it.
- Storage benchmark protocol (`src/lrr/bench/harness.py`):
  - each store is rebuilt `--builds` times (default 5) and queried in `--rounds` passes (default 5);
  - the store order rotates on every pass, and so does the order of one store's search settings; one extra warm-up pass runs first and is discarded;
  - each row keeps the load average, the count of failed or short answers and what the store reports about its own index; a build row also keeps the load read just before the build started;
  - rows carry a format number, and `lrr.bench.summary` refuses a file written before the current format instead of reading it with guesses: delete it or rerun that size;
  - vector quality is recall@10 against exact search; summaries report medians with the lowest and highest repeat;
  - every Neo4j build starts on a new data volume, and its size is read after a clean restart, because Neo4j store files never shrink.
- Method latency (`src/lrr/retrieval/latency.py`) is measured apart from the quality runs: a seeded sample of up to `PER_TYPE` answerable questions per type, one discarded warm-up round, then `LATENCY_ROUNDS` rounds in which the methods take turns in rotated order.
- Index-build steps are timed without the embedding cache, after a throwaway call that loads the model.
- Answer scoring (`src/lrr/metrics.py`): vault answers are matched by kind: a text answer after normalising case and punctuation, a date in any of three written forms, a number read from free text without taking a record id such as `INC-1029` for it, or a list compared as a set. The public set uses the SQuAD rules (lower case, no punctuation or articles, best match over the reference answers) with one departure: accents and Unicode dashes are folded on both sides first, which changes the outcome for four reference answers of the slice.
- The generator runs with its API defaults (adaptive thinking, no sampling parameters), so its answers are not reproducible bit for bit. That is why every arm runs three times.
- In the follow-ups (`src/lrr/next/common.py`), every raw row carries the `code` and `commit` that its pass took once as it started, a raw file and a table each hold one code version, and every table carries the `code` and `commit` of the raw rows behind it. Under the repository's `results/`, `lrr.next.common` refuses a row or a table from code with uncommitted changes; a trial points `LRR_NEXT_RESULTS` at a scratch folder instead. The follow-ups therefore run from pinned copies (`scripts/pinned.sh`), worktrees of one commit that nothing edits, and `collect` brings their results into the main checkout.
- Each follow-up runs at a commit of its own, so its rows carry a code version of their own, which can differ from the main runs' `b567c34b13` and from the other follow-ups'. The report's Reproduce section names the code version behind each table. A follow-up that compares with a published method runs it again at its own code and writes a reproduction table that says whether the published per-question scores came back.
- `python -m lrr.next.environment` writes `results/environment_next.json` as the follow-ups run, with the fields of `results/environment.json` read at that moment and the two Postgres containers of `pg_bm25`. `results/environment.json` keeps describing the published runs.

## What the code contacts

- Hugging Face Hub, on first use: the two embedding models, the reranker, and the MuSiQue file. Later runs read the local cache; `HF_HUB_OFFLINE=1` keeps them off the network.
- `openaipublic.blob.core.windows.net`, on first use: tiktoken downloads the `o200k_base` token table and caches it (`TIKTOKEN_CACHE_DIR` chooses where).
- Docker's registry, for the three service images of the main study. The follow-ups add the ParadeDB image (see `scripts/fetch_next.sh` below).
- The paid stages only: `api.anthropic.com` receives the questions and the retrieved text, and `api.openai.com` receives questions, answers, reference answers and retrieved text for grading. `src/lrr/egress.py` switches off two things that would otherwise report elsewhere: Ragas usage tracking, and LangSmith tracing when the shell has it on.
- The report page loads its fonts from Google Fonts and two chart libraries from jsDelivr, pinned by hash. Its data is inside the file.
- `scripts/fetch_next.sh`, for the follow-ups only, reaches GitHub for the Obsidian Tasks repository (a sparse clone, then one commit's `docs` folder) and for the pg_textsearch release file, Docker's registry for the ParadeDB image and for `pgvector/pgvector:1.0.0-pg17`, the image of the `postgres` service and the base of the textsearch image, and the Hugging Face Hub for `intfloat/e5-base-v2`, without sending a token (`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`). The two new Postgres services listen on 127.0.0.1 only, as the others do. A pinned copy sets `HF_HUB_OFFLINE=1` when the shell leaves it unset, so a run from it reads models from the local cache only unless the shell sets another value.
- The paid stage of `global_q` reaches `api.anthropic.com` and `api.openai.com` through the main study's clients. The generator receives the global questions with the text each arm puts in its prompt (community summaries, note text or retrieved text), and the judge receives the theme questions, their answers and their reference sentences. The question protocol of `real_vault` calls no model API, because the person who runs it hands the packets to model sessions outside this code. The grading sheet of `judge_cal` is a local HTML file whose content security policy allows no network request.
