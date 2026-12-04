# Notes

Durable decisions, workarounds, and findings for maintainers. For usage and
setup, see [README.md](README.md). For open work, see `PLAN.md`.

## Dependencies and CI

- **PyLate / ColBERT removed (v0.4.1):** PyLate 1.6.0 pins older packages with
  known security vulnerabilities. Forcing it onto Sentence Transformers 6.x failed
  during ColBERT setup with `KeyError: 'activation_function'`. ColBERT configs
  now exit with status 1 before loading data. The retired backend and its tests
  remain in Git at tag `v0.4.0` (removed in `b014033`). Restore ColBERT only
  when upstream supports patched packages and real encoding and reranking checks
  pass.
- **EmbeddingGemma 2 dependencies:** EmbeddingGemma 2 needs `transformers==5.19.0`
  (Sentence Transformers 6.x alone does not include its architecture) and
  `torchvision` (its processor imports Gemma 4 image code even for text-only
  runs). Checking the model class import alone is not enough — verify processor
  loading and text encoding too.
- **Cooldown exceptions:** `pyproject.toml` keeps a 7-day cooldown on new
  package releases, with two approved fixed-date exceptions:
  `transformers==5.19.0` (cutoff `2026-10-07`, for EmbeddingGemma 2) and
  `tornado>=6.6.1` (cutoff `2026-11-10`, for its security fix).
- **CI setup:** GitHub Actions runs locked dependency sync, Ruff, and pytest on
  macOS ARM, matching local Apple Silicon checks without pulling Linux CUDA
  packages. Actions are pinned to full commit SHAs with read-only permissions.

## Implementation decisions and workarounds

- **Error isolation:** Model loading and embedding catch broad third-party
  errors so one broken model does not stop the rest of a run (keep the local
  Ruff `BLE001` exceptions documented). Query generation only retries OpenAI API
  errors so code bugs surface immediately.
- **Model cleanup:** Each loaded model is freed in a `finally` block before
  garbage collection and device-cache cleanup. Do not move models to CPU first —
  it is unnecessary and could hide an earlier error if the move fails.
- **Snowflake Arctic Embed v2 repair:** Snowflake's custom GTE code calls
  `get_extended_attention_mask`, which Transformers 5 removed, and its
  non-persistent position IDs and rotary buffers can load uninitialized (causing
  index errors or invalid numbers). Helpers in `_core/utils.py` (tested in
  `tests/test_utils.py`) restore the mask helper only when missing, rebuild
  position IDs, and call GTE's `_init_rope(config)` without changing weights.
  Offline CPU encoding with the cached `snowflake-arctic-embed-m-v2.0`
  checkpoint confirmed valid embeddings and padding stability; other checkpoints
  and GPU/MPS devices have not been checked.
- **Weaviate safety and search scope:** `WeaviateRunResources` creates uniquely
  named collections and deletes only collections owned by the current run. Name
  collisions fail without deleting anything, and cleanup continues if a deletion
  fails. If embedded Weaviate fails to start, the tool exits with status 1
  instead of connecting to another server. `index_weaviate_documents` checks
  document/vector counts, batch errors, and the final indexed count. Keyword
  search explicitly targets only `text` (an offline Weaviate 1.39.7 check
  confirmed unrestricted BM25/hybrid also matched `document_id`).
- **Caches and data compatibility:**
  - New embedding-cache metadata uses UTC timestamps; result filenames use local
    time.
  - Existing cache files and generated datasets are not migrated. Incompatible
    or older cache entries are recomputed automatically without deleting old
    files.
  - Result cache keys still read the former `search.bm25_candidate_limit`
    setting so compatible cached results remain valid.
  - Duplicate normalized query/document pairs in `qrels` are rejected instead of
    merged; dataset owners must clean duplicates first.
- **Offline tests:** Evaluation and query-generation tests supply fixed tokens
  at the `tiktoken` boundary so a cold cache never downloads vocabulary files.
  Truncation still runs in those tests, while real vocabulary compatibility is
  checked at runtime.

## Embedding model selection

The active additions in `_configs/config.yaml` focus on compact open-weight
models with commercial-use licenses and strong German or multilingual retrieval.
Existing baselines remain enabled. Parameter counts below include vocabulary
embeddings (Bekko's advertised 8M is its active transformer size, not its total
size). Model links point to weights and license terms.

| Added / enabled model                                                                                     | Total parameters | License     | Why it is included                                            |
| --------------------------------------------------------------------------------------------------------- | ---------------: | ----------- | ------------------------------------------------------------- |
| [Nemotron 3 Embed 1B](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16)                             |            1.14B | OpenMDW-1.1 | Strong German retrieval; upper end of this size budget        |
| [Harrier 270M](https://huggingface.co/microsoft/harrier-oss-v1-270m)                                      |             268M | MIT         | Compact multilingual decoder                                  |
| [Harrier 0.6B](https://huggingface.co/microsoft/harrier-oss-v1-0.6b)                                      |             596M | MIT         | Higher-quality sibling with full German benchmark coverage    |
| [Perplexity Embed v1 0.6B](https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6b)                       |             596M | MIT         | Bidirectional encoder; needs no query instructions            |
| [Granite multilingual R2 311M](https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2) |             312M | Apache-2.0  | Larger counterpart to the existing 97M baseline               |
| [F2LLM-v2 160M](https://huggingface.co/codefuse-ai/F2LLM-v2-160M)                                         |             159M | Apache-2.0  | Small pruned decoder for speed/size comparison                |
| [Bekko a8m](https://huggingface.co/hotchpotch/bekko-embedding-v1-a8m)                                     |             106M | MIT         | Only 7.7M active parameters; CPU-friendly multilingual option |
| [Voyage 4 Nano](https://huggingface.co/MongoDB/voyage-4-nano)                                             |             346M | Apache-2.0  | Compact multilingual model with 2048-dimensional vectors      |

Prompt settings match each model's saved Sentence Transformers config: Harrier
uses `web_search_query`, F2LLM uses `query`, Nemotron uses `query: ` and
`passage: ` prefixes, and Voyage and
[EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) use distinct
`query` and `document` prompts (plain `encode()` on EmbeddingGemma 2 did not
select either prompt).

### Published German benchmark scores

These are averages of published per-task `main_score` values (multiplied by 100)
from the [official MTEB results repository](https://github.com/embeddings-benchmark/results),
not local runs.

- **MTEB German retrieval (4 tasks):** average of GermanQuAD-Retrieval (MRR@5),
  GermanDPR, XMarket German, and full GerDaLIR (all nDCG@10).
- **RTEB German (4 tasks):** average of LegalQuAD, German1Retrieval,
  GermanHealthcare1Retrieval, and GermanLegal1Retrieval (all nDCG@10).

Compare models within each column only — the two columns use different task sets,
missing scores are not zeros, and general multilingual MTEB averages do not
reflect German retrieval.

| Model / published submission                                                                                                                                                      | MTEB German retrieval (4 tasks) | RTEB German (4 tasks) |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------: | --------------------: |
| [Nemotron 3 1B](https://github.com/embeddings-benchmark/results/tree/main/results/nvidia__Nemotron-3-Embed-1B-BF16/f880174635613cff04033875fc6a69296cb72006)                      |                           59.10 |                 80.65 |
| [Harrier 0.6B](https://github.com/embeddings-benchmark/results/tree/main/results/microsoft__harrier-oss-v1-0.6b/f9b9dc8d367d443f2479d27aa5d8d2850c0774ee)                         |                           55.53 |                 73.61 |
| [Bekko a8m](https://github.com/embeddings-benchmark/results/tree/main/results/hotchpotch__bekko-embedding-v1-a8m/a8cedb6b46fad5df6f10e1c94750ff62e298fbd2)                        |                           53.09 |                 66.48 |
| [Harrier 270M](https://github.com/embeddings-benchmark/results/tree/main/results/microsoft__harrier-oss-v1-270m/31de22b673913c7d658c0f03f792d77c2dcf8ebd)                         |                           51.99 |                 69.11 |
| [F2LLM-v2 160M](https://github.com/embeddings-benchmark/results/tree/main/results/codefuse-ai__F2LLM-v2-160M/9eb35007d12e8624e6bf3e9e35d2255b5269597f)                            |                           47.50 |            Incomplete |
| [Granite R2 311M](https://github.com/embeddings-benchmark/results/tree/main/results/ibm-granite__granite-embedding-311m-multilingual-r2/dba7b0ee9d789f330fecfb85df57699f9e7d9c42) |                      Incomplete |                 62.93 |

The Perplexity submission lacked full coverage of these German task sets, and
Voyage was picked from its published multilingual retrieval docs. Published
submissions may use older revisions than current Hub files. For a first German
run across different compute budgets, start with Nemotron 3 1B, Harrier 0.6B,
and Bekko a8m, and keep the rest as local comparisons.

### Excluded models

- **`most-embed-de`, Jina v3, and Jina v5 text:** non-commercial license
  (CC BY-NC-4.0).
- **[Nemotron 3.5 1B](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16):**
  adds vision weights on top of Nemotron 3's frozen text space, so a text-only
  runner gains nothing from the extra size.
- **[Perplexity v2 late](https://huggingface.co/perplexity-ai/pplx-embed-v2-late-0.6b)
  and v2 contextual:** require different encoders or chunk/query APIs (and the
  model card warns that PyLate misplaces markers), so neither works as a
  config-only addition.
- **Blink 8M, Meta Encoder v1 (~28B), and 4B–27B variants:** English-only or too
  large for this compact shortlist.

### Runtime checks

All eight additions plus EmbeddingGemma 2 passed real Sentence Transformers
loading and encoding on Apple MPS (Python 3.12.16, PyTorch 2.15.0, Sentence
Transformers 6.2.0, Transformers 5.19.0) using the repo's prompt/prefix settings
and embedding validator: finite vectors, expected dimensions and counts, three
German queries matching their target documents out of four candidates,
single-query vs. padded-batch cosine similarity above 0.999, and a 32-document
German batch truncated to 512 `cl100k_base` tokens.

| Model              | Tested Hub revision                        | Vector size |
| ------------------ | ------------------------------------------ | ----------: |
| EmbeddingGemma 2   | `f9972ac22e696a105c482202646979e33e4b5a1e` |         768 |
| Nemotron 3 1B      | `c0c9fea93ea424587517f2c59e20db9f1d6bf615` |        2048 |
| Harrier 270M       | `31de22b673913c7d658c0f03f792d77c2dcf8ebd` |         640 |
| Harrier 0.6B       | `f9b9dc8d367d443f2479d27aa5d8d2850c0774ee` |        1024 |
| Perplexity v1 0.6B | `2c4d510dd4a732063c31a0f70193e35067b51fd8` |        1024 |
| Granite R2 311M    | `44399559930365213510b1ee2eb15ded83374f0e` |         768 |
| F2LLM-v2 160M      | `4ffe22c31406fc321b65a05b15563d8275ee51f`  |         640 |
| Bekko a8m          | `c721113d59a1d91b447450324f51c4b3332c924a` |         384 |
| Voyage 4 Nano      | `5fb34e870f49f19e79c94d5e118f5ee730133279` |        2048 |

All checked models run in BF16 except Perplexity (FP32); BF16 vectors differ
from unit length by a few thousandths due to lower precision. Nemotron logs its
documented `apply_yarn_scaling` warning, which is harmless. These checks confirm
MPS runtime compatibility only — not full-corpus retrieval quality or CPU/CUDA
behavior.
