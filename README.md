# Mistral 7B vs French Insurance LoRA — Benchmark Suite

Reproducible benchmark comparing a base **Mistral 7B** model against two fine-tuned variants on **French insurance Q&A for healthcare professionals (HCP)**. A Python runner queries each model via [Ollama](https://ollama.com), records all responses to CSV, and Claude (as LLM-as-judge) scores them against a frozen rubric. A summarizer then prints a leaderboard plus per-category, per-dimension, and latency breakdowns.

## Models compared

| Tag (Ollama)                     | Description                                                                              | System prompt at inference |
| -------------------------------- | ---------------------------------------------------------------------------------------- | -------------------------- |
| `mistral:7b`                     | Stock Mistral 7B v0.3 (Ollama's default base model)                                       | **YES** (training preamble) |
| `mistral-insurance-fr`           | LoRA fine-tuned on French insurance HCP — merged FP16 — [HF: goldthinger/mistral7b-french-insurance](https://huggingface.co/goldthinger/mistral7b-french-insurance) | NO                         |
| `mistral-insurance-fr-gguf-q8`   | Same fine-tune, GGUF Q8 quantized — [HF: goldthinger/mistral7b-french-insurance-GGUF](https://huggingface.co/goldthinger/mistral7b-french-insurance-GGUF) | NO                         |

The asymmetric system prompt is intentional: it tests whether the fine-tune internalized the persona. The base model gets the original training preamble for fairness; the fine-tuned variants must rely on what they learned.

## Prerequisites

- **Python 3.10+** (3.11 used during development).
- **Ollama** installed and running on `http://localhost:11434`.
- The three Ollama models above must be pulled locally (see "Pulling the models" below).
- ~15 GB free disk space for the three model weights combined.
- ~30 minutes for the full benchmark run on a 7B-class model.

## Pulling the models

The base model comes from Ollama's registry directly:

```powershell
ollama pull mistral:7b
```

The two fine-tuned variants are published on Hugging Face; pull them into Ollama via the GGUF + Modelfile route. Example for the merged FP16 variant (use the FP16 GGUF available at the HF repo) and the Q8 variant:

```powershell
# Q8 (recommended — smaller, faster)
ollama pull hf.co/goldthinger/mistral7b-french-insurance-GGUF:Q8_0
ollama cp hf.co/goldthinger/mistral7b-french-insurance-GGUF:Q8_0 mistral-insurance-fr-gguf-q8

# Merged FP16 LoRA (larger; see the merged repo for the exact GGUF tag if applicable)
# See https://huggingface.co/goldthinger/mistral7b-french-insurance
ollama pull hf.co/goldthinger/mistral7b-french-insurance:latest
ollama cp hf.co/goldthinger/mistral7b-french-insurance:latest mistral-insurance-fr
```

Verify all three are present:

```powershell
ollama list
```

You should see at minimum `mistral:7b`, `mistral-insurance-fr`, and `mistral-insurance-fr-gguf-q8` in the output. If your local tags differ, either rename them (`ollama cp <source> <target>`) or pass `--models` on the runner CLI.

## Setup

Clone the repo and install Python dependencies:

```powershell
git clone <this-repo-url>
cd <repo>
pip install -r requirements.txt
```

Dependencies: `requests`, `pandas`, `pytest` (see `requirements.txt`).

## Run the benchmark

### 1. Build the 50-question test set (one-time)

```powershell
python build_questions.py
```

This reads `mistral_lora_french_insurance_hcp_instruction.jsonl` (the LoRA training data, bundled in this repo) and produces `test_questions.jsonl`:

- **20 verbatim** questions — sampled by stride from the training set; tests memorization.
- **20 paraphrased** — different wording, same intent as 20 other training questions; tests generalization to the persona.
- **10 new** — in-domain questions absent from training, with hand-authored reference answers; tests genuine domain learning.

The output `test_questions.jsonl` is frozen — re-running the build is idempotent.

### 2. Smoke test (3 inferences, ~30s)

```powershell
python run_benchmark.py --limit 1
```

Calls each of the 3 models on `q001` and appends rows to `outputs/predictions.csv`. Use this to verify Ollama is reachable and the three models respond.

### 3. Full run (150 inferences, ~20–40 min)

```powershell
python run_benchmark.py
```

Each `(model, question)` pair produces one deterministic response (`temperature=0, top_p=1, seed=42, num_predict=512`). Output is appended to `outputs/predictions.csv` with these columns:

```
id, category, topic_tag, question, reference_answer, model, response,
latency_ms, eval_count, eval_tokens_per_s, error
```

### Resuming or rerunning subsets

`run_benchmark.py` is **resumable**: any `(id, model)` pair already present in `predictions.csv` with a non-empty response and no error is skipped. To rerun a single model:

```powershell
python run_benchmark.py --models mistral-insurance-fr-gguf-q8
```

To start over completely:

```powershell
Remove-Item -Path outputs/predictions.csv
python run_benchmark.py
```

CLI options:

```
python run_benchmark.py
  [--models M1,M2,...]         # default: all 3 models
  [--limit N]                  # run only first N questions (smoke)
  [--out path/to/predictions.csv]
  [--questions path/to/test_questions.jsonl]
```

## Judge — score responses with Claude

The judging step is human-in-the-loop: you hand off `predictions.csv` to Claude in a fresh conversation and Claude emits a scored CSV.

1. **Start a fresh Claude conversation** (e.g., `/clear` in Claude Code, or a new chat at [claude.ai](https://claude.ai)).
2. **Paste the entire contents of `judge_prompt.md`** as your first message. This freezes the rubric, the scale anchors, and the output format.
3. **Attach three files** in that conversation:
   - `outputs/predictions.csv` (the model outputs to score)
   - `test_questions.jsonl` (the curated questions + references)
   - `mistral_lora_french_insurance_hcp_instruction.jsonl` (the training data — useful for cross-checking paraphrased references)
4. **Ask Claude to score every row.** Claude will emit a single fenced CSV code block containing all 150 rows with six new columns:

   ```
   factual_accuracy, completeness, french_quality, format_adherence, overall, rationale
   ```

5. **Save Claude's CSV output as `outputs/scored.csv`** (copy the contents of the fenced code block into the file).

The rubric in `judge_prompt.md` defines five 0–5 scores per row (4 sub-dimensions + 1 holistic `overall`) plus a one-sentence `rationale`. The judge is told to weight `factual_accuracy` and `completeness` highest, penalize hallucinations, and apply category-specific strictness (verbatim is gold; new is judged on domain truth alone).

If `predictions.csv` exceeds Claude's response budget, the prompt instructs it to chunk in ~25-row batches; concatenate the chunks into a single `scored.csv`.

## Summarize results

```powershell
python summarize.py
```

Reads `outputs/scored.csv` and prints four tables to stdout:

- **Leaderboard** — mean `overall` per model, ranked. Quick "who won".
- **Per-category** — mean `overall` per `(model, category)`. Compares memorization (`verbatim`) vs generalization (`paraphrased`, `new`).
- **Per-dimension** — mean per model of each sub-score (`factual_accuracy`, `completeness`, `french_quality`, `format_adherence`). Diagnoses *why* a model wins.
- **Latency** — median `latency_ms` and `eval_tokens_per_s` per model. Shows the quantization speedup.

Any rows that errored during the benchmark run (non-empty `error` field) are dropped from analysis to avoid skewing medians.

### HTML report

Pass `--html` to also write a self-contained, professionally styled HTML report (embedded CSS, no external assets) containing the same four tables, plus rank pills on the leaderboard, a leader-row tint carried across every table, and best-cell-per-column highlights (max for scores and throughput, min for latency).

```powershell
# Default filename: model-comparison_YYYY-MM-DD.html in the current directory
python summarize.py --html

# Or specify a path
python summarize.py --html report.html
```

CLI options:

```
python summarize.py
  [--scored outputs/scored.csv]
  [--html [FILE]]              # write HTML report; bare flag uses model-comparison_YYYY-MM-DD.html
```

## Interpreting the results

| Observation | Interpretation |
| --- | --- |
| FT > base on **verbatim** | Memorization confirmed — the fine-tune recalls training answers. |
| FT > base on **paraphrased** | Generalized to the persona / domain language. |
| FT > base on **new** | Genuinely learned the domain (not just strings). |
| FT ≈ base on **new**, FT > base elsewhere | Fine-tune is good at the training distribution but didn't internalize broader domain knowledge. |
| Q8 ≈ FP16 | Quantization is free for this use case. |
| Q8 < FP16 | Quantization cost visible — prefer FP16 for production. |
| Q8 latency ≪ FP16 latency | Expected — Q8 is ~30–50% faster on CPU/GPU inference. |

## Unit tests

The suite ships with mocked unit tests (no Ollama required):

```powershell
python -m pytest -v
```

Expected: **10 passed** (5 for `run_benchmark.py`, 5 for `summarize.py`). Tests cover wire payload construction, resumability semantics, error handling, leaderboard ordering, per-category and per-dimension aggregation, latency medians, and error-row filtering.

## Layout

```
.
├── README.md                                           # this file
├── SPEC.md                                             # design rationale (rubric, test-set strategy)
├── PLAN.md                                             # full implementation plan
├── requirements.txt                                    # Python deps
├── .gitignore
├── mistral_lora_french_insurance_hcp_instruction.jsonl # 343 LoRA training examples (frozen)
├── build_questions.py                                  # one-shot test-set generator
├── test_questions.jsonl                                # 50 frozen questions (generated)
├── run_benchmark.py                                    # Ollama runner
├── judge_prompt.md                                     # frozen rubric for Claude as judge
├── summarize.py                                        # leaderboard + breakdowns
├── test_run_benchmark.py                               # pytest
├── test_summarize.py                                   # pytest
└── outputs/                                            # runtime artifacts (gitignored)
    ├── predictions.csv                                 # raw model outputs
    └── scored.csv                                      # judge scores
```

## Design notes

- **Why asymmetric system prompts?** The base model needs scaffolding to know it should answer as a French insurance assistant; the fine-tuned models were trained with that preamble baked in. Giving only the base model the preamble levels the playing field for the persona axis while still testing whether the fine-tune internalized it.
- **Why deterministic generation?** `temperature=0, top_p=1, seed=42` makes runs reproducible. Two researchers running the same code on the same models should get bit-identical predictions (modulo Ollama version drift).
- **Why human-in-the-loop judging?** Avoids API costs and keeps the rubric inspectable. The `judge_prompt.md` is frozen, so two scoring runs are comparable.
- **Why a 50-question set?** Big enough to surface signal across categories; small enough that the full run finishes in 30 minutes and judging fits in a single Claude conversation.

See `SPEC.md` for the full design rationale and `PLAN.md` for the implementation breakdown.

## License

The training data, fine-tuned model weights, and this benchmark suite are released by [@goldthinger](https://huggingface.co/goldthinger) — see the respective HF repos for licensing.
