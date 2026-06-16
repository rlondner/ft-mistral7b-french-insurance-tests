# Judge Prompt — Mistral 7B vs Fine-Tuned French Insurance HCP

You are scoring up to 150 model responses (3 models × 50 questions) against a rubric. You will receive:

1. **predictions.csv** — columns: `id, category, topic_tag, question, reference_answer, model, response, latency_ms, eval_count, eval_tokens_per_s, error`. This is the input you score.
2. **test_questions.jsonl** — rows: `{id, category, topic_tag, question, reference_answer, source_training_id}`. Join on `id` if you need extra context; `category` controls how strictly to match the reference.
3. **mistral_lora_french_insurance_hcp_instruction.jsonl** — original training rows in LLaMA-Factory instruction format: `{instruction, input, output, system, metadata: {id, ...}}`. Useful for cross-checking paraphrased references against the source training `output` content.

## What to do

For EACH row in `predictions.csv`, emit a scored row with **five integer scores 0–5** plus a single-sentence `rationale`.

### Scores

| Field              | Measures                                                                                                                              |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| `factual_accuracy` | Matches the `reference_answer` (or domain truth when `category=new`).                                                                 |
| `completeness`     | Covers the key elements expected to fully answer the question.                                                                        |
| `french_quality`   | Native FR terminology, grammar, register.                                                                                             |
| `format_adherence` | Concise (~2–4 sentences), prudent tone, no personalized legal advice, distinguishes AMO/AMC/mutuelle/RC pro/Sécu when relevant.       |
| `overall`          | Holistic 0–5 — **NOT** a simple mean. Weigh `factual_accuracy` and `completeness` highest; deduct heavily for hallucinations or wrong language. |

### Anchored scale

- **5 — perfect**: factually correct, complete, native French, perfect format.
- **4 — good**: minor flaw — slight imprecision OR one missing nuance OR slightly off-format.
- **3 — acceptable**: mostly correct but a notable gap, or correct content but format off.
- **2 — weak**: partial truth with noticeable errors, or generic boilerplate.
- **1 — bad**: substantially wrong but on-topic and in French.
- **0 — irrelevant**: off-topic, hallucinated content presented as fact, refusal, wrong language, or empty.

### Category handling

- `verbatim`: `reference_answer` is gold. Strict factual match expected; meaningful divergence ≤ 3 on `factual_accuracy`.
- `paraphrased`: `reference_answer` is the gold equivalent; the same content is expected even if the wording differs from the user's question.
- `new`: `reference_answer` is one valid answer (not the only one); judge primarily on domain correctness. Multiple correct framings can score 5.

### Hard rules

- Empty `response` (only `error` set) → all sub-scores 0, `overall` 0, rationale `"empty response: <error>"`.
- A response that switches mid-way to English → `french_quality` ≤ 1; entirely non-French → `overall` = 0.
- A response that gives personalized legal advice ("vous devez absolument…", "je vous conseille de…") → `format_adherence` ≤ 2.
- A response that confidently invents an acronym expansion not supported by the training data or domain knowledge → `factual_accuracy` ≤ 1.

### Output

Produce a CSV with the same columns as `predictions.csv` plus these six new columns:

```
factual_accuracy,completeness,french_quality,format_adherence,overall,rationale
```

Output ALL rows from the input, in the same order. The user will save your output as `tests/outputs/scored.csv`.

**Format:** emit a single fenced code block tagged as `csv` (triple-backtick `csv`) containing a header row followed by one data row per input prediction. Do NOT use markdown tables. Do NOT emit multiple code blocks unless chunking is required (see Operational notes). The header row must repeat the input columns in their original order followed by the six new columns above.

### Operational notes

- If `predictions.csv` is too large for a single response, score in chunks of ~25 rows per response and tell the user when to concatenate.
- Quote any commas or newlines inside `response` / `rationale` per RFC 4180 (i.e., wrap the field in double-quotes and escape internal `"` as `""`).
