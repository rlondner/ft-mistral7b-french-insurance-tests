#!/usr/bin/env python3
"""Run benchmark across Ollama models, write predictions.csv."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
TESTS_DIR = Path(__file__).parent
QUESTIONS_FILE = TESTS_DIR / "test_questions.jsonl"
DEFAULT_OUT = TESTS_DIR / "outputs" / "predictions.csv"

DEFAULT_MODELS = [
    "mistral:7b",
    "mistral-insurance-fr",
    "mistral-insurance-fr-gguf-q8",
]

# Only the base mistral:7b receives a system prompt (the original training preamble).
# Fine-tuned variants are expected to have internalized the persona.
MODELS_WITH_SYSTEM = {"mistral:7b"}

BASE_SYSTEM_PROMPT = (
    "Tu es un assistant spécialisé en assurance santé française pour les professionnels de santé. "
    "Tu expliques les acronymes, garanties, remboursements, contrats collectifs, prévoyance, "
    "responsabilité professionnelle et conformité avec précision, pédagogie et prudence. "
    "Tu distingues toujours assurance, Sécurité sociale, mutuelle/complémentaire santé, prévoyance, "
    "et responsabilité civile professionnelle lorsque c’est pertinent. "
    "Tu ne donnes pas de conseil juridique personnalisé et tu recommandes de vérifier les conditions "
    "contractuelles."
)

CSV_COLUMNS = [
    "id", "category", "topic_tag", "question", "reference_answer",
    "model", "response", "latency_ms", "eval_count", "eval_tokens_per_s", "error",
]


def load_questions(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_existing(path: Path):
    """Return set of (id, model) pairs already successfully scored."""
    seen = set()
    if not path.exists():
        return seen
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("response") and not row.get("error"):
                seen.add((row["id"], row["model"]))
    return seen


def call_ollama(model: str, question: str, with_system: bool, timeout: int = 300):
    messages = []
    if with_system:
        messages.append({"role": "system", "content": BASE_SYSTEM_PROMPT})
    messages.append({"role": "user", "content": question})
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0,
            "top_p": 1,
            "seed": 42,
            "num_predict": 512,
        },
    }
    t0 = time.perf_counter()
    r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    r.raise_for_status()
    latency_ms = int((time.perf_counter() - t0) * 1000)
    data = r.json()
    content = data.get("message", {}).get("content", "")
    eval_count = int(data.get("eval_count", 0) or 0)
    eval_dur_ns = int(data.get("eval_duration", 0) or 0)
    eval_tps = round(eval_count / (eval_dur_ns / 1e9), 2) if eval_count and eval_dur_ns else 0.0
    return content, latency_ms, eval_count, eval_tps


def main():
    parser = argparse.ArgumentParser(description="Mistral insurance benchmark runner")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help="Comma-separated Ollama tags")
    parser.add_argument("--limit", type=int, default=None,
                        help="Run only first N questions (smoke test)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="Predictions CSV output path")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_FILE,
                        help="Test questions JSONL")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    seen = load_existing(args.out)
    is_new = not args.out.exists()

    with args.out.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if is_new:
            writer.writeheader()
        for q in questions:
            for model in models:
                key = (q["id"], model)
                if key in seen:
                    print(f"  skip (cached): {q['id']} @ {model}")
                    continue
                with_system = model in MODELS_WITH_SYSTEM
                print(f"  run: {q['id']} @ {model}", flush=True)
                row = {
                    "id": q["id"],
                    "category": q["category"],
                    "topic_tag": q["topic_tag"],
                    "question": q["question"],
                    "reference_answer": q.get("reference_answer") or "",
                    "model": model,
                    "response": "",
                    "latency_ms": 0,
                    "eval_count": 0,
                    "eval_tokens_per_s": 0,
                    "error": "",
                }
                try:
                    content, latency_ms, ec, etps = call_ollama(model, q["question"], with_system)
                    row["response"] = content
                    row["latency_ms"] = latency_ms
                    row["eval_count"] = ec
                    row["eval_tokens_per_s"] = etps
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {e}"
                writer.writerow(row)
                f.flush()

    print(f"\nDone. Predictions at {args.out}")


if __name__ == "__main__":
    main()
