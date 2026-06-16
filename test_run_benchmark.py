import csv
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest


@pytest.fixture
def tmp_questions(tmp_path):
    path = tmp_path / "test_questions.jsonl"
    rows = [
        {
            "id": "q001",
            "category": "verbatim",
            "topic_tag": "acronyms",
            "question": "Que signifie BRSS ?",
            "reference_answer": "Base de Remboursement de la Sécurité sociale.",
            "source_training_id": "hcp-insurance-0001",
        },
        {
            "id": "q002",
            "category": "new",
            "topic_tag": "rc-pro",
            "question": "Un remplaçant a-t-il besoin d'une RCP ?",
            "reference_answer": "Oui.",
            "source_training_id": None,
        },
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def _fake_response(content="Réponse modèle", eval_count=42, eval_duration_ns=1_000_000_000):
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {
        "message": {"role": "assistant", "content": content},
        "eval_count": eval_count,
        "eval_duration": eval_duration_ns,
    }
    return resp


def test_call_ollama_sends_system_when_requested():
    import run_benchmark
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["payload"] = json
        return _fake_response()

    with patch("run_benchmark.requests.post", side_effect=fake_post):
        run_benchmark.call_ollama("mistral:7b", "Question ?", with_system=True)

    assert captured["url"] == "http://localhost:11434/api/chat"
    roles = [m["role"] for m in captured["payload"]["messages"]]
    assert roles == ["system", "user"]
    assert captured["payload"]["options"] == {
        "temperature": 0,
        "top_p": 1,
        "seed": 42,
        "num_predict": 512,
    }


def test_call_ollama_omits_system_when_not_requested():
    import run_benchmark

    def fake_post(url, json=None, timeout=None):
        roles = [m["role"] for m in json["messages"]]
        assert roles == ["user"]
        return _fake_response()

    with patch("run_benchmark.requests.post", side_effect=fake_post):
        content, latency_ms, ec, etps = run_benchmark.call_ollama(
            "mistral-insurance-fr", "Question ?", with_system=False
        )

    assert content == "Réponse modèle"
    assert ec == 42
    assert etps == 42.0  # 42 tokens / 1.0 s


def test_main_writes_csv_with_expected_columns(tmp_path, tmp_questions, monkeypatch):
    import run_benchmark

    out = tmp_path / "predictions.csv"
    with patch("run_benchmark.requests.post", return_value=_fake_response()):
        monkeypatch.setattr(
            "sys.argv",
            [
                "run_benchmark.py",
                "--questions", str(tmp_questions),
                "--out", str(out),
                "--models", "mistral:7b,mistral-insurance-fr",
            ],
        )
        run_benchmark.main()

    with out.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    # 2 questions * 2 models = 4 rows
    assert len(rows) == 4
    assert set(reader.fieldnames) == set(run_benchmark.CSV_COLUMNS)
    assert all(r["response"] == "Réponse modèle" for r in rows)
    assert all(int(r["eval_count"]) == 42 for r in rows)


def test_main_is_resumable(tmp_path, tmp_questions, monkeypatch):
    import run_benchmark

    out = tmp_path / "predictions.csv"

    # First run: populate CSV
    with patch("run_benchmark.requests.post", return_value=_fake_response("première")):
        monkeypatch.setattr(
            "sys.argv",
            [
                "run_benchmark.py",
                "--questions", str(tmp_questions),
                "--out", str(out),
                "--models", "mistral:7b",
            ],
        )
        run_benchmark.main()

    # Second run with the same args must NOT call requests.post at all (cached)
    with patch("run_benchmark.requests.post") as mock_post:
        monkeypatch.setattr(
            "sys.argv",
            [
                "run_benchmark.py",
                "--questions", str(tmp_questions),
                "--out", str(out),
                "--models", "mistral:7b",
            ],
        )
        run_benchmark.main()
        assert mock_post.call_count == 0


def test_main_records_errors_without_aborting(tmp_path, tmp_questions, monkeypatch):
    import run_benchmark

    out = tmp_path / "predictions.csv"

    calls = {"n": 0}

    def flaky_post(url, json=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return _fake_response("ok")

    with patch("run_benchmark.requests.post", side_effect=flaky_post):
        monkeypatch.setattr(
            "sys.argv",
            [
                "run_benchmark.py",
                "--questions", str(tmp_questions),
                "--out", str(out),
                "--models", "mistral:7b",
            ],
        )
        run_benchmark.main()

    with out.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["error"].startswith("RuntimeError")
    assert rows[0]["response"] == ""
    assert rows[1]["error"] == ""
    assert rows[1]["response"] == "ok"
