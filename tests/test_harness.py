import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from humanbench import full, report
from humanbench.runner import evaluate_case

ROOT = Path(__file__).resolve().parents[1]


class HarnessTests(unittest.TestCase):
    def setUp(self):
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.path = Path(storage.name)

    def test_changed_protocol_makes_no_calls_or_writes(self):
        manifest = self.path / "full-protocol.json"
        old = json.dumps({**full.protocol(), "output_token_cap": 512})
        manifest.write_text(old)
        with patch.object(full, "pinned_rows") as fetch:
            self.assertEqual(full.main(self.path), 1)
        fetch.assert_not_called()
        self.assertEqual(manifest.read_text(), old)
        self.assertEqual(list(self.path.iterdir()), [manifest])

    def test_legacy_protocol_accepted(self):
        self.assertTrue(full.validate_protocol(ROOT / "results/full-protocol.json"))

    def test_second_process_cannot_lock_directory(self):
        with full.run_lock(self.path):
            result = subprocess.run([sys.executable, "-m", "humanbench", "full",
                                     "--results", str(self.path)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Another process is writing", result.stderr)
        self.assertFalse(list(self.path.iterdir()))

    def test_provider_errors_preserve_completed_rows_and_resume(self):
        items = [({"Exp Code": str(i)}, []) for i in range(12)]
        path = self.path / "results.jsonl"
        attempted = []

        def evaluate(_model, _key, row, _human, _provider):
            item = row["Exp Code"]
            attempted.append(item)
            state = "response_format_error" if item == "5" and attempted.count(item) == 1 else "scored"
            return {"item_id": item, "status": state, "model": _model}

        with patch.object(full, "evaluate", side_effect=evaluate):
            self.assertEqual(full.run_provider("openai", items, "mock", path), 1)
            first = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(sum(r["status"] == "scored" for r in first), 11)
            self.assertEqual(full.run_provider("openai", items, "mock", path), 0)
        self.assertEqual(attempted[12:], ["5"])

    def test_resume_retries_wrong_model_record_and_preserves_history(self):
        expected = full.STUDY_MODELS["openai"]
        items = [({"Exp Code": str(i)}, []) for i in range(2)]
        path = self.path / "results.jsonl"
        wrong = {"item_id": "0", "status": "scored", "model": "unexpected-model"}
        valid = {"item_id": "1", "status": "invalid_answer", "model": expected}
        path.write_text("".join(json.dumps(r) + "\n" for r in (wrong, valid)))
        corrected = {**wrong, "model": expected}
        with patch.object(full, "evaluate", return_value=corrected) as evaluate:
            self.assertEqual(full.run_provider("openai", items, "mock", path), 0)
        evaluate.assert_called_once_with(expected, "mock", *items[0], "openai")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(rows[:2], [wrong, valid])
        self.assertEqual(rows[2]["model"], expected)

    def test_new_wrong_model_responses_stop_scheduling_and_stay_unresolved(self):
        items = [({"Exp Code": str(i)}, []) for i in range(12)]
        path = self.path / "results.jsonl"

        def evaluate(_model, _key, row, _human, _provider):
            return {"item_id": row["Exp Code"], "status": "scored",
                    "model": "unexpected-model", "answer": "yes", "correct": True}

        with patch.object(full, "evaluate", side_effect=evaluate) as calls:
            self.assertEqual(full.run_provider("openai", items, "mock", path), len(items))
        self.assertEqual(calls.call_count, full.WORKERS)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(rows), full.WORKERS)
        for row in rows:
            self.assertEqual(row["status"], "model_mismatch")
            self.assertEqual(row["attempt_status"], "scored")
            self.assertEqual(row["model"], "unexpected-model")
            self.assertEqual(row["answer"], "yes")

    def test_rolling_pool_persists_and_refills_before_slow_call_finishes(self):
        items = [({"Exp Code": str(i)}, []) for i in range(14)]
        path = self.path / "results.jsonl"
        release = threading.Event()
        advanced = threading.Event()
        active = peak = 0
        guard = threading.Lock()

        def evaluate(_model, _key, row, _human, _provider):
            nonlocal active, peak
            item = row["Exp Code"]
            with guard:
                active += 1
                peak = max(peak, active)
            if item == "0":
                release.wait(5)
            if item == "12":
                advanced.set()
            with guard:
                active -= 1
            return {"item_id": item, "status": "scored", "model": _model}

        with patch.object(full, "evaluate", side_effect=evaluate):
            worker = threading.Thread(target=full.run_provider,
                                      args=("openai", items, "mock", path))
            worker.start()
            try:
                self.assertTrue(advanced.wait(3))
                self.assertTrue(path.stat().st_size)
                self.assertLessEqual(peak, 6)
            finally:
                release.set()
                worker.join(5)
        self.assertEqual(len(path.read_text().splitlines()), 14)

    def test_quota_stops_one_provider_and_full_exits_nonzero(self):
        rows = [{"Exp Code": str(i), "Sentence": str(i), "Answer": "q"} for i in range(400)]
        trials = [{"StimType": "joke", "Sentence": str(i % 400),
                   "ComprehensionQuestion": "q", "Match": "1"} for i in range(9480)]
        def evaluate(_model, _key, row, _human, provider):
            if provider == "gemini":
                return {"item_id": row["Exp Code"], "status": "http_error", "quota_exhausted": True}
            return {"item_id": row["Exp Code"], "status": "scored", "model": _model}

        with (patch.object(full, "pinned_rows", side_effect=[rows, trials]),
              patch.object(full, "load_credentials", return_value={k: "mock" for k, _ in full.MODELS.values()}),
              patch.object(full, "evaluate", side_effect=evaluate),
              patch.object(full.os, "fsync")):
            self.assertEqual(full.main(self.path), 1)
        for provider, model in full.STUDY_MODELS.items():
            count = len((self.path / (model + ".jsonl")).read_text().splitlines())
            self.assertEqual(count, 6 if provider == "gemini" else 400)

    def test_response_classification_and_quota(self):
        cases = [
            (b"not-json", "response_format_error", None),
            (b'{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}',
             "invalid_answer", "incomplete_response"),
            (b'{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"maybe"}]}]}',
             "invalid_answer", "unexpected_format"),
        ]
        for payload, status, reason in cases:
            with self.subTest(status=status, reason=reason):
                with patch("humanbench.runner.urlopen", return_value=io.BytesIO(payload)):
                    result = evaluate_case("openai", "mock", "key", "prompt", {"gold": "yes"})
                self.assertEqual((result["status"], result.get("reason")), (status, reason))
        error = HTTPError("https://example.test", 429, "quota", {},
                          io.BytesIO(b'{"error":{"code":"insufficient_quota"}}'))
        with patch("humanbench.runner.urlopen", side_effect=error):
            self.assertTrue(evaluate_case("openai", "mock", "key", "prompt", {})["quota_exhausted"])

    def test_truncated_http_bodies_preserve_retryable_error_status(self):
        class TruncatedBody(io.BytesIO):
            def read(self, *args):
                raise IncompleteRead(b"partial")

        error = HTTPError("https://example.test", 429, "quota", {}, TruncatedBody())
        with patch("humanbench.runner.urlopen", side_effect=error):
            result = evaluate_case("openai", "mock", "key", "prompt", {})
        self.assertEqual(result["status"], "http_error")
        self.assertEqual(result["http_status"], 429)
        self.assertFalse(result["quota_exhausted"])

        with patch("humanbench.runner.urlopen", return_value=TruncatedBody()):
            result = evaluate_case("openai", "mock", "key", "prompt", {})
        self.assertEqual(result["status"], "connection_error")

    def test_report_rejects_unrelated_protocol_before_writing(self):
        source = self.path / "source"
        source.mkdir()
        output = self.path / "output"
        manifest = source / "full-protocol.json"
        manifest.write_text(json.dumps(full.protocol()))
        self.assertTrue(full.validate_protocol(manifest))
        manifest.write_text(json.dumps({**full.protocol(), "effort": "unrelated",
                                        "output_token_cap": 8192, "models": {}}))
        for model in report.MODELS:
            filename = model + ".jsonl"
            (source / filename).write_bytes((ROOT / "results" / filename).read_bytes())
        with self.assertRaisesRegex(ValueError, "effort, models, output_token_cap"):
            report.build_report(source, output)
        self.assertFalse(output.exists())

    def test_failed_or_malformed_provider_responses_stay_retryable(self):
        cases = [
            ("openai", {"status": "failed", "error": {"code": "server_error"}}),
            ("openai", {"status": "in_progress"}),
            ("openai", {"status": "completed", "model": "gpt-6.2-astra"}),
            ("openai", {"status": "completed", "output": {}}),
            ("gemini", {}),
            ("gemini", {"candidates": [{"finishReason": "OTHER"}]}),
            ("gemini", {"candidates": [{"content": {"parts": [{"text": "yes"}]}}]}),
        ]
        for provider, payload in cases:
            with self.subTest(provider=provider, payload=payload):
                body = io.BytesIO(json.dumps(payload).encode())
                with patch("humanbench.runner.urlopen", return_value=body):
                    result = evaluate_case(provider, "mock", "key", "prompt", {"gold": "yes"})
                self.assertEqual(result["status"], "response_format_error")
                self.assertNotIn(result["status"], full.TERMINAL)

    def test_gemini_explicit_block_and_completed_answer_still_classify(self):
        cases = [
            ({"promptFeedback": {"blockReason": "SAFETY"}}, "invalid_answer"),
            ({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "yes"}]}}]},
             "scored"),
        ]
        for payload, status in cases:
            with self.subTest(status=status):
                body = io.BytesIO(json.dumps({**payload, "modelVersion": "gemini-4-carbon"}).encode())
                with patch("humanbench.runner.urlopen", return_value=body):
                    result = evaluate_case("gemini", "gemini-4-carbon", "key", "prompt", {"gold": "yes"})
                self.assertEqual(result["status"], status)

    def test_report_rejects_model_manifest_copied_under_another_name(self):
        source = self.path / "source"
        source.mkdir()
        output = self.path / "output"
        for name in ["full-protocol.json", *(model + ".jsonl" for model in report.MODELS)]:
            (source / name).write_bytes((ROOT / "results" / name).read_bytes())
        wrong_model = (source / "claude-fable-5-2.jsonl").read_bytes()
        (source / "gpt-6.2-astra.jsonl").write_bytes(wrong_model)
        with self.assertRaisesRegex(ValueError, "gpt-6.2-astra, item .* recorded model 'claude-fable-5-2'"):
            report.build_report(source, output)
        self.assertFalse(output.exists())

    def test_classification_metrics_and_frozen_release(self):
        rows = [
            {"gold": "yes", "answer": "yes", "status": "scored", "human_trials": 2, "human_correct": 1},
            {"gold": "yes", "status": "invalid_answer", "human_trials": 6, "human_correct": 5},
            {"gold": "no", "answer": "yes", "status": "scored", "human_trials": 2, "human_correct": 1},
        ]
        self.assertEqual(report.classification_metrics(rows), {"precision": 50, "recall": 25, "f1": 100 / 3})
        self.assertEqual(report.classification_metrics(rows, human=True),
                         {"precision": 600 / 7, "recall": 75, "f1": 80})
        self.assertEqual(report.classification_metrics(rows[1:2]),
                         {"precision": None, "recall": 0, "f1": 0})
        self.assertEqual(report.main(ROOT / "results", self.path), 0)
        with (self.path / "scores.csv").open() as stream:
            scores = list(csv.DictReader(stream))
        self.assertEqual(len(scores), 16)
        self.assertEqual({r["model"] for r in scores}, {"People", *report.MODELS.values()})
        overall = {r["model"]: round(float(r["f1"]), 2) for r in scores if r["condition"] == "all"}
        self.assertEqual(overall, {"People": 89.77, "GPT-6.2 Astra": 91.99,
                                   "Claude Fable 5.2": 88.11, "Gemini 4 Carbon": 80.92})
        page = (self.path / "index.html").read_text()
        for phrase in ("400 unique yes/no items", "1,200 model-item evaluations",
                       "9,480 responses from 158 participants", "All three models missed 8 of 160",
                       "All three models missed 6 of 160", "All three models missed 5 of 80",
                       "People correct: <strong>18/21", "All three models got it right"):
            self.assertIn(phrase, page)
        self.assertNotIn("<details>", page)

    def test_bad_last_manifest_preserves_output_even_with_optimization(self):
        source = self.path / "source"
        source.mkdir()
        output = self.path / "output"
        output.mkdir()
        (output / "index.html").write_text("previous release")
        for file in (ROOT / "results").glob("*"):
            if file.is_file():
                (source / file.name).write_bytes(file.read_bytes())
        bad = source / "gemini-4-carbon.jsonl"
        rows = bad.read_text().splitlines()
        last = json.loads(rows[-1])
        rows[-1] = json.dumps({**last, "status": "connection_error"})
        bad.write_text("\n".join(rows) + "\n")
        for flags in ([], ["-O"]):
            result = subprocess.run([sys.executable, *flags, "-m", "humanbench", "report",
                                     "--results", str(source), "--output", str(output)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn(f"gemini-4-carbon, item {last['item_id']}: unresolved result", result.stderr)
            self.assertEqual({p.name: p.read_text() for p in output.iterdir()},
                             {"index.html": "previous release"})
