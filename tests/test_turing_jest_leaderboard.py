import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.run_turing_jest_leaderboard import TASKS, run_provider


class LeaderboardRunnerTests(unittest.TestCase):
    def setUp(self):
        self.cards = [{"item": "1017", "prompts": {task: task for task in TASKS}}]

    def test_token_limit_retries_raise_cap_and_keep_one_scored_answer(self):
        def request(provider, model, credential, prompt, task, cap):
            if task == "detection" and cap == 256:
                return {"status": "invalid_answer", "model": model, "finish_reason": "MAX_TOKENS"}
            return {"status": "scored", "model": model, "answer": "3" if task == "appreciation" else "yes"}

        with TemporaryDirectory() as tmp, patch("scripts.run_turing_jest_leaderboard.request_answer", request), \
                patch("scripts.run_turing_jest_leaderboard.time.sleep"):
            directory = Path(tmp)
            self.assertTrue(run_provider("gemini", self.cards, "unused", directory, retries=2, workers=1))
            rows = [json.loads(line) for line in (directory / "gemini.jsonl").read_text().splitlines()]
            detection = [row for row in rows if row["task"] == "detection"]
            self.assertEqual([row["output_token_cap"] for row in detection], [256, 2048])
            self.assertEqual([row["status"] for row in detection], ["invalid_answer", "scored"])

    def test_persistent_invalid_answer_fails_smoke_and_resumes_as_full_abstention(self):
        def request(provider, model, credential, prompt, task, cap):
            if task == "appreciation":
                return {"status": "invalid_answer", "model": model, "finish_reason": "STOP"}
            return {"status": "scored", "model": model, "answer": "yes"}

        with TemporaryDirectory() as tmp, patch("scripts.run_turing_jest_leaderboard.request_answer", request), \
                patch("scripts.run_turing_jest_leaderboard.time.sleep"):
            directory = Path(tmp)
            self.assertFalse(run_provider("gemini", self.cards, "unused", directory, retries=2, workers=1))
            self.assertTrue(run_provider("gemini", self.cards, "unused", directory, retries=2, workers=1,
                                         allow_abstentions=True))
            rows = [json.loads(line) for line in (directory / "gemini.jsonl").read_text().splitlines()]
            self.assertEqual(sum(row["status"] == "abstained" for row in rows), 1)
            self.assertEqual(sum(row["status"] == "scored" for row in rows), 2)
            self.assertEqual(sum(row["status"] == "invalid_answer" for row in rows), 3)
