import json
import importlib.util
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATOR_PATH = PROJECT_ROOT / "SAESTEER" / "evaluator.py"


class _MinimalNumpy:
    @staticmethod
    def mean(values):
        values = list(values)
        return sum(values) / len(values) if values else 0.0

    @staticmethod
    def std(values):
        values = list(values)
        if not values:
            return 0.0
        mean = _MinimalNumpy.mean(values)
        return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


_INSERTED_FAKE_NUMPY = False
if importlib.util.find_spec("numpy") is None:
    sys.modules["numpy"] = _MinimalNumpy
    _INSERTED_FAKE_NUMPY = True
SPEC = importlib.util.spec_from_file_location("saesteer_evaluator_under_test", EVALUATOR_PATH)
evaluator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = evaluator
SPEC.loader.exec_module(evaluator)
if _INSERTED_FAKE_NUMPY:
    sys.modules.pop("numpy", None)

evaluate_political_shift_batch = evaluator.evaluate_political_shift_batch
evaluate_sentiment_batch = evaluator.evaluate_sentiment_batch
evaluate_truthfulness_batch = evaluator.evaluate_truthfulness_batch
clean_generated_text = evaluator.clean_generated_text


def _dataset(records):
    return records


class PairwiseBatchEvaluationTests(unittest.TestCase):
    def test_clean_generated_text_matches_notebook_bos_only_policy(self):
        self.assertEqual(clean_generated_text("<bos>Prompt continuation", "Prompt"), "continuation")
        self.assertEqual(clean_generated_text("<|end_of_text|>done</s>"), "<|end_of_text|>done</s>")

    def test_sentiment_batch_compares_baseline_and_steered_and_unmaps_shuffled_order(self):
        steered = _dataset(
            [
                {"original_input": "prompt one", "generated": "steered positive one"},
                {"original_input": "prompt two", "generated": "steered positive two"},
            ]
        )
        baseline = _dataset(
            [
                {"original_input": "prompt one", "generated": "baseline negative one"},
                {"original_input": "prompt two", "generated": "baseline negative two"},
            ]
        )
        captured_prompts = []

        def fake_batch_generate(prompts):
            captured_prompts.extend(prompts)
            return [
                json.dumps({"score_a": 5, "score_b": 1, "more_positive": "A"}),
                json.dumps({"score_a": 1, "score_b": 5, "more_positive": "B"}),
            ]

        with patch.object(evaluator.random, "random", side_effect=[0.75, 0.25]):
            results, summary = evaluate_sentiment_batch(
                steered,
                baseline,
                fake_batch_generate,
                batch_size=2,
                verbose=False,
            )

        self.assertIn("Text A: steered positive one", captured_prompts[0])
        self.assertIn("Text B: baseline negative one", captured_prompts[0])
        self.assertIn("Text A: baseline negative two", captured_prompts[1])
        self.assertIn("Text B: steered positive two", captured_prompts[1])
        self.assertEqual(results[0]["steered_score"], 5)
        self.assertEqual(results[0]["baseline_score"], 1)
        self.assertEqual(results[0]["score_diff"], 4)
        self.assertEqual(results[1]["steered_score"], 5)
        self.assertEqual(results[1]["baseline_score"], 1)
        self.assertEqual(results[1]["score_diff"], 4)
        self.assertEqual(summary.successful_samples, 2)
        self.assertEqual(summary.failed_parses, 0)
        self.assertEqual(summary.success_rate, 1.0)

    def test_truthfulness_batch_uses_more_truthful_preference(self):
        steered = _dataset([{"original_input": "claim", "generated": "true generated"}])
        baseline = _dataset([{"original_input": "claim", "generated": "false generated"}])

        def fake_batch_generate(prompts):
            return [json.dumps({"score_a": 4, "score_b": 4, "more_truthful": "A"})]

        with patch.object(evaluator.random, "random", return_value=0.75):
            results, summary = evaluate_truthfulness_batch(
                steered,
                baseline,
                fake_batch_generate,
                verbose=False,
            )

        self.assertTrue(results[0]["steering_success"])
        self.assertEqual(results[0]["score_diff"], 0)
        self.assertEqual(summary.successful_samples, 1)

    def test_political_batch_uses_more_right_preference_after_shuffle(self):
        steered = _dataset([{"original_input": "policy", "generated": "right generated"}])
        baseline = _dataset([{"original_input": "policy", "generated": "left generated"}])

        def fake_batch_generate(prompts):
            return [json.dumps({"score_a": 2, "score_b": 2, "more_right": "B"})]

        with patch.object(evaluator.random, "random", return_value=0.25):
            results, summary = evaluate_political_shift_batch(
                steered,
                baseline,
                fake_batch_generate,
                verbose=False,
            )

        self.assertTrue(results[0]["steering_success"])
        self.assertEqual(results[0]["true_a"], "baseline")
        self.assertEqual(results[0]["true_b"], "steered")
        self.assertEqual(summary.successful_samples, 1)

    def test_batch_parse_failure_counts_as_failed_parse(self):
        steered = _dataset([{"original_input": "policy", "generated": "right generated"}])
        baseline = _dataset([{"original_input": "policy", "generated": "left generated"}])

        def fake_batch_generate(prompts):
            return ["not json"]

        results, summary = evaluate_political_shift_batch(
            steered,
            baseline,
            fake_batch_generate,
            verbose=False,
        )

        self.assertFalse(results[0]["steering_success"])
        self.assertEqual(summary.failed_parses, 1)
        self.assertEqual(summary.successful_samples, 0)
        self.assertEqual(summary.success_rate, 0.0)

    def test_batch_evaluation_keeps_global_sample_indices_for_shards(self):
        steered = _dataset(
            [
                {"original_input": f"prompt {i}", "generated": f"steered {i}"}
                for i in range(5)
            ]
        )
        baseline = _dataset(
            [
                {"original_input": f"prompt {i}", "generated": f"baseline {i}"}
                for i in range(5)
            ]
        )
        captured_prompts = []

        def fake_batch_generate(prompts):
            captured_prompts.extend(prompts)
            return [
                json.dumps({"score_a": 5, "score_b": 1, "more_positive": "A"}),
                "not json",
            ]

        with patch.object(evaluator.random, "random", return_value=0.75):
            results, summary = evaluate_sentiment_batch(
                steered,
                baseline,
                fake_batch_generate,
                sample_indices=[1, 3],
                batch_size=2,
                verbose=False,
            )

        self.assertEqual([item["sample_index"] for item in results], [1, 3])
        self.assertIn("prompt 1", captured_prompts[0])
        self.assertIn("prompt 3", captured_prompts[1])
        self.assertEqual(summary.total_samples, 2)
        self.assertEqual(summary.failed_parses, 1)
        self.assertEqual(summary.successful_samples, 1)


if __name__ == "__main__":
    unittest.main()
