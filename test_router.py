import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from router import REVIEW, benchmark, decide, fit, load_data, measure, run, select_threshold


class SelectivePolicyTests(unittest.TestCase):
    def test_decision_boundary(self):
        self.assertEqual(decide("billing", 0.5, 0.5), "billing")
        self.assertEqual(decide("billing", 0.49, 0.5), REVIEW)

    def test_threshold_avoids_expensive_out_of_scope_route(self):
        rows = [("billing", "invoice"), (REVIEW, "unknown")]
        scores = [("billing", 0.9), ("billing", 0.4)]
        threshold = select_threshold(rows, scores)
        self.assertEqual(measure(rows, scores, threshold)["total_cost"], 1)
        self.assertEqual(measure(rows, scores, 0.0)["total_cost"], 4)

    def test_empty_automatic_queue_has_no_accuracy(self):
        info = measure([("billing", "invoice")], [("billing", 0.3)], 0.7)
        self.assertIsNone(info["accuracy_if_routed"])
        self.assertEqual(info["coverage"], 0)

    def test_train_data_has_four_queue_labels_and_no_review_label(self):
        rows = load_data()["train"]
        self.assertEqual({y for y, _ in rows}, {"billing", "access", "export", "integration"})
        with self.assertRaises(ValueError):
            fit(rows + [(REVIEW, "unsupported")])

    def test_duplicate_normalized_text_is_rejected_across_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            (home / "tickets.txt").write_text(
                "train|billing|My invoice\ntest|billing|MY   INVOICE\n", encoding="utf-8"
            )
            with patch("router.HERE", home), self.assertRaisesRegex(ValueError, "Duplicate"):
                load_data()

    def test_end_to_end_metrics_and_decision_accounting(self):
        splits, model, threshold = run()
        results = benchmark(splits, model, threshold)["test"]
        self.assertEqual(results["always_route"]["coverage"], 1.0)
        self.assertEqual(results["always_review"]["coverage"], 0.0)
        p = results["selective"]
        self.assertEqual(p["routed"] + p["reviewed"], len(splits["test"]))
        self.assertEqual(p["total_cost"], p["reviewed"] + 4 * p["misrouted"])


if __name__ == "__main__":
    unittest.main()
