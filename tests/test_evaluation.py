import unittest
from math import log2
from unittest.mock import patch

import pandas as pd

from src.evaluation import evaluate_search


class EvaluationTests(unittest.TestCase):
    def evaluate(self, size=100, seed=7):
        queries = pd.DataFrame({"_id": ["q1", "q2", "unjudged"], "text": ["one", "two", "skip"]})
        qrels = pd.DataFrame({
            "query-id": ["q1", "q1", "q2"],
            "corpus-id": ["a", "b", "c"],
            "score": [1, 1, 1],
        })
        seen = []

        def search(query):
            seen.append(query)
            return [("x", 2), ("a", 1)] if query == "one" else []

        with patch("src.evaluation.pd.read_parquet", return_value=queries), patch(
            "src.evaluation.load_qrels", return_value=qrels
        ):
            report = evaluate_search(size, seed, search_fn=search, progress=None)
        return report, seen

    def test_metrics_and_empty_results(self):
        report, seen = self.evaluate()
        self.assertEqual(set(seen), {"one", "two"})
        self.assertEqual(report["num_queries"], 2)
        self.assertAlmostEqual(report["MAP"], 0.125)
        self.assertAlmostEqual(report["MRR"], 0.25)
        self.assertAlmostEqual(report["nDCG@10"], (1 / log2(3)) / (1 + 1 / log2(3)) / 2)

    def test_reproducible_subset(self):
        first, seen = self.evaluate(size=1)
        second, again = self.evaluate(size=1)
        self.assertEqual(first, second)
        self.assertEqual(seen, again)
        self.assertEqual(len(seen), 1)

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            evaluate_search(0)


if __name__ == "__main__":
    unittest.main()
