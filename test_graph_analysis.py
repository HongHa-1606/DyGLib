import csv
import tempfile
import unittest
from pathlib import Path

import networkx as nx

from compute_graph_metrics import metrics_csv_is_current
from web_graph_analysis import compute_directed_clustering, compute_global


class DirectedGraphMetricTests(unittest.TestCase):
    def test_clustering_uses_directed_triangle_structure(self):
        graph = nx.DiGraph([("a", "b"), ("b", "c"), ("c", "a")])

        coefficients = compute_directed_clustering(graph)
        global_metrics, _ = compute_global(
            graph,
            {("a", "b"): 1, ("b", "c"): 1, ("c", "a"): 1},
            coefficients,
        )

        self.assertAlmostEqual(coefficients["a"], 0.5)
        self.assertAlmostEqual(coefficients["b"], 0.5)
        self.assertAlmostEqual(coefficients["c"], 0.5)
        self.assertAlmostEqual(global_metrics["avg_directed_clustering"], 0.5)
        self.assertAlmostEqual(nx.clustering(graph.to_undirected())["a"], 1.0)

    def test_metrics_cache_requires_directed_clustering_columns(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            metrics_path = Path(temporary_directory) / "metrics.csv"
            with metrics_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=["global_source_sha256", "directed_clustering"],
                )
                writer.writeheader()
                writer.writerow({"global_source_sha256": "source-hash"})

            self.assertFalse(metrics_csv_is_current(metrics_path, "source-hash"))

            with metrics_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=[
                        "global_source_sha256",
                        "directed_clustering",
                        "global_avg_directed_clustering",
                    ],
                )
                writer.writeheader()
                writer.writerow({"global_source_sha256": "source-hash"})

            self.assertTrue(metrics_csv_is_current(metrics_path, "source-hash"))


if __name__ == "__main__":
    unittest.main()
