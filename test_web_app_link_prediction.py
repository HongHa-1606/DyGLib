import json
import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import demo_link_prediction_wiki_talk as demo
import web_app_link_prediction as web


class TemporalLinkPredictionTests(unittest.TestCase):
    def test_infers_raw_unix_to_model_time_transform(self):
        raw_times = np.asarray([100.0, 120.0, 140.0])
        model_times = np.asarray([0.0, 2e-8, 4e-8])

        origin, scale = web.infer_time_transform(raw_times, model_times)

        self.assertAlmostEqual(origin, 100.0)
        self.assertAlmostEqual(scale, 1_000_000_000.0)
        with self.assertRaises(ValueError):
            web.infer_time_transform(raw_times, model_times[::-1])

    def test_history_contains_only_interactions_strictly_before_query_time(self):
        events = np.asarray(
            [[1, 2, 0.0], [1, 3, 5.0], [2, 4, 6.0]],
            dtype=np.float64,
        )
        predictor = web.HistoryPredictor(events, num_nodes=4)

        mask = predictor.history_mask(5.0)

        self.assertEqual(mask.tolist(), [True, False, False])
        self.assertEqual(predictor.active_node_ids(5.0), {1, 2})
        self.assertEqual(predictor.seen_destinations(1, 5.0), {2})

    def test_dynamic_directed_degrees_count_unique_edges_before_time(self):
        events = np.asarray(
            [
                [1, 2, 0.0],
                [1, 2, 1.0],
                [2, 1, 2.0],
                [1, 3, 3.0],
                [3, 1, 4.0],
            ],
            dtype=np.float64,
        )
        predictor = web.HistoryPredictor(events, num_nodes=3)

        out_counts, in_counts = predictor.node_stats_before(4.0)

        self.assertEqual((out_counts[1], in_counts[1]), (2, 1))
        self.assertEqual((out_counts[2], in_counts[2]), (1, 1))
        self.assertEqual((out_counts[3], in_counts[3]), (0, 1))

    def test_model_loader_loads_checkpoint_once(self):
        state = SimpleNamespace(
            paths=Path("."),
            model_context=None,
            model_load_attempted=False,
            model_load_error=None,
            engine_detail="Loading",
        )
        context = {"batch_size": 8, "checkpoint": "checkpoint.pth"}
        with patch.object(
            web, "try_build_dyglib_engine", return_value=(context, None)
        ) as loader:
            with web.model_lock:
                web._load_model_locked(state)
            with web.model_lock:
                web._load_model_locked(state)

        self.assertIs(state.model_context, context)
        self.assertEqual(context["batch_size"], 1024)
        self.assertEqual(state.engine_detail, "Đã nạp checkpoint DyGFormer: checkpoint.pth.")
        loader.assert_called_once_with(state.paths)

    def test_model_status_starts_preload_and_reports_loading(self):
        state = SimpleNamespace(
            model_context=None,
            model_load_started=False,
            model_load_attempted=False,
            model_load_error=None,
            engine_detail="Loading",
        )
        with patch.object(web, "get_web_state", return_value=state), patch.object(
            web, "start_model_preload"
        ) as start_preload:
            response = web.app.test_client().get("/model-status")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "loading")
        start_preload.assert_called_once_with()

    def test_candidate_limit_accepts_all_and_rejects_invalid_values(self):
        self.assertIsNone(web.resolve_candidate_limit("all"))
        self.assertEqual(web.resolve_candidate_limit("25"), 25)
        with self.assertRaises(ValueError):
            web.resolve_candidate_limit("not-a-number")

    def test_pair_prediction_scores_only_the_requested_destination(self):
        events = np.asarray([[1, 2, 0.0], [1, 3, 5.0]], dtype=np.float64)
        predictor = web.HistoryPredictor(events, num_nodes=4)
        nodes = [
            {"id": node_id, "name": name, "out": 0, "in": 0, "total": 0}
            for node_id, name in ((1, "Alice"), (2, "Bob"), (3, "Carol"), (4, "Dana"))
        ]
        paths = demo.DemoPaths(
            artifacts_dir=Path("."),
            saved_models_dir=Path("."),
            config_path=Path("config.json"),
            node2id_path=Path("node2id.json"),
            id2node_path=Path("id2node.json"),
        )
        state = web.WebState(
            paths=paths,
            config={},
            node2id={"Alice": 1, "Bob": 2, "Carol": 3, "Dana": 4},
            id2node={1: "Alice", 2: "Bob", 3: "Carol", 4: "Dana"},
            events=events,
            predictor=predictor,
            original_nodes=nodes,
            original_csv_path=Path("edges.csv"),
            raw_time_min=100.0,
            raw_time_max=200.0,
            time_origin=100.0,
            time_scale=10.0,
            forecast_min_unix=110.0,
            validation_cutoff_model=1.0,
            test_cutoff_model=8.0,
            test_start_unix=180.0,
            engine_name="dyglib",
            engine_detail="Test model",
        )
        observed_calls = []

        def fake_score_candidates(_state, src, candidates, query_time):
            observed_calls.append((src, candidates, query_time))
            return np.asarray([0.75]), "Test DyGFormer"

        with patch.object(web, "get_web_state", return_value=state), patch.object(
            web, "score_candidates", side_effect=fake_score_candidates
        ):
            response = web.app.test_client().get(
                "/", query_string={"src": "1", "dst": "4", "time": "160"}
            )

        self.assertEqual(response.status_code, 200)
        body = response.get_data(as_text=True)
        scores_match = re.search(r"const SCORES = (.*?);", body, re.S)
        nodes_match = re.search(r"const NODES = (.*?);", body, re.S)
        self.assertIsNotNone(scores_match)
        self.assertIsNotNone(nodes_match)
        self.assertEqual(json.loads(scores_match.group(1)), {"4": 0.75})
        self.assertEqual([node["id"] for node in json.loads(nodes_match.group(1))], [4])
        self.assertIn("<th>Điểm liên kết</th>", body)
        self.assertEqual(observed_calls, [(1, [4], 6.0)])

    def test_prediction_before_validation_is_rejected(self):
        events = np.asarray([[1, 2, 0.0]], dtype=np.float64)
        predictor = web.HistoryPredictor(events, num_nodes=2)
        paths = demo.DemoPaths(
            artifacts_dir=Path("."),
            saved_models_dir=Path("."),
            config_path=Path("config.json"),
            node2id_path=Path("node2id.json"),
            id2node_path=Path("id2node.json"),
        )
        state = web.WebState(
            paths=paths,
            config={},
            node2id={"Alice": 1, "Bob": 2},
            id2node={1: "Alice", 2: "Bob"},
            events=events,
            predictor=predictor,
            original_nodes=[
                {"id": 1, "name": "Alice"},
                {"id": 2, "name": "Bob"},
            ],
            original_csv_path=Path("edges.csv"),
            raw_time_min=100.0,
            raw_time_max=200.0,
            time_origin=100.0,
            time_scale=10.0,
            forecast_min_unix=110.0,
            validation_cutoff_model=1.0,
            test_cutoff_model=8.0,
            test_start_unix=180.0,
            engine_name="dyglib",
            engine_detail="Test model",
        )
        with patch.object(web, "get_web_state", return_value=state):
            response = web.app.test_client().get(
                "/", query_string={"src": "1", "dst": "2", "time": "105"}
            )

        self.assertEqual(response.status_code, 400)
        self.assertNotIn(b'class="kpi"', response.data)

    def test_ranking_scores_filtered_candidates_within_the_limit(self):
        events = np.asarray([[1, 2, 0.0], [3, 1, 5.0]], dtype=np.float64)
        predictor = web.HistoryPredictor(events, num_nodes=4)
        paths = demo.DemoPaths(
            artifacts_dir=Path("."),
            saved_models_dir=Path("."),
            config_path=Path("config.json"),
            node2id_path=Path("node2id.json"),
            id2node_path=Path("id2node.json"),
        )
        state = web.WebState(
            paths=paths,
            config={},
            node2id={"Alice": 1, "Bob": 2, "Carol": 3, "Dana": 4},
            id2node={1: "Alice", 2: "Bob", 3: "Carol", 4: "Dana"},
            events=events,
            predictor=predictor,
            original_nodes=[
                {"id": 1, "name": "Alice"},
                {"id": 2, "name": "Bob"},
                {"id": 3, "name": "Carol"},
                {"id": 4, "name": "Dana"},
            ],
            original_csv_path=Path("edges.csv"),
            raw_time_min=100.0,
            raw_time_max=200.0,
            time_origin=100.0,
            time_scale=10.0,
            forecast_min_unix=110.0,
            validation_cutoff_model=1.0,
            test_cutoff_model=8.0,
            test_start_unix=180.0,
            engine_name="dyglib",
            engine_detail="Test model",
        )
        observed_calls = []

        def fake_score_candidates(_state, src, candidates, query_time):
            observed_calls.append((src, candidates, query_time))
            if len(candidates) == 1:
                return np.asarray([0.9]), "Test DyGFormer"
            return np.asarray([0.2, 0.9, 0.7]), "Test DyGFormer"

        with patch.object(web, "get_web_state", return_value=state), patch.object(
            web, "score_candidates", side_effect=fake_score_candidates
        ):
            client = web.app.test_client()
            response = client.get(
                "/",
                query_string={
                    "src": "1",
                    "mode": "rank",
                    "candidate_pool": "all",
                    "exclude_seen_dst": "0",
                    "limit": "1",
                    "node_search": "Bob",
                    "node_min_total": "1",
                },
            )
            initial_response = client.get("/")
            ranked_response = client.get(
                "/",
                query_string={
                    "src": "1",
                    "mode": "rank",
                    "candidate_pool": "all",
                    "exclude_seen_dst": "0",
                    "limit": "all",
                    "min_prob": "0.6",
                    "sort_by": "score_desc",
                },
            )
            filtered_response = client.get(
                "/",
                query_string={
                    "candidate_pool": "all",
                    "node_min_out": "1",
                    "node_min_in": "0",
                    "sort_by": "name_asc",
                    "limit": "1",
                    "time": "160",
                },
            )
            empty_response = client.get(
                "/",
                query_string={
                    "src": "1",
                    "candidate_pool": "all",
                    "node_search": "no matching node",
                    "limit": "all",
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.get_data(as_text=True)
        self.assertIn("<th>Điểm liên kết</th>", body)
        self.assertEqual(
            re.findall(r"<th>(.*?)</th>", body),
            ["ID", "Tên", "Out trước t", "In trước t", "Tổng trước t", "Điểm liên kết", "Chọn"],
        )
        self.assertNotIn("GRAPH_DATA", body)
        self.assertNotIn("predictionGraph", body)
        self.assertIn(">Chọn</button>", body)
        self.assertIn('id="timeSlider"', body)
        self.assertIn('id="nodeSearch"', body)
        self.assertIn('name="node_min_out"', body)
        self.assertIn('name="node_min_in"', body)
        self.assertIn('name="sort_by"', body)
        self.assertIn('name="limit"', body)
        self.assertIn("query.set('src', String(nodeId))", body)
        self.assertNotIn("Quy trình dự đoán", body)
        scores_match = re.search(r"const SCORES = (.*?);", body, re.S)
        nodes_match = re.search(r"const NODES = (.*?);", body, re.S)
        self.assertIsNotNone(scores_match)
        self.assertIsNotNone(nodes_match)
        self.assertEqual(json.loads(scores_match.group(1)), {"2": 0.9})
        self.assertEqual(
            [node["id"] for node in json.loads(nodes_match.group(1))], [2]
        )
        self.assertEqual(initial_response.status_code, 200)
        initial_body = initial_response.get_data(as_text=True)
        self.assertIn("<th>Điểm liên kết</th>", initial_body)
        self.assertIn(">Chọn</button>", initial_body)
        self.assertEqual(ranked_response.status_code, 200)
        ranked_body = ranked_response.get_data(as_text=True)
        ranked_scores = re.search(r"const SCORES = (.*?);", ranked_body, re.S)
        ranked_nodes = re.search(r"const NODES = (.*?);", ranked_body, re.S)
        self.assertEqual(
            json.loads(ranked_scores.group(1)),
            {"2": 0.2, "3": 0.9, "4": 0.7},
        )
        self.assertEqual(
            [node["id"] for node in json.loads(ranked_nodes.group(1))],
            [3, 4],
        )
        self.assertEqual(filtered_response.status_code, 200)
        filtered_nodes = re.search(
            r"const NODES = (.*?);",
            filtered_response.get_data(as_text=True),
            re.S,
        )
        filtered_data = json.loads(filtered_nodes.group(1))
        self.assertEqual([node["id"] for node in filtered_data], [1])
        self.assertEqual(filtered_data[0]["out"], 1)
        self.assertEqual(filtered_data[0]["in"], 1)
        self.assertEqual(filtered_data[0]["total"], 2)
        self.assertEqual(empty_response.status_code, 200)
        empty_body = empty_response.get_data(as_text=True)
        empty_nodes = re.search(r"const NODES = (.*?);", empty_body, re.S)
        self.assertEqual(json.loads(empty_nodes.group(1)), [])
        self.assertIn("Không có node nào phù hợp", empty_body)
        self.assertEqual(
            observed_calls,
            [(1, [2], 10.1), (1, [2, 3, 4], 10.1)],
        )


if __name__ == "__main__":
    unittest.main()
