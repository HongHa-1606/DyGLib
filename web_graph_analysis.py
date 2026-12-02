#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dashboard đồ thị động; metrics được nạp từ CSV đã tính trước.

Chạy chung tại một địa chỉ:
    python run_all_webapps.py
    Trang này: http://127.0.0.1:5000/graph/

Tính metrics một lần bằng:
    python compute_graph_metrics.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import networkx as nx
import pandas as pd
from flask import Flask, jsonify, render_template, render_template_string, request

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_EDGES_CSV = BASE_DIR / "edges_filtered.csv"
DEFAULT_METRICS_CSV = BASE_DIR / "graph_analysis_metrics.csv"

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False

STATE: Dict[str, Any] | None = None
STATE_KEY: Tuple[str, str, int, int, int, int] | None = None


def _safe_float(x: Any) -> float | None:
    try:
        if x is None:
            return None
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except Exception:
        return None


def _parse_timestamp_ms(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None

    try:
        numeric = float(text)
        if not math.isfinite(numeric):
            return None
        return int(numeric if abs(numeric) >= 100_000_000_000 else numeric * 1000)
    except ValueError:
        pass

    import datetime as dt

    try:
        parsed = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return int(parsed.timestamp() * 1000)
    except ValueError:
        return None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_edges(csv_path: Path) -> Tuple[List[Tuple[str, str, str, str]], List[str], Dict[Tuple[str, str], int]]:
    edges: List[Tuple[str, str, str, str]] = []
    nodes_set = set()
    pair_w: Dict[Tuple[str, str], int] = defaultdict(int)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = str(row.get("u", row.get("\ufeffu", "")) or "").strip()
            v = str(row.get("v", "") or "").strip()
            t = str(row.get("t", "") or "").strip()
            revid = str(row.get("revid", "") or "").strip()
            if not u or not v:
                continue
            edges.append((u, v, t, revid))
            nodes_set.add(u)
            nodes_set.add(v)
            pair_w[(u, v)] += 1
    nodes = sorted(nodes_set)
    return edges, nodes, dict(pair_w)


def build_graphs(edges: List[Tuple[str, str, str, str]], pair_w: Dict[Tuple[str, str], int]):
    G = nx.DiGraph()
    # add nodes from edges
    for u, v, _, _ in edges:
        if not G.has_node(u):
            G.add_node(u)
        if not G.has_node(v):
            G.add_node(v)
    for (u, v), w in pair_w.items():
        G.add_edge(u, v, weight=int(w))
    return G


def compute_directed_clustering(G: nx.DiGraph) -> Dict[str, float]:
    return nx.clustering(G, weight=None)


def compute_global(
    G: nx.DiGraph,
    pair_w: Dict[Tuple[str, str], int],
    directed_clustering: Dict[str, float] | None = None,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    n = G.number_of_nodes()
    m_dir = G.number_of_edges()
    total_interactions = sum(pair_w.values())
    if directed_clustering is None:
        directed_clustering = compute_directed_clustering(G)

    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())

    density_dir = float(nx.density(G)) if n > 1 else 0.0

    # degree stats
    def stats(vals):
        if not vals:
            return {"min": 0, "max": 0, "mean": 0.0}
        arr = np.array(vals, dtype=float)
        return {"min": float(arr.min()), "max": float(arr.max()), "mean": float(arr.mean())}

    global_info = {
        "num_nodes": n,
        "num_directed_edges": m_dir,
        "total_interactions": int(total_interactions),
        "is_directed": True,
        "is_multigraph_collapsed": True,
        "density_directed": density_dir,
        "avg_directed_clustering": (
            float(np.mean(list(directed_clustering.values())))
            if directed_clustering
            else 0.0
        ),
        "avg_in_degree": float(np.mean(list(in_deg.values()))) if in_deg else 0.0,
        "avg_out_degree": float(np.mean(list(out_deg.values()))) if out_deg else 0.0,
        "max_in_degree": int(max(in_deg.values())) if in_deg else 0,
        "max_out_degree": int(max(out_deg.values())) if out_deg else 0,
        "in_degree_stats": stats(list(in_deg.values())),
        "out_degree_stats": stats(list(out_deg.values())),
    }
    node_community: Dict[str, int] = {}
    return global_info, node_community
def compute_centralities(
    G: nx.DiGraph,
    directed_clustering: Dict[str, float] | None = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    notes: Dict[str, str] = {}
    nodes = list(G.nodes())
    approximate = len(nodes) > 2000
    if directed_clustering is None:
        directed_clustering = compute_directed_clustering(G)
    notes["directed_clustering"] = (
        "Clustering có hướng theo NetworkX/Fagiolo, không trọng số."
    )

    # Degree (directed)
    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())
    deg_total_dir = {v: in_deg.get(v, 0) + out_deg.get(v, 0) for v in nodes}

    # Degree centrality (normalized) on directed graph
    try:
        in_deg_cent = nx.in_degree_centrality(G)
        out_deg_cent = nx.out_degree_centrality(G)
    except Exception:
        in_deg_cent = {v: 0.0 for v in nodes}
        out_deg_cent = {v: 0.0 for v in nodes}

    # Exact all-node shortest-path metrics are too slow for large graphs.
    if approximate:
        sample_size = min(128, len(nodes))
        landmarks = random.Random(0).sample(nodes, sample_size)
        landmark_set = set(landmarks)
        distance_sums = dict.fromkeys(nodes, 0.0)
        reciprocal_sums = dict.fromkeys(nodes, 0.0)
        reachable_counts = dict.fromkeys(nodes, 0)
        for source in landmarks:
            for target, distance in nx.single_source_shortest_path_length(G, source).items():
                if target == source:
                    continue
                distance_sums[target] += distance
                reciprocal_sums[target] += 1.0 / distance
                reachable_counts[target] += 1

        closeness = {}
        harmonic = {}
        population_size = max(1, len(nodes) - 1)
        for node in nodes:
            sampled_sources = sample_size - int(node in landmark_set)
            scale = population_size / max(1, sampled_sources)
            reachable = reachable_counts[node] * scale
            total_distance = distance_sums[node] * scale
            closeness[node] = (
                reachable * reachable / (total_distance * population_size)
                if total_distance > 0
                else 0.0
            )
            harmonic[node] = reciprocal_sums[node] * scale
        notes["closeness"] = f"Closeness gần đúng, lấy mẫu {sample_size} node nguồn."
        notes["harmonic"] = f"Harmonic gần đúng, lấy mẫu {sample_size} node nguồn."
    else:
        try:
            closeness = nx.closeness_centrality(G)
            notes["closeness"] = "Closeness centrality tính trên đồ thị có hướng G."
        except Exception as e:
            closeness = {v: 0.0 for v in nodes}
            notes["closeness"] = f"Lỗi closeness: {e}"

        try:
            harmonic = nx.harmonic_centrality(G)
            notes["harmonic"] = "Harmonic centrality tính trên đồ thị có hướng G (phù hợp đồ thị không liên thông mạnh)."
        except Exception as e:
            harmonic = {v: 0.0 for v in nodes}
            notes["harmonic"] = f"Lỗi harmonic: {e}"

    # Approximate betweenness on large graphs to keep the web page responsive.
    try:
        if approximate:
            betweenness = nx.betweenness_centrality(
                G, k=min(128, len(nodes)), normalized=True, seed=0
            )
            notes["betweenness"] = "Betweenness gần đúng, lấy mẫu tối đa 128 node."
        else:
            betweenness = nx.betweenness_centrality(G, normalized=True)
            notes["betweenness"] = "Betweenness centrality tính trên đồ thị có hướng G (chuẩn hoá)."
    except Exception as e:
        betweenness = {v: 0.0 for v in nodes}
        notes["betweenness"] = f"Lỗi betweenness: {e}"

    # Eigenvector (directed)
    eigenvector: Dict[str, float] = {v: 0.0 for v in nodes}
    try:
        eigenvector = nx.eigenvector_centrality(G, max_iter=1000, weight="weight")
        notes["eigenvector"] = "Eigenvector centrality tính trên đồ thị có hướng G (có trọng số)."
    except Exception:
        try:
            eigenvector = nx.eigenvector_centrality_numpy(G, weight="weight")
            notes["eigenvector"] = "Eigenvector centrality (numpy) tính trên đồ thị có hướng G (có trọng số)."
        except Exception as e:
            eigenvector = {v: 0.0 for v in nodes}
            notes["eigenvector"] = f"Lỗi eigenvector (có hướng): {e}"

    # Katz (directed)
    katz: Dict[str, float] = {v: 0.0 for v in nodes}
    try:
        if approximate:
            katz = nx.katz_centrality(G, alpha=0.001, beta=1.0, max_iter=2000, weight="weight")
            notes["katz"] = "Katz tính lặp trên đồ thị có hướng G (alpha=0.001)."
        else:
            try:
                katz = nx.katz_centrality_numpy(G, weight="weight")
                notes["katz"] = "Katz centrality (numpy) tính trên đồ thị có hướng G (có trọng số)."
            except Exception:
                katz = nx.katz_centrality(G, alpha=0.001, beta=1.0, max_iter=2000, weight="weight")
                notes["katz"] = "Katz centrality (power iteration) tính trên đồ thị có hướng G (alpha=0.001)."
    except Exception as e:
        katz = {v: 0.0 for v in nodes}
        notes["katz"] = f"Lỗi katz: {e}"

    # PageRank (directed)
    try:
        pagerank = nx.pagerank(G, weight="weight")
        notes["pagerank"] = "PageRank tính trên đồ thị có hướng G (có trọng số)."
    except Exception as e:
        pagerank = {v: 0.0 for v in nodes}
        notes["pagerank"] = f"Lỗi pagerank: {e}"

    # HITS (directed)
    try:
        hubs, authorities = nx.hits(G, max_iter=1000, normalized=True)
        notes["hits"] = "HITS (hub/authority) tính trên đồ thị có hướng G."
    except Exception as e:
        hubs = {v: 0.0 for v in nodes}
        authorities = {v: 0.0 for v in nodes}
        notes["hits"] = f"Lỗi HITS: {e}"

    # assemble per-node (directed measures only)
    per: Dict[str, Dict[str, Any]] = {}
    for v in nodes:
        per[v] = {
            "user": v,
            "in_degree": int(in_deg.get(v, 0)),
            "out_degree": int(out_deg.get(v, 0)),
            "total_degree": int(deg_total_dir.get(v, 0)),
            "in_degree_centrality": _safe_float(in_deg_cent.get(v, 0.0)),
            "out_degree_centrality": _safe_float(out_deg_cent.get(v, 0.0)),
            "directed_clustering": _safe_float(directed_clustering.get(v, 0.0)),
            "closeness": _safe_float(closeness.get(v, 0.0)),
            "harmonic": _safe_float(harmonic.get(v, 0.0)),
            "betweenness": _safe_float(betweenness.get(v, 0.0)),
            "eigenvector": _safe_float(eigenvector.get(v, 0.0)),
            "katz": _safe_float(katz.get(v, 0.0)),
            "pagerank": _safe_float(pagerank.get(v, 0.0)),
            "hub": _safe_float(hubs.get(v, 0.0)),
            "authority": _safe_float(authorities.get(v, 0.0)),
        }
    return per, notes
METRIC_DEFS = [
    ("in_degree", "Degree (In)", "Bậc vào (in-degree) trên đồ thị có hướng."),
    ("out_degree", "Degree (Out)", "Bậc ra (out-degree) trên đồ thị có hướng."),
    ("total_degree", "Degree (Tổng)", "Tổng bậc có hướng = in + out."),
    ("directed_clustering", "Clustering (có hướng)", "Hệ số clustering có hướng theo NetworkX/Fagiolo, không trọng số."),
    ("closeness", "Closeness", "Closeness centrality trên đồ thị có hướng."),
    ("harmonic", "Harmonic", "Harmonic centrality trên đồ thị có hướng."),
    ("betweenness", "Betweenness", "Betweenness centrality trên đồ thị có hướng."),
    ("eigenvector", "Eigenvector", "Eigenvector centrality trên đồ thị có hướng."),
    ("katz", "Katz", "Katz centrality trên đồ thị có hướng."),
    ("pagerank", "PageRank", "PageRank trên đồ thị có hướng."),
    ("hub", "HITS (Hub)", "Điểm Hub của HITS trên đồ thị có hướng."),
    ("authority", "HITS (Authority)", "Điểm Authority của HITS trên đồ thị có hướng."),
]


NODE_METRIC_FIELDS = [
    "user",
    "in_degree",
    "out_degree",
    "total_degree",
    "in_degree_centrality",
    "out_degree_centrality",
    "directed_clustering",
    "closeness",
    "harmonic",
    "betweenness",
    "eigenvector",
    "katz",
    "pagerank",
    "hub",
    "authority",
]

GLOBAL_METRIC_FIELDS = [
    "num_nodes",
    "num_directed_edges",
    "total_interactions",
    "is_directed",
    "is_multigraph_collapsed",
    "density_directed",
    "avg_directed_clustering",
    "avg_in_degree",
    "avg_out_degree",
    "max_in_degree",
    "max_out_degree",
]


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def build_dynamic_payload(edges: List[Tuple[str, str, str, str]]) -> Dict[str, Any]:
    records = []
    timestamps = []
    for source, target, time_value, revision_id in edges:
        timestamp_ms = _parse_timestamp_ms(time_value)
        records.append({
            "from": source,
            "to": target,
            "t": time_value,
            "ts": timestamp_ms,
            "revid": revision_id,
        })
        if timestamp_ms is not None:
            timestamps.append(timestamp_ms)

    records.sort(key=lambda record: record["ts"] if record["ts"] is not None else -1)
    return {
        "edges": records,
        "time_min_ms": min(timestamps) if timestamps else None,
        "time_max_ms": max(timestamps) if timestamps else None,
        "total_interactions": len(edges),
    }


def build_state(csv_path: Path, metrics_path: Path) -> Dict[str, Any]:
    edges, _, _ = load_edges(csv_path)
    metrics_df = pd.read_csv(metrics_path, float_precision="round_trip")
    required_columns = set(NODE_METRIC_FIELDS)
    required_columns.update(f"global_{key}" for key in GLOBAL_METRIC_FIELDS)
    required_columns.add("global_source_sha256")
    if not required_columns.issubset(metrics_df.columns):
        missing = sorted(required_columns.difference(metrics_df.columns))
        raise ValueError(f"CSV metrics thiếu các cột bắt buộc: {missing}")
    if metrics_df.empty:
        raise ValueError(f"CSV metrics không có dữ liệu: {metrics_path}")

    source_hash = str(metrics_df.iloc[0]["global_source_sha256"])
    if source_hash != _file_sha256(csv_path):
        raise ValueError(
            "CSV metrics không khớp với dữ liệu tương tác hiện tại. "
            "Hãy chạy lại compute_graph_metrics.py."
        )

    first_row = metrics_df.iloc[0]
    global_info = {
        key: _json_value(first_row[f"global_{key}"])
        for key in GLOBAL_METRIC_FIELDS
    }
    global_info["num_nodes"] = int(global_info["num_nodes"])
    global_info["num_directed_edges"] = int(global_info["num_directed_edges"])
    global_info["total_interactions"] = int(global_info["total_interactions"])
    global_info["max_in_degree"] = int(global_info["max_in_degree"])
    global_info["max_out_degree"] = int(global_info["max_out_degree"])

    users = [
        {key: _json_value(row[key]) for key in NODE_METRIC_FIELDS}
        for row in metrics_df[NODE_METRIC_FIELDS].to_dict(orient="records")
    ]
    notes = {
        column.removeprefix("note_"): _json_value(first_row[column])
        for column in metrics_df.columns
        if column.startswith("note_")
    }
    graph_payload = build_dynamic_payload(edges)
    if graph_payload["total_interactions"] != global_info["total_interactions"]:
        raise ValueError(
            "Số tương tác trong CSV metrics không khớp CSV đầu vào. "
            "Hãy chạy lại compute_graph_metrics.py."
        )

    return {
        "csv_path": str(csv_path),
        "metrics_path": str(metrics_path),
        "global": global_info,
        "notes": notes,
        "users": users,
        "metric_defs": METRIC_DEFS,
        "graph": graph_payload,
    }


def get_state(csv_path: Path, metrics_path: Path) -> Dict[str, Any]:
    global STATE, STATE_KEY
    csv_path = csv_path.resolve()
    metrics_path = metrics_path.resolve()
    csv_stat = csv_path.stat()
    metrics_stat = metrics_path.stat()
    state_key = (
        str(csv_path),
        str(metrics_path),
        csv_stat.st_mtime_ns,
        csv_stat.st_size,
        metrics_stat.st_mtime_ns,
        metrics_stat.st_size,
    )
    if STATE is None or STATE_KEY != state_key:
        STATE = build_state(csv_path, metrics_path)
        STATE_KEY = state_key
    return STATE


@app.route("/")
def index():
    csv_path, metrics_path = _request_paths()
    if not csv_path.is_file():
        return render_template_string(
            "<h1>Không tìm thấy CSV tương tác</h1><p>{{ path }}</p>",
            path=str(csv_path),
        ), 404
    if not metrics_path.is_file():
        return render_template_string(
            """<h1>Chưa có CSV metrics</h1>
            <p>Chạy <code>py compute_graph_metrics.py</code> trước khi mở dashboard.</p>
            <p>{{ path }}</p>""",
            path=str(metrics_path),
        ), 503

    state = get_state(csv_path, metrics_path)
    return render_template(
        "graph_dashboard.html",
        csv_path=state["csv_path"],
        metrics_path=state["metrics_path"],
        g=state["global"],
        notes=state["notes"],
        metric_defs=state["metric_defs"],
    )


def _request_paths() -> Tuple[Path, Path]:
    csv_path = Path(request.args.get("csv", str(DEFAULT_EDGES_CSV)))
    metrics_path = Path(request.args.get("metrics", str(DEFAULT_METRICS_CSV)))
    return csv_path, metrics_path


@app.route("/metrics-data")
def metrics_data():
    csv_path, metrics_path = _request_paths()
    state = get_state(csv_path, metrics_path)
    return jsonify({"users": state["users"]})


@app.route("/graph-data")
def graph_data():
    csv_path, metrics_path = _request_paths()
    state = get_state(csv_path, metrics_path)
    return jsonify(state["graph"])


def main():
    parser = argparse.ArgumentParser(description="Web phân tích đồ thị & độ đo Wikipedia Talk")
    parser.add_argument("--csv", type=Path, default=DEFAULT_EDGES_CSV, help="Đường dẫn edges_filtered.csv")
    parser.add_argument("--metrics-csv", type=Path, default=DEFAULT_METRICS_CSV, help="Đường dẫn CSV metrics đã tính")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    print(f"Loading precomputed metrics from: {args.metrics_csv}")
    state = get_state(args.csv, args.metrics_csv)
    print(f"Loaded {state['global']['num_nodes']} nodes, {state['global']['num_directed_edges']} directed edges")
    print(f"Starting web app at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()