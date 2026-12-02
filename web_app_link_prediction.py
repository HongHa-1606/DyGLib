#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Temporal link prediction web app for Wikipedia Talk interactions."""

from __future__ import annotations

import argparse
import csv
import json
import math
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from flask import Flask, jsonify, render_template_string, request

import demo_link_prediction_wiki_talk as demo

DEFAULT_ARTIFACTS_DIR = demo.DEFAULT_ARTIFACTS_DIR
DEFAULT_ORIGINAL_CSV = Path(__file__).resolve().parent / "edges_filtered.csv"

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False


@dataclass
class WebState:
    paths: demo.DemoPaths
    config: Dict[str, Any]
    node2id: Dict[str, int]
    id2node: Dict[int, str]
    events: np.ndarray
    predictor: Any
    original_nodes: List[Dict[str, Any]]
    original_csv_path: Path
    raw_time_min: float
    raw_time_max: float
    time_origin: float
    time_scale: float
    forecast_min_unix: float
    validation_cutoff_model: float
    test_cutoff_model: float
    test_start_unix: float
    engine_name: str
    engine_detail: str
    model_context: Optional[Dict[str, Any]] = None
    model_load_started: bool = False
    model_load_attempted: bool = False
    model_load_error: Optional[str] = None


state_lock = threading.Lock()
model_lock = threading.Lock()
web_state: Optional[WebState] = None


def read_interactions(csv_path: Path) -> np.ndarray:
    srcs, dsts, tss = [], [], []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            srcs.append(int(float(row["u"])))
            dsts.append(int(float(row["i"])))
            tss.append(float(row["ts"]))
    if not srcs:
        return np.zeros((0, 3), dtype=float)
    return np.column_stack([
        np.asarray(srcs, dtype=np.int64),
        np.asarray(dsts, dtype=np.int64),
        np.asarray(tss, dtype=float),
    ])


def read_unix_timestamps(csv_path: Path) -> np.ndarray:
    timestamps = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            value = row.get("t", row.get("UNIXTS"))
            if value is None or not str(value).strip():
                raise ValueError(f"Missing Unix timestamp in {csv_path.name}.")
            timestamps.append(float(value))
    if not timestamps:
        raise ValueError(f"No interactions found in {csv_path}.")
    return np.asarray(timestamps, dtype=np.float64)


def infer_time_transform(raw_timestamps: np.ndarray, model_timestamps: np.ndarray) -> Tuple[float, float]:
    if len(raw_timestamps) != len(model_timestamps):
        raise ValueError(
            "The original interaction CSV and DyGLib artifact contain different "
            "numbers of events; their time coordinates cannot be aligned."
        )
    raw_min = float(np.min(raw_timestamps))
    raw_span = float(np.max(raw_timestamps) - raw_min)
    model_min = float(np.min(model_timestamps))
    model_span = float(np.max(model_timestamps) - model_min)
    if raw_span <= 0 or model_span <= 0:
        raise ValueError("Cannot infer the timestamp scale from a constant timeline.")

    scale = raw_span / model_span
    origin = raw_min - model_min * scale
    converted = (raw_timestamps - origin) / scale
    if not np.allclose(converted, model_timestamps, rtol=0.0, atol=1e-9):
        raise ValueError(
            "The original CSV timestamps do not align with the DyGLib artifact "
            "timeline. Verify that both files describe the same ordered events."
        )
    return origin, scale


def resolve_unix_query_time(value: str, forecast_min: float, raw_max: float) -> float:
    value = str(value or "latest").strip().lower()
    if value in ("", "latest", "all", "max"):
        return raw_max + 1.0
    try:
        timestamp = float(value)
    except ValueError as error:
        raise ValueError("Thời điểm phải là một timestamp Unix hợp lệ.") from error
    if not math.isfinite(timestamp):
        raise ValueError("Timestamp phải là một số hữu hạn.")
    if timestamp < forecast_min:
        raise ValueError(
            "Mốc dự đoán thuộc phần train. Hãy chọn thời điểm trong validation hoặc test."
        )
    return timestamp


def resolve_candidate_limit(value: str) -> Optional[int]:
    normalized = str(value or "100").strip().lower()
    if normalized in ("", "all", "*"):
        return None
    try:
        limit = int(normalized)
    except ValueError as error:
        raise ValueError("Số ứng viên phải là số nguyên dương hoặc 'all'.") from error
    if limit < 1:
        raise ValueError("Số ứng viên phải lớn hơn 0.")
    return limit


def sort_node_rows(
    nodes: List[Dict[str, Any]],
    sort_by: str,
    scores: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    if sort_by == "score_desc" and scores is not None:
        return sorted(
            nodes,
            key=lambda node: (
                -scores.get(str(node["id"]), -1.0),
                -node["total"],
                node["name"].casefold(),
                node["id"],
            ),
        )
    sort_keys = {
        "score_desc": lambda node: (-node["total"], node["name"].casefold(), node["id"]),
        "total_desc": lambda node: (-node["total"], node["name"].casefold(), node["id"]),
        "out_desc": lambda node: (-node["out"], -node["total"], node["name"].casefold()),
        "in_desc": lambda node: (-node["in"], -node["total"], node["name"].casefold()),
        "name_asc": lambda node: (node["name"].casefold(), node["id"]),
        "id_asc": lambda node: (node["id"],),
    }
    return sorted(nodes, key=sort_keys[sort_by])


def format_unix_time(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%d/%m/%Y %H:%M:%S UTC")


def json_for_script(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


class HistoryPredictor:
    def __init__(self, events: np.ndarray, num_nodes: int):
        self.events = events
        self.num_nodes = int(num_nodes)
        self.src = events[:, 0].astype(np.int64) if len(events) else np.array([], dtype=np.int64)
        self.dst = events[:, 1].astype(np.int64) if len(events) else np.array([], dtype=np.int64)
        self.ts = events[:, 2].astype(float) if len(events) else np.array([], dtype=float)
        self.max_ts = float(self.ts.max()) if len(self.ts) else 0.0
        self.min_ts = float(self.ts.min()) if len(self.ts) else 0.0

    def all_nodes(self) -> List[int]:
        return list(range(1, self.num_nodes + 1))

    def history_mask(self, query_time: float) -> np.ndarray:
        return self.ts < float(query_time)

    def active_node_ids(self, query_time: float) -> Set[int]:
        mask = self.history_mask(query_time)
        if not np.any(mask):
            return set()
        return set(self.src[mask].tolist()) | set(self.dst[mask].tolist())

    def seen_destinations(self, src: int, query_time: float) -> Set[int]:
        mask = self.history_mask(query_time) & (self.src == int(src))
        return set(int(node_id) for node_id in self.dst[mask])

    def node_stats_before(self, query_time: float) -> Tuple[np.ndarray, np.ndarray]:
        mask = self.history_mask(query_time)
        # A directed graph snapshot stores one edge per ordered node pair.
        history_edges = np.column_stack((self.src[mask], self.dst[mask]))
        unique_edges = np.unique(history_edges, axis=0)
        out_counts = np.bincount(unique_edges[:, 0], minlength=self.num_nodes + 1)
        in_counts = np.bincount(unique_edges[:, 1], minlength=self.num_nodes + 1)
        return out_counts, in_counts


def load_original_nodes(edges_csv_path: Path, node2id: Dict[str, int]) -> List[Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    if edges_csv_path.exists():
        with edges_csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                u = str(row.get("u", row.get("\ufeffu", "")) or "").strip()
                v = str(row.get("v", "") or "").strip()
                for name, role in ((u, "out"), (v, "in")):
                    if not name:
                        continue
                    if name not in stats:
                        stats[name] = {"name": name, "out": 0, "in": 0}
                    stats[name][role] += 1
    for name in node2id.keys():
        if name not in stats:
            stats[name] = {"name": name, "out": 0, "in": 0}
    nodes = []
    for name, s in stats.items():
        internal_id = node2id.get(name)
        if internal_id is None:
            continue
        total = int(s["out"]) + int(s["in"])
        nodes.append({
            "id": int(internal_id),
            "name": name,
            "out": int(s["out"]),
            "in": int(s["in"]),
            "total": total,
        })
    nodes.sort(key=lambda x: (-x["total"], x["name"].lower()))
    return nodes


def try_build_dyglib_engine(paths: demo.DemoPaths):
    try:
        args = argparse.Namespace(
            artifacts_dir=paths.artifacts_dir,
            saved_models_dir=paths.saved_models_dir,
            model_path=None, seed=None, device="auto", split="test",
            batch_size=None, history_split="all", command="info",
        )
        ctx = demo.build_and_load(args, paths)
        return ctx, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def build_web_state() -> WebState:
    args = argparse.Namespace(
        artifacts_dir=DEFAULT_ARTIFACTS_DIR, saved_models_dir=None,
        model_path=None, seed=None, device="auto", split="test",
        batch_size=None, command="info",
    )
    paths = demo.resolve_paths(args)
    demo.ensure_artifacts(paths)
    config = demo.load_json(paths.config_path)
    node2id, id2node = demo.load_mappings(paths)
    dataset_name = config.get("dataset_name", config.get("dataset", "wiki_talk"))
    events_csv = paths.artifacts_dir / f"ml_{dataset_name}.csv"
    events = read_interactions(events_csv)
    predictor = HistoryPredictor(events, int(config.get("num_nodes", len(node2id))))

    original_csv_path = DEFAULT_ORIGINAL_CSV if DEFAULT_ORIGINAL_CSV.exists() else (paths.artifacts_dir / "edges_filtered.csv")
    raw_timestamps = read_unix_timestamps(original_csv_path)
    time_origin, time_scale = infer_time_transform(raw_timestamps, predictor.ts)
    val_ratio = float(config["val_ratio"])
    test_ratio = float(config["test_ratio"])
    validation_cutoff_model, test_cutoff_model = np.quantile(
        predictor.ts,
        [1.0 - val_ratio - test_ratio, 1.0 - test_ratio],
    )
    validation_events = predictor.ts > validation_cutoff_model
    test_events = predictor.ts > test_cutoff_model
    if not np.any(validation_events) or not np.any(test_events):
        raise ValueError("Cannot derive validation/test time ranges from the dataset.")
    forecast_min_unix = float(np.min(raw_timestamps[validation_events]))
    test_start_unix = float(np.min(raw_timestamps[test_events]))
    original_nodes = load_original_nodes(original_csv_path, node2id)

    return WebState(paths=paths, config=config, node2id=node2id, id2node=id2node,
                    events=events, predictor=predictor, original_nodes=original_nodes,
                    original_csv_path=original_csv_path,
                    raw_time_min=float(np.min(raw_timestamps)),
                    raw_time_max=float(np.max(raw_timestamps)),
                    time_origin=time_origin, time_scale=time_scale,
                    forecast_min_unix=forecast_min_unix,
                    validation_cutoff_model=float(validation_cutoff_model),
                    test_cutoff_model=float(test_cutoff_model),
                    test_start_unix=test_start_unix,
                    engine_name="dyglib",
                    engine_detail="DyGFormer đang được nạp sẵn trong nền.")


def get_web_state() -> WebState:
    global web_state
    with state_lock:
        if web_state is None:
            web_state = build_web_state()
        return web_state


def parse_node_token(token: str, node2id: Dict[str, int], id2node: Dict[int, str]) -> int:
    return demo.parse_user_token(token, node2id, id2node)


def _load_model_locked(ws: WebState) -> None:
    if ws.model_context is not None or ws.model_load_attempted:
        return
    ws.model_load_attempted = True
    context, error = try_build_dyglib_engine(ws.paths)
    if context is None:
        ws.model_load_error = error
        ws.engine_detail = f"Không thể nạp checkpoint DyGFormer: {error}"
        return
    context["batch_size"] = max(int(context["batch_size"]), 1024)
    ws.model_context = context
    checkpoint = Path(context["checkpoint"]).name
    ws.engine_detail = f"Đã nạp checkpoint DyGFormer: {checkpoint}."


def _preload_model(ws: WebState) -> None:
    with model_lock:
        _load_model_locked(ws)


def start_model_preload() -> None:
    ws = get_web_state()
    with model_lock:
        if ws.model_context is not None or ws.model_load_started or ws.model_load_attempted:
            return
        ws.model_load_started = True
        loader = threading.Thread(
            target=_preload_model,
            args=(ws,),
            name="dygformer-model-loader",
            daemon=True,
        )
        loader.start()


def score_candidates(ws: WebState, src: int, candidates: List[int], t: float) -> Tuple[np.ndarray, str]:
    if not candidates:
        raise ValueError("Không còn node đích nào phù hợp để dự đoán.")
    with model_lock:
        _load_model_locked(ws)
        if ws.model_context is None:
            raise RuntimeError(
                "Không thể thực hiện dự đoán bằng DyGFormer. "
                f"Chi tiết: {ws.model_load_error or 'checkpoint chưa được nạp'}"
            )
        context = ws.model_context

    scores = demo.score_pairs(context, src, candidates, t)
    return scores, f"DyGLib DyGFormer ({Path(context['checkpoint']).name})"


@app.route("/model-status")
def model_status():
    ws = get_web_state()
    if not ws.model_load_started and not ws.model_load_attempted and ws.model_context is None:
        start_model_preload()
    if ws.model_context is not None:
        return jsonify({"status": "ready", "message": ws.engine_detail})
    if ws.model_load_error:
        return jsonify({"status": "error", "message": ws.engine_detail})
    return jsonify({"status": "loading", "message": "Đang nạp DyGFormer trong nền..."})


TEMPLATE = r"""
<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Demo DyGFormer và dự đoán liên kết - Wikipedia Talk</title>
  <style>
    
:root {
    --bg: #f5f8fc;
    --card: #ffffff;
    --muted: #64748b;
    --text: #1e293b;
    --accent: #3b82f6;
    --ok: #16a34a;
    --warn: #d97706;
    --err: #dc2626;
    --border: #e2e8f0;
}

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family: "Segoe UI", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
}

.wrap {
    max-width: 1400px;
    margin: 0 auto;
    padding: 22px;
}

h1 {
    margin: 0 0 8px;
    font-size: 27px;
    font-weight: 700;
    color: #1e40af;
}

h2 {
    margin: 0 0 14px;
    font-size: 19px;
    color: #1e3a8a;
}

p {
    margin: 7px 0;
    color: var(--muted);
}

.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px;
    margin-top: 16px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
}

.row {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    align-items: end;
}

.row > div {
    flex: 1;
    min-width: 150px;
}

label {
    display: block;
    margin: 7px 0 5px;
    color: #334155;
    font-size: 14px;
    font-weight: 600;
}

input,
select,
button {
    width: 100%;
    padding: 10px 12px;
    border-radius: 9px;
    border: 1px solid #cbd5e1;
    background: #ffffff;
    color: #1e293b;
    font-size: 14px;
    outline: none;
    transition: all 0.2s ease;
}

input:focus,
select:focus {
    border-color: #3b82f6;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.12);
}

input::placeholder {
    color: #94a3b8;
}

button {
    background: #3b82f6;
    color: #ffffff;
    border: 1px solid #2563eb;
    cursor: pointer;
    font-weight: 600;
}

button:hover {
    background: #2563eb;
    transform: translateY(-1px);
}

.btn-sm {
    padding: 6px 10px;
    font-size: 12px;
    width: auto;
    margin: 2px;
}

.btn-alt {
    background: #64748b;
    border-color: #475569;
    color: #ffffff;
}

.btn-alt:hover {
    background: #475569;
}

.small {
    font-size: 13px;
    color: #64748b;
}

.err {
    color: #dc2626;
}

.warn {
    color: #d97706;
}

/* Bảng dữ liệu */
table {
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
    background: #ffffff;
}

th,
td {
    border-bottom: 1px solid #e2e8f0;
    padding: 11px 10px;
    text-align: left;
    vertical-align: middle;
}

th {
    color: #1e40af;
    background: #eff6ff;
    position: sticky;
    top: 0;
    z-index: 2;
    font-weight: 700;
    white-space: nowrap;
}

tr:nth-child(even) td {
    background: #f8fafc;
}

tr:hover td {
    background: #eaf3ff;
}

.table-wrap {
    max-height: 72vh;
    overflow: auto;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    background: #ffffff;
}

/* Nhãn thống kê */
.badge {
    display: inline-block;
    padding: 5px 10px;
    border-radius: 7px;
    background: #eff6ff;
    color: #1d4ed8;
    font-size: 12px;
    font-weight: 600;
    margin: 3px;
}

code {
    background: #eff6ff;
    border: 1px solid #dbeafe;
    border-radius: 5px;
    padding: 2px 6px;
    color: #1d4ed8;
}

.kpi {
    font-size: 22px;
    font-weight: 700;
    color: #15803d;
    background: #f0fdf4;
    padding: 14px;
    border-radius: 9px;
}

.actions {
    white-space: nowrap;
}

/* Thanh cuộn */
.table-wrap::-webkit-scrollbar {
    width: 9px;
    height: 9px;
}

.table-wrap::-webkit-scrollbar-thumb {
    background: #cbd5e1;
    border-radius: 10px;
}

.table-wrap::-webkit-scrollbar-thumb:hover {
    background: #94a3b8;
}

/* Responsive */
@media (max-width: 768px) {
    .wrap {
        padding: 10px;
    }

    h1 {
        font-size: 21px;
    }

    .card {
        padding: 12px;
    }

    .table-wrap {
        max-height: 65vh;
    }
}

    .top-nav { display:flex; gap:10px; align-items:center; margin-bottom:10px; flex-wrap:wrap; }
    .top-nav a { display:inline-block; padding:8px 12px; border-radius:8px; border:1px solid var(--border); background:#eef4fb; color:#0d47a1; text-decoration:none; font-weight:600; }
    .top-nav a:hover { background:#e3edf9; }
    .wrap { max-width:1280px; padding:28px 22px 44px; }
    .top-nav a { background:#fff; border-color:#dbe4f0; box-shadow:0 2px 6px rgba(15,23,42,.04); }
    .eyebrow { color:#1d4ed8; font-size:11px; letter-spacing:.12em; font-weight:800; }
    .compact-header { display:flex; justify-content:space-between; align-items:center; gap:16px; margin:12px 0 18px; }
    .compact-header .small { margin:0; text-align:right; }
    .card { padding:22px; box-shadow:0 8px 24px rgba(15,23,42,.055); }
    .filter-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; }
    .filter-grid label { display:block; margin-bottom:5px; font-size:13px; font-weight:650; color:#27476f; }
    .filter-grid input,.filter-grid select { width:100%; min-width:0; }
    .filter-wide { grid-column:1/-1; }
    .time-control { padding:12px; border:1px solid #dbeafe; border-radius:10px; background:#f7fbff; }
    .time-control-head,.filter-actions { display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }
    .filter-actions { justify-content:flex-start; margin-top:14px; }
    .filter-actions button { width:auto; }
    .filter-note { margin:6px 0 0; }
    .table-summary { margin:0 0 12px; }
    :root { --bg:#eff6ff; --card:#fff; --muted:#60748f; --text:#102a52; --accent:#2563eb; --border:#d8e6f8; }
    body { background:radial-gradient(circle at 8% 0%,rgba(59,130,246,.11),transparent 30rem),#eff6ff; color:#102a52; }
    h1 { color:#1d4ed8; }
    h2 { color:#153e75; }
    .card { border-color:#dbeafe; box-shadow:0 10px 28px rgba(30,64,175,.07); }
    .top-nav a { color:#1d4ed8; border-color:#cfe0fb; }
    .badge { background:#eaf2ff; color:#1d4ed8; }
    button { background:linear-gradient(135deg,#3b82f6,#1d4ed8); border-color:#2563eb; }
    button:hover { background:linear-gradient(135deg,#2563eb,#1e40af); }
    .btn-alt { background:#eaf2ff; border-color:#bfd4f5; color:#1d4ed8; }
    .btn-alt:hover { background:#dbeafe; }
    th { color:#164e9b; background:#eaf2ff; }
    tr:nth-child(even) td { background:#f6faff; }
    tr:hover td { background:#e8f2ff; }
    button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible { outline:3px solid rgba(14,165,233,.35); outline-offset:2px; }
    @media (max-width: 900px) { .filter-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
    @media (max-width: 760px) { .wrap { padding:12px 10px 28px; } .card { padding:15px; } .compact-header { align-items:flex-start; flex-direction:column; } .compact-header .small { text-align:left; } }
    @media (max-width: 520px) { .filter-grid { grid-template-columns:1fr; } }

  </style>
</head>
<body>
  <div class="wrap">
    <div class="top-nav">
      <a href="/">Dự đoán liên kết</a>
      <a href="/graph/">Phân tích đồ thị</a>
    </div>
    <header class="compact-header">
      <span class="eyebrow">WIKIPEDIA TALK · DyGFormer</span>
      <span class="small" id="modelStatus" role="status" aria-live="polite">{{ engine_detail }}</span>
    </header>

    {% if error %}
      <div class="card"><b class="err">Lỗi:</b> <span class="err">{{ error }}</span></div>
    {% endif %}

    <div class="card">
      <h2>Lọc và sắp xếp danh sách node</h2>
      <form id="filterForm" method="get" action="/">
        <input type="hidden" name="src" value="{{ form.src }}">
        <input type="hidden" name="mode" value="rank">
        <div class="filter-grid">
          <div class="time-control filter-wide">
            <div class="time-control-head">
              <label for="timeSlider">Thời điểm dự đoán t</label>
              <span id="timeLabel" class="small">{{ query_time_label }}</span>
              <button type="button" class="btn-sm btn-alt" onclick="setLatestTime()">Mới nhất</button>
            </div>
            <input id="timeSlider" name="time" type="range"
                   min="{{ time_min_unix }}" max="{{ time_max_unix }}"
                   value="{{ selected_time_unix }}" step="1"
                   aria-label="Thời điểm dự đoán theo Unix timestamp">
            <div class="time-control-head small">
              <span>{{ time_min_label }}</span>
              <span>{{ time_max_label }}</span>
            </div>
            <p class="small filter-note">Thời gian hiển thị UTC; không thể chọn giai đoạn huấn luyện.</p>
          </div>
          <div>
            <label for="nodeSearch">Tên hoặc ID node</label>
            <input id="nodeSearch" name="node_search" value="{{ form.node_search }}"
                   placeholder="Tìm tên hoặc ID...">
          </div>
          <div>
            <label for="candidatePool">Tập node</label>
            <select id="candidatePool" name="candidate_pool">
              <option value="active" {% if form.candidate_pool=='active' %}selected{% endif %}>Đã hoạt động trước t</option>
              <option value="all" {% if form.candidate_pool=='all' %}selected{% endif %}>Toàn bộ node</option>
            </select>
          </div>
          <div>
            <label for="nodeMinOut">Out tối thiểu trước t</label>
            <input id="nodeMinOut" name="node_min_out" type="number" min="0" step="1" value="{{ form.node_min_out }}">
          </div>
          <div>
            <label for="nodeMinIn">In tối thiểu trước t</label>
            <input id="nodeMinIn" name="node_min_in" type="number" min="0" step="1" value="{{ form.node_min_in }}">
          </div>
          <div>
            <label for="nodeMinTotal">Tổng bậc tối thiểu</label>
            <input id="nodeMinTotal" name="node_min_total" type="number" min="0" step="1" value="{{ form.node_min_total }}">
          </div>
          <div>
            <label for="excludeSeenDst">Đích đã liên kết trước t</label>
            <select id="excludeSeenDst" name="exclude_seen_dst">
              <option value="0" {% if form.exclude_seen_dst=='0' %}selected{% endif %}>Cho phép</option>
              <option value="1" {% if form.exclude_seen_dst=='1' %}selected{% endif %}>Loại khỏi danh sách</option>
            </select>
          </div>
          <div>
            <label for="minProb">Điểm tối thiểu</label>
            <input id="minProb" name="min_prob" type="number" min="0" max="1" step="0.01"
                   value="{{ form.min_prob }}" placeholder="0 đến 1">
          </div>
          <div>
            <label for="sortMode">Sắp xếp theo</label>
            <select id="sortMode" name="sort_by">
              <option value="score_desc" {% if form.sort_by=='score_desc' %}selected{% endif %}>Điểm liên kết giảm dần (sau khi chọn u)</option>
              <option value="total_desc" {% if form.sort_by=='total_desc' %}selected{% endif %}>Tổng trước t giảm dần</option>
              <option value="out_desc" {% if form.sort_by=='out_desc' %}selected{% endif %}>Out trước t giảm dần</option>
              <option value="in_desc" {% if form.sort_by=='in_desc' %}selected{% endif %}>In trước t giảm dần</option>
              <option value="name_asc" {% if form.sort_by=='name_asc' %}selected{% endif %}>Tên A → Z</option>
              <option value="id_asc" {% if form.sort_by=='id_asc' %}selected{% endif %}>ID tăng dần</option>
            </select>
          </div>
          <div>
            <label for="limitInput">Số node hiển thị / chấm điểm</label>
            <select id="limitInput" name="limit">
              {% for value in ['25', '50', '100', '250', '500', '1000', 'all'] %}
                <option value="{{ value }}" {% if form.limit==value %}selected{% endif %}>
                  {% if value=='all' %}Tất cả{% else %}{{ value }} node{% endif %}
                </option>
              {% endfor %}
            </select>
          </div>
        </div>
        <div class="filter-actions">
          <button type="submit">Áp dụng bộ lọc</button>
          <button type="button" class="btn-alt" onclick="clearFilters()">Xóa bộ lọc</button>
        </div>
        <p class="small filter-note">Chọn “Tất cả” có thể mất nhiều thời gian khi chấm điểm toàn bộ node.</p>
      </form>
    </div>

    <div class="card">
      <h2>{% if src_id is not none %}Dự đoán liên kết từ u = {{ src_label }}{% else %}Danh sách node{% endif %}</h2>
      <p class="small table-summary">
        {% if src_id is not none and form.mode=='rank' %}
          {{ table_node_count }} kết quả từ {{ candidate_count }} node đã chấm tại {{ query_time_label }}.
        {% else %}
          Đang hiển thị {{ table_node_count }} / {{ filtered_node_count }} node phù hợp tại {{ query_time_label }}.
        {% endif %}
        {% if src_id is not none %}Nhấn Chọn ở dòng khác để đổi node nguồn u.{% else %}Nhấn Chọn ở một dòng để xem điểm liên kết dự đoán.{% endif %}
      </p>
      <p class="small">Out/In là số node kề duy nhất trong đồ thị có hướng trước t; các tương tác lặp cùng chiều chỉ tính một cạnh. Tổng = Out + In.</p>
      <div class="table-wrap">
        <table id="mainTable">
          <thead>
            <tr>
              <th>ID</th><th>Tên</th><th>Out trước t</th><th>In trước t</th>
              <th>Tổng trước t</th><th>Điểm liên kết</th><th>Chọn</th>
            </tr>
          </thead>
          <tbody id="tableBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const NODES = {{ nodes_json|safe }};
    const SCORES = {{ scores_json|safe }};

    function escapeHtml(value){
      return String(value).replace(/[&<>"']/g, character => ({
        '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'
      })[character]);
    }

    function selectSource(nodeId){
      const form = document.getElementById('filterForm');
      const query = new URLSearchParams(new FormData(form));
      query.set('src', String(nodeId));
      query.set('mode', 'rank');
      window.location.assign(`/?${query.toString()}`);
    }

    function formatUtc(seconds){
      return new Intl.DateTimeFormat('vi-VN', {
        timeZone:'UTC', year:'numeric', month:'2-digit', day:'2-digit',
        hour:'2-digit', minute:'2-digit', second:'2-digit', hour12:false
      }).format(new Date(Number(seconds) * 1000)) + ' UTC';
    }

    function updateTimeLabel(){
      const slider = document.getElementById('timeSlider');
      document.getElementById('timeLabel').textContent = formatUtc(slider.value);
    }

    function setLatestTime(){
      const slider = document.getElementById('timeSlider');
      slider.value = slider.max;
      updateTimeLabel();
    }

    function clearFilters(){
      const source = document.querySelector('#filterForm [name="src"]').value;
      const query = new URLSearchParams({mode:'rank'});
      if(source) query.set('src', source);
      window.location.assign(`/?${query.toString()}`);
    }

    let modelStatusTimer = null;
    async function refreshModelStatus(){
      const status = document.getElementById('modelStatus');
      try{
        const response = await fetch('/model-status');
        if(!response.ok) throw new Error(`HTTP ${response.status}`);
        const result = await response.json();
        status.textContent = result.message;
        status.dataset.state = result.status;
        if(result.status !== 'loading' && modelStatusTimer){
          clearInterval(modelStatusTimer);
          modelStatusTimer = null;
        }
      }catch(error){
        status.textContent = `Không đọc được trạng thái model: ${error.message}`;
      }
    }

    function renderTable(){
      const body = document.getElementById('tableBody');
      if(!NODES.length){
        body.innerHTML = '<tr><td colspan="7" class="small">Không có node nào phù hợp với bộ lọc hiện tại.</td></tr>';
        return;
      }
      body.innerHTML = NODES.map(node => {
        const score = SCORES ? SCORES[String(node.id)] : undefined;
        const scoreText = score === undefined ? '—' : Number(score).toFixed(8);
        return `<tr>
          <td>${node.id}</td>
          <td>${escapeHtml(node.name)}</td>
          <td>${node.out}</td>
          <td>${node.in}</td>
          <td>${node.total}</td>
          <td>${scoreText}</td>
          <td><button type="button" class="btn-sm" onclick="selectSource(${node.id})">Chọn</button></td>
        </tr>`;
      }).join('');
    }
    modelStatusTimer = setInterval(refreshModelStatus, 1200);
    refreshModelStatus();
    document.getElementById('timeSlider').addEventListener('input', updateTimeLabel);
    renderTable();
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    ws = get_web_state()
    form = {
        "src": (request.args.get("src") or "").strip(),
        "dst": (request.args.get("dst") or "").strip(),
        "node_search": (request.args.get("node_search") or "").strip(),
        "node_min_out": (request.args.get("node_min_out") or "0").strip(),
        "node_min_in": (request.args.get("node_min_in") or "0").strip(),
        "node_min_total": (request.args.get("node_min_total") or "0").strip(),
        "time": (request.args.get("time") or "latest").strip(),
        "mode": (request.args.get("mode") or "rank").strip(),
        "candidate_pool": (request.args.get("candidate_pool") or "active").strip(),
        "exclude_seen_dst": request.args.get("exclude_seen_dst") or "0",
        "min_prob": (request.args.get("min_prob") or "").strip(),
        "sort_by": (request.args.get("sort_by") or "score_desc").strip(),
        "limit": (request.args.get("limit") or "100").strip(),
    }
    if form["dst"]:
        form["mode"] = "pair"
    selected_unix = ws.raw_time_max + 1.0
    query_t = ws.predictor.max_ts + 1.0 / ws.time_scale
    error = ""
    response_status = 200
    node_min_out = 0
    node_min_in = 0
    node_min_total = 0
    min_prob: Optional[float] = None
    candidate_limit: Optional[int] = 100
    try:
        selected_unix = resolve_unix_query_time(
            form["time"], ws.forecast_min_unix, ws.raw_time_max
        )
        if selected_unix > ws.raw_time_max + 1.0:
            raise ValueError("Chọn thời điểm trong khoảng thời gian của dữ liệu.")
        query_t = (selected_unix - ws.time_origin) / ws.time_scale
        if form["mode"] not in ("pair", "rank"):
            raise ValueError("Chế độ dự đoán không hợp lệ.")
        if form["candidate_pool"] not in ("active", "all"):
            raise ValueError("Tập node đích không hợp lệ.")
        if form["exclude_seen_dst"] not in ("0", "1"):
            raise ValueError("Tùy chọn lọc node đích không hợp lệ.")
        node_min_out = int(form["node_min_out"])
        node_min_in = int(form["node_min_in"])
        node_min_total = int(form["node_min_total"])
        if min(node_min_out, node_min_in, node_min_total) < 0:
            raise ValueError("Các ngưỡng bậc node không được âm.")
        if form["min_prob"]:
            min_prob = float(form["min_prob"])
            if not math.isfinite(min_prob) or not 0 <= min_prob <= 1:
                raise ValueError("Điểm tối thiểu phải nằm trong khoảng từ 0 đến 1.")
        if form["sort_by"] not in {
            "score_desc",
            "total_desc",
            "out_desc",
            "in_desc",
            "name_asc",
            "id_asc",
        }:
            raise ValueError("Kiểu sắp xếp không hợp lệ.")
        candidate_limit = resolve_candidate_limit(form["limit"])
    except ValueError as exception:
        error = str(exception)
        response_status = 400
        form["time"] = "latest"
        selected_unix = ws.raw_time_max + 1.0
        query_t = ws.predictor.max_ts + 1.0 / ws.time_scale
        form["candidate_pool"] = "active"
        form["node_min_out"] = "0"
        form["node_min_in"] = "0"
        form["node_min_total"] = "0"
        form["sort_by"] = "score_desc"
        form["limit"] = "100"

    forecast_phase_label = (
        "Validation" if query_t <= ws.test_cutoff_model else "Test"
    )
    history_mask = ws.predictor.history_mask(query_t)
    active_ids = ws.predictor.active_node_ids(query_t)
    out_counts, in_counts = ws.predictor.node_stats_before(query_t)
    nodes = []
    node_search = form["node_search"].casefold()
    for node in ws.original_nodes:
        node_id = int(node["id"])
        if form["candidate_pool"] == "active" and node_id not in active_ids:
            continue
        if node_search and node_search not in node["name"].casefold() and node_search not in str(node_id):
            continue
        out_count = int(out_counts[node_id])
        in_count = int(in_counts[node_id])
        if (
            out_count < node_min_out
            or in_count < node_min_in
            or out_count + in_count < node_min_total
        ):
            continue
        nodes.append({
            "id": node_id,
            "name": node["name"],
            "out": out_count,
            "in": in_count,
            "total": out_count + in_count,
        })

    seen_dst_map: Dict[str, bool] = {}
    pair_result = None
    scores_json = "null"
    src_id_json = "null"
    src_id = None
    src_label = ""
    used_engine = ""
    candidate_count = 0
    filtered_node_count = len(nodes)
    display_nodes = sort_node_rows(nodes, form["sort_by"])
    if candidate_limit is not None:
        display_nodes = display_nodes[:candidate_limit]
    mode = "pair" if form["dst"] else form["mode"]
    form["mode"] = mode
    if not error and mode == "pair" and not form["src"]:
        error = "Nhập node nguồn u và node đích v để chấm một cặp."
        response_status = 400
    common = dict(
        engine_detail=ws.engine_detail,
        original_csv_name=ws.original_csv_path.name,
        total_nodes=len(ws.original_nodes),
        active_node_count=len(active_ids),
        history_event_count=int(np.count_nonzero(history_mask)),
        table_node_count=len(display_nodes),
        filtered_node_count=len(nodes),
        time_min_unix=int(math.ceil(ws.forecast_min_unix)),
        time_max_unix=int(math.ceil(ws.raw_time_max + 1.0)),
        time_min_label=format_unix_time(ws.forecast_min_unix),
        time_max_label=format_unix_time(ws.raw_time_max + 1.0),
        test_start_label=format_unix_time(ws.test_start_unix),
        forecast_phase_label=forecast_phase_label,
        selected_time_unix=int(round(selected_unix)),
        query_time_label=format_unix_time(selected_unix),
        nodes_json=json_for_script(display_nodes),
        scores_json=scores_json,
        seen_dst_json=json_for_script(seen_dst_map),
        src_id_json=src_id_json,
        form=form,
        error=error,
        pair_result=pair_result,
        src_id=src_id,
        src_label=src_label,
        query_t=query_t,
        used_engine=used_engine,
        candidate_count=candidate_count,
    )

    if not error and form["src"]:
        try:
            src = parse_node_token(form["src"], ws.node2id, ws.id2node)
            seen_destinations = ws.predictor.seen_destinations(src, query_t)
            seen_dst_map = {str(node_id): True for node_id in seen_destinations}
            src_id_json = json.dumps(src)
            src_label = f"{src} ({ws.id2node.get(src, '<unknown>')})"
            common.update(
                seen_dst_json=json_for_script(seen_dst_map),
                src_id_json=src_id_json,
                src_id=src,
                src_label=src_label,
            )

            if mode == "pair":
                if not form["dst"]:
                    raise ValueError("Nhập cả node nguồn u và node đích v để chấm một cặp.")
                dst_id = parse_node_token(form["dst"], ws.node2id, ws.id2node)
                pair_scores, used_engine = score_candidates(ws, src, [dst_id], query_t)
                pair_result = {
                    "src": src,
                    "dst": dst_id,
                    "score": float(pair_scores[0]),
                    "src_name": ws.id2node.get(src, "<unknown>"),
                    "dst_name": ws.id2node.get(dst_id, "<unknown>"),
                    "seen_before_text": "đã có tương tác" if dst_id in seen_destinations else "chưa có tương tác",
                    "engine": used_engine,
                }
                score_map = {str(dst_id): float(pair_scores[0])}
                display_nodes = [{
                    "id": dst_id,
                    "name": pair_result["dst_name"],
                    "out": int(out_counts[dst_id]),
                    "in": int(in_counts[dst_id]),
                    "total": int(out_counts[dst_id] + in_counts[dst_id]),
                }]
                filtered_node_count = len(display_nodes)
            else:
                candidate_nodes = [
                    node for node in nodes
                    if node["id"] != src
                    and (
                        form["exclude_seen_dst"] != "1"
                        or node["id"] not in seen_destinations
                    )
                ]
                candidate_nodes = sort_node_rows(candidate_nodes, form["sort_by"])
                if candidate_limit is not None:
                    candidate_nodes = candidate_nodes[:candidate_limit]
                candidates = [node["id"] for node in candidate_nodes]
                score_map: Dict[str, float] = {}
                candidate_count = len(candidates)
                if candidates:
                    scores, used_engine = score_candidates(ws, src, candidates, query_t)
                    for dst_id, score in zip(candidates, scores):
                        score_map[str(dst_id)] = float(score)
                if min_prob is not None:
                    candidate_nodes = [
                        node for node in candidate_nodes
                        if score_map[str(node["id"])] >= min_prob
                    ]
                display_nodes = sort_node_rows(candidate_nodes, form["sort_by"], score_map)

            common.update(
                nodes_json=json_for_script(display_nodes),
                table_node_count=len(display_nodes),
                scores_json=json_for_script(score_map),
                seen_dst_json=json_for_script(seen_dst_map),
                src_id_json=src_id_json,
                pair_result=pair_result,
                src_id=src,
                src_label=src_label,
                used_engine=used_engine,
                candidate_count=candidate_count,
                filtered_node_count=filtered_node_count,
            )
        except ValueError as exception:
            common["error"] = str(exception)
            response_status = 400
        except RuntimeError as exception:
            common["error"] = str(exception)
            common["engine_detail"] = ws.engine_detail
            response_status = 503

    return render_template_string(TEMPLATE, **common), response_status


def main():
    parser = argparse.ArgumentParser(description="Web du doan lien ket (load node tu edges_filtered.csv, 1 trang, khong lap)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--original-csv", type=Path, default=None, help="Duong dan edges_filtered.csv goc")
    args = parser.parse_args()
    global DEFAULT_ORIGINAL_CSV
    if args.original_csv is not None:
        DEFAULT_ORIGINAL_CSV = args.original_csv.resolve()
    start_model_preload()
    print(f"Starting web app at http://{args.host}:{args.port}")
    print(f"Artifacts: {DEFAULT_ARTIFACTS_DIR}")
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)


if __name__ == "__main__":
    main()
