#!/usr/bin/env python3
"""Precompute graph and node metrics into a full-precision CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Tuple

import pandas as pd

from web_graph_analysis import (
    BASE_DIR,
    GLOBAL_METRIC_FIELDS,
    build_graphs,
    compute_centralities,
    compute_directed_clustering,
    compute_global,
    load_edges,
    _file_sha256,
)


def metrics_csv_is_current(output_csv: Path, source_hash: str) -> bool:
    if not output_csv.is_file():
        return False
    try:
        with output_csv.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            row = next(reader, None)
    except (OSError, UnicodeError, csv.Error):
        return False
    required_columns = {"directed_clustering", "global_avg_directed_clustering"}
    return bool(
        row
        and reader.fieldnames
        and required_columns.issubset(reader.fieldnames)
        and row.get("global_source_sha256") == source_hash
    )


def compute_metrics(edges_csv: Path, output_csv: Path) -> Tuple[Path, bool]:
    edges_csv = edges_csv.resolve()
    output_csv = output_csv.resolve()
    if edges_csv == output_csv:
        raise ValueError("The metrics output path must not overwrite the interaction CSV.")
    source_hash = _file_sha256(edges_csv)
    if metrics_csv_is_current(output_csv, source_hash):
        return output_csv, True

    interactions, _, pair_weights = load_edges(edges_csv)
    if not interactions:
        raise ValueError(f"No valid interactions found in {edges_csv}")

    graph = build_graphs(interactions, pair_weights)
    directed_clustering = compute_directed_clustering(graph)
    global_info, _ = compute_global(graph, pair_weights, directed_clustering)
    node_metrics, metric_notes = compute_centralities(graph, directed_clustering)
    rows = []
    for node_metrics_row in node_metrics.values():
        row = dict(node_metrics_row)
        row.update({
            f"global_{key}": global_info[key]
            for key in GLOBAL_METRIC_FIELDS
        })
        row["global_source_sha256"] = source_hash
        row.update({
            f"note_{key}": note
            for key, note in metric_notes.items()
        })
        rows.append(row)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )
    return output_csv, False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Precompute graph metrics once and save a CSV for the dashboard."
    )
    parser.add_argument(
        "--edges-csv",
        type=Path,
        default=BASE_DIR / "edges_filtered.csv",
        help="Interaction CSV with u, v, t, and revid columns",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=BASE_DIR / "graph_analysis_metrics.csv",
        help="Output path for the full-precision metrics CSV",
    )
    args = parser.parse_args()

    output_csv, reused = compute_metrics(args.edges_csv, args.output_csv)
    if reused:
        print(f"Using existing metrics CSV; source data is unchanged: {output_csv}")
    else:
        print(f"Saved full-precision graph metrics: {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
