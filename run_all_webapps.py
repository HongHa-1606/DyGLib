#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Serve link prediction and graph analysis on one host and port."""

from __future__ import annotations

import argparse

from werkzeug.middleware.dispatcher import DispatcherMiddleware
from werkzeug.serving import run_simple

import web_app_link_prediction
import web_graph_analysis


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run link prediction and graph analysis on one web address."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    graph_state = web_graph_analysis.get_state(
        web_graph_analysis.DEFAULT_EDGES_CSV,
        web_graph_analysis.DEFAULT_METRICS_CSV,
    )
    print(
        "Loaded graph metrics for "
        f"{graph_state['global']['num_nodes']} nodes and "
        f"{graph_state['global']['num_directed_edges']} directed edges."
    )
    web_app_link_prediction.start_model_preload()
    application = DispatcherMiddleware(
        web_app_link_prediction.app,
        {"/graph": web_graph_analysis.app},
    )

    print(f"Temporal link prediction: http://{args.host}:{args.port}/")
    print("DyGFormer is preloading in the background.", flush=True)
    print(f"Graph analysis: http://{args.host}:{args.port}/graph/")
    print("Press Ctrl+C to stop both pages.", flush=True)
    run_simple(args.host, args.port, application, threaded=True, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
