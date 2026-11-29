#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inference and evaluation demo for DyGLib DyGFormer on Wiki Talk interactions."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "wiki_talk_dygformer_artifacts"
DATASET_NAME = "wiki_talk"
MODEL_NAME = "DyGFormer"


@dataclass(frozen=True)
class DemoPaths:
    artifacts_dir: Path
    saved_models_dir: Path
    config_path: Path
    node2id_path: Path
    id2node_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Temporal link prediction demo using the DyGLib DyGFormer model"
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="demo",
        choices=[
            "demo",
            "info",
            "metrics",
            "evaluate",
            "predict-pair",
            "recommend",
            "stream-test",
            "save-model",
            "list-checkpoints",
        ],
    )
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--split", choices=["val", "test", "ind_val", "ind_test", "all"], default="test"
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--src", type=str, default=None)
    parser.add_argument("--dst", type=str, default=None)
    parser.add_argument("--time", type=str, default="latest")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--max-events", type=int, default=20)
    parser.add_argument(
        "--history-split", choices=["train", "val", "test", "all"], default="all"
    )
    parser.add_argument("--candidate-pool", choices=["all", "seen"], default="all")
    parser.add_argument("--exclude-seen-dst", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--out-name", type=str, default=None)
    return parser.parse_args()


def resolve_artifacts_dir(args: argparse.Namespace) -> Path:
    return args.artifacts_dir.expanduser().resolve()


def resolve_paths(args: argparse.Namespace) -> DemoPaths:
    artifacts_dir = resolve_artifacts_dir(args)
    saved_models_dir = getattr(args, "saved_models_dir", None)
    if saved_models_dir is None:
        saved_models_dir = artifacts_dir / "saved_models"
    else:
        saved_models_dir = Path(saved_models_dir).expanduser().resolve()
    return DemoPaths(
        artifacts_dir=artifacts_dir,
        saved_models_dir=saved_models_dir,
        config_path=artifacts_dir / "config.json",
        node2id_path=artifacts_dir / "node2id.json",
        id2node_path=artifacts_dir / "id2node.json",
    )


def _artifacts_dir(value) -> Path:
    path = value.artifacts_dir if isinstance(value, DemoPaths) else Path(value)
    return path.expanduser().resolve()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def ensure_artifacts(artifacts_dir: Path) -> None:
    artifacts_dir = _artifacts_dir(artifacts_dir)
    required = [
        artifacts_dir / "config.json",
        artifacts_dir / "node2id.json",
        artifacts_dir / "id2node.json",
        artifacts_dir / f"ml_{DATASET_NAME}.csv",
        artifacts_dir / f"ml_{DATASET_NAME}.npy",
        artifacts_dir / f"ml_{DATASET_NAME}_node.npy",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing DyGLib artifacts:\n- " + "\n- ".join(missing)
        )


def load_mappings(artifacts_dir: Path) -> Tuple[Dict[str, int], Dict[int, str]]:
    artifacts_dir = _artifacts_dir(artifacts_dir)
    node2id = {
        str(name): int(node_id)
        for name, node_id in load_json(artifacts_dir / "node2id.json").items()
    }
    id2node_raw = load_json(artifacts_dir / "id2node.json")
    id2node = {int(node_id): str(name) for node_id, name in id2node_raw.items()}
    for name, node_id in node2id.items():
        id2node.setdefault(node_id, name)
    if not node2id or not id2node:
        raise ValueError("Node mappings are empty.")
    return node2id, id2node


def list_checkpoints(saved_models_dir: Path):
    return sorted(saved_models_dir.glob("*.pth")) if saved_models_dir.exists() else []


def select_checkpoint(
    artifacts_dir: Path,
    model_path: Optional[Path],
    seed: Optional[int],
) -> Path:
    if model_path is not None:
        checkpoint = model_path.expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint

    saved_models_dir = artifacts_dir / "saved_models"
    checkpoints = list_checkpoints(saved_models_dir)
    if seed is not None:
        checkpoints = [path for path in checkpoints if f"seed{seed}" in path.name]
    if not checkpoints:
        raise FileNotFoundError(
            f"No matching .pth checkpoint found in {saved_models_dir}."
        )
    return checkpoints[0]


def get_model_stack():
    import torch
    import torch.nn as nn

    from evaluate_models_utils import evaluate_model_link_prediction
    from models.DyGFormer import DyGFormer
    from models.modules import MergeLayer
    from utils.DataLoader import Data, get_idx_data_loader, get_link_prediction_data
    from utils.utils import NegativeEdgeSampler, get_neighbor_sampler

    return {
        "torch": torch,
        "nn": nn,
        "DyGFormer": DyGFormer,
        "MergeLayer": MergeLayer,
        "evaluate_model_link_prediction": evaluate_model_link_prediction,
        "get_idx_data_loader": get_idx_data_loader,
        "get_link_prediction_data": get_link_prediction_data,
        "Data": Data,
        "NegativeEdgeSampler": NegativeEdgeSampler,
        "get_neighbor_sampler": get_neighbor_sampler,
    }


def get_device(torch, requested: str):
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_and_load(args: argparse.Namespace, artifacts_dir: Path):
    artifacts_dir = _artifacts_dir(artifacts_dir)
    ensure_artifacts(artifacts_dir)
    ms = get_model_stack()
    torch = ms["torch"]
    config = load_json(artifacts_dir / "config.json")
    node2id, id2node = load_mappings(artifacts_dir)
    checkpoint = select_checkpoint(artifacts_dir, args.model_path, args.seed)
    device = get_device(torch, args.device)

    (
        node_features,
        edge_features,
        full_data,
        train_data,
        val_data,
        test_data,
        new_node_val_data,
        new_node_test_data,
    ) = ms["get_link_prediction_data"](
        dataset_name=DATASET_NAME,
        val_ratio=float(config["val_ratio"]),
        test_ratio=float(config["test_ratio"]),
        data_dir=str(artifacts_dir),
    )
    neighbor_sampler = ms["get_neighbor_sampler"](
        data=full_data,
        sample_neighbor_strategy=config["sample_neighbor_strategy"],
        time_scaling_factor=float(config.get("time_scaling_factor", 0.0)),
        seed=1,
    )
    dynamic_backbone = ms["DyGFormer"](
        node_raw_features=node_features,
        edge_raw_features=edge_features,
        neighbor_sampler=neighbor_sampler,
        time_feat_dim=int(config["time_feat_dim"]),
        channel_embedding_dim=int(config["channel_embedding_dim"]),
        patch_size=int(config["patch_size"]),
        num_layers=int(config["num_layers"]),
        num_heads=int(config["num_heads"]),
        dropout=float(config["dropout"]),
        max_input_sequence_length=int(config["max_input_sequence_length"]),
        device=str(device),
    )
    link_predictor = ms["MergeLayer"](
        input_dim1=node_features.shape[1],
        input_dim2=node_features.shape[1],
        hidden_dim=node_features.shape[1],
        output_dim=1,
    )
    model = ms["nn"].Sequential(dynamic_backbone, link_predictor).to(device)
    state = torch.load(str(checkpoint), map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()

    return {
        "ms": ms,
        "config": config,
        "node2id": node2id,
        "id2node": id2node,
        "checkpoint": checkpoint,
        "device": device,
        "model": model,
        "neighbor_sampler": neighbor_sampler,
        "data": {
            "full": full_data,
            "train": train_data,
            "val": val_data,
            "test": test_data,
            "ind_val": new_node_val_data,
            "ind_test": new_node_test_data,
        },
        "node_features": node_features,
        "edge_features": edge_features,
        "batch_size": int(args.batch_size or config["batch_size"]),
    }


def print_header(title: str) -> None:
    print(f"\n{'=' * 76}\n{title}\n{'=' * 76}")


def cmd_info(artifacts_dir: Path) -> None:
    ensure_artifacts(artifacts_dir)
    config = load_json(artifacts_dir / "config.json")
    node2id, _ = load_mappings(artifacts_dir)
    checkpoints = list_checkpoints(artifacts_dir / "saved_models")
    print_header("DyGLib / DyGFormer Wiki Talk artifacts")
    print(f"Artifacts: {artifacts_dir}")
    print(f"Nodes: {len(node2id):,}")
    print(f"Model: {config['model_name']} | dataset: {config['dataset_name']}")
    print(f"Checkpoint files: {len(checkpoints)}")
    for checkpoint in checkpoints:
        print(f"  - {checkpoint.name} ({checkpoint.stat().st_size / 1024**2:.2f} MB)")
    for key in (
        "num_events",
        "num_nodes",
        "num_epochs",
        "batch_size",
        "val_ratio",
        "test_ratio",
    ):
        if key in config:
            print(f"{key}: {config[key]}")
    print(f"Example node mapping: {list(node2id.items())[:5]}")


def cmd_metrics(artifacts_dir: Path) -> None:
    print_header("Saved evaluation metrics")
    for name in ("metrics_summary.csv", "metrics_by_seed.csv"):
        path = artifacts_dir / name
        if not path.is_file():
            print(f"Not found: {path}")
            continue
        with path.open("r", encoding="utf-8", newline="") as file:
            rows = list(csv.reader(file))
        for row in rows:
            print("  ".join(row))
        print()


def evaluate_split(context: dict, split: str):
    data = context["data"][split]
    if len(data.src_node_ids) == 0:
        return None

    ms = context["ms"]
    full_data = context["data"]["full"]
    sampler_seed = {"val": 0, "test": 2, "ind_val": 1, "ind_test": 3}[split]
    negative_sampler = ms["NegativeEdgeSampler"](
        src_node_ids=full_data.src_node_ids,
        dst_node_ids=full_data.dst_node_ids,
        seed=sampler_seed,
    )
    loader = ms["get_idx_data_loader"](
        indices_list=list(range(len(data.src_node_ids))),
        batch_size=context["batch_size"],
        shuffle=False,
    )
    losses, metrics = ms["evaluate_model_link_prediction"](
        model_name=MODEL_NAME,
        model=context["model"],
        neighbor_sampler=context["neighbor_sampler"],
        evaluate_idx_data_loader=loader,
        evaluate_neg_edge_sampler=negative_sampler,
        evaluate_data=data,
        loss_func=ms["nn"].BCELoss(),
        num_neighbors=int(context["config"]["num_neighbors"]),
    )
    averaged = {
        name: float(np.mean([metric[name] for metric in metrics]))
        for name in metrics[0]
    }
    return float(np.mean(losses)), averaged


def cmd_evaluate(args: argparse.Namespace, artifacts_dir: Path) -> None:
    context = build_and_load(args, artifacts_dir)
    splits = ["val", "test", "ind_val", "ind_test"] if args.split == "all" else [args.split]
    print_header("DyGLib link prediction evaluation (AP / AUC)")
    print(f"Checkpoint: {context['checkpoint'].name} | device: {context['device']}")
    for split in splits:
        result = evaluate_split(context, split)
        if result is None:
            print(f"{split:10s} | empty split; skipped")
            continue
        loss, metrics = result
        print(
            f"{split:10s} | loss: {loss:.4f} | "
            + " | ".join(f"{name}: {value:.4f}" for name, value in metrics.items())
        )


def parse_user_token(token: str, node2id: Dict[str, int], id2node: Dict[int, str]) -> int:
    token = str(token).strip()
    if token.lstrip("-").isdigit():
        node_id = int(token)
        if node_id in id2node:
            return node_id
        raise ValueError(f"Unknown internal node ID: {node_id}")
    if token in node2id:
        return node2id[token]
    matches = [name for name in node2id if name.casefold() == token.casefold()]
    if len(matches) == 1:
        return node2id[matches[0]]
    if len(matches) > 1:
        raise ValueError(f"Name {token!r} matches multiple nodes.")
    raise ValueError(f"Unknown node: {token!r}")


def get_history_data(context: dict, split: str):
    data = context["data"]
    if split == "train":
        return data["train"]
    if split == "val":
        parts = (data["train"], data["val"])
    else:
        return data["full"]
    Data = context["ms"]["Data"]
    return Data(
        src_node_ids=np.concatenate([part.src_node_ids for part in parts]),
        dst_node_ids=np.concatenate([part.dst_node_ids for part in parts]),
        node_interact_times=np.concatenate([part.node_interact_times for part in parts]),
        edge_ids=np.concatenate([part.edge_ids for part in parts]),
        labels=np.concatenate([part.labels for part in parts]),
    )


def resolve_query_time(value: str, history_data) -> float:
    if value.lower() == "latest":
        if len(history_data.node_interact_times) == 0:
            raise ValueError("Cannot infer query time from an empty history.")
        return float(np.max(history_data.node_interact_times)) + 1.0
    try:
        return float(value)
    except ValueError as error:
        raise ValueError("--time must be 'latest' or a numeric timestamp.") from error


def score_pairs(context: dict, src: int, dsts: Sequence[int], query_time: float):
    torch = context["ms"]["torch"]
    model = context["model"]
    scores = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(dsts), context["batch_size"]):
            batch_dsts = np.asarray(dsts[start : start + context["batch_size"]], dtype=np.int64)
            batch_srcs = np.full(len(batch_dsts), src, dtype=np.int64)
            times = np.full(len(batch_dsts), query_time, dtype=np.float64)
            src_embeddings, dst_embeddings = model[0].compute_src_dst_node_temporal_embeddings(
                src_node_ids=batch_srcs,
                dst_node_ids=batch_dsts,
                node_interact_times=times,
            )
            probabilities = model[1](
                input_1=src_embeddings, input_2=dst_embeddings
            ).squeeze(dim=-1).sigmoid()
            scores.extend(probabilities.cpu().numpy().tolist())
    return np.asarray(scores, dtype=np.float32)


def cmd_predict_pair(args: argparse.Namespace, artifacts_dir: Path) -> None:
    if args.src is None or args.dst is None:
        raise ValueError("predict-pair requires --src and --dst.")
    context = build_and_load(args, artifacts_dir)
    src = parse_user_token(args.src, context["node2id"], context["id2node"])
    dst = parse_user_token(args.dst, context["node2id"], context["id2node"])
    history = get_history_data(context, args.history_split)
    query_time = resolve_query_time(args.time, history)
    probability = float(score_pairs(context, src, [dst], query_time)[0])
    print_header("DyGFormer link prediction")
    print(f"Source: {src} ({context['id2node'][src]})")
    print(f"Destination: {dst} ({context['id2node'][dst]})")
    print(f"Query timestamp: {query_time}")
    print(f"Predicted probability: {probability:.6f}")


def cmd_recommend(args: argparse.Namespace, artifacts_dir: Path) -> None:
    if args.src is None:
        raise ValueError("recommend requires --src.")
    context = build_and_load(args, artifacts_dir)
    src = parse_user_token(args.src, context["node2id"], context["id2node"])
    history = get_history_data(context, args.history_split)
    query_time = resolve_query_time(args.time, history)
    history_mask = history.node_interact_times < query_time
    history_src = history.src_node_ids[history_mask]
    history_dst = history.dst_node_ids[history_mask]
    seen = {
        int(dst)
        for source, dst in zip(history_src, history_dst)
        if int(source) == src
    }
    if args.candidate_pool == "seen":
        candidates = sorted(set(history_src) | set(history_dst))
    else:
        candidates = sorted(context["id2node"])
    candidates = [int(node_id) for node_id in candidates if int(node_id) != src]
    if args.exclude_seen_dst:
        candidates = [node_id for node_id in candidates if node_id not in seen]
    if not candidates:
        raise ValueError("No recommendation candidates remain after filtering.")

    scores = score_pairs(context, src, candidates, query_time)
    order = np.argsort(-scores)[: min(max(args.topk, 1), len(candidates))]
    print_header("Top link predictions")
    print(f"Source: {src} ({context['id2node'][src]})")
    print(f"Query timestamp: {query_time}")
    for rank, index in enumerate(order, 1):
        node_id = candidates[int(index)]
        print(f"{rank:>3}. {node_id:>7} | {scores[index]:.6f} | {context['id2node'][node_id]}")


def cmd_stream_test(args: argparse.Namespace, artifacts_dir: Path) -> None:
    context = build_and_load(args, artifacts_dir)
    test_data = context["data"]["test"]
    if len(test_data.src_node_ids) == 0:
        raise ValueError("The test split is empty.")
    count = min(max(args.max_events, 0), len(test_data.src_node_ids))
    all_nodes = np.asarray(sorted(context["id2node"]), dtype=np.int64)
    rng = np.random.default_rng(2026)
    negative_dsts = rng.choice(all_nodes, size=count)
    positive_scores = []
    negative_scores = []
    for i in range(count):
        src = int(test_data.src_node_ids[i])
        timestamp = float(test_data.node_interact_times[i])
        positive_scores.append(score_pairs(context, src, [int(test_data.dst_node_ids[i])], timestamp)[0])
        negative_scores.append(score_pairs(context, src, [int(negative_dsts[i])], timestamp)[0])
    print_header("Sequential test examples (DyGLib temporal neighborhoods)")
    print(f"{'row':>4} {'timestamp':>14} {'src -> dst':>20} {'P(positive)':>14} {'P(negative)':>14}")
    for i in range(count):
        src = int(test_data.src_node_ids[i])
        dst = int(test_data.dst_node_ids[i])
        print(
            f"{i:4d} {test_data.node_interact_times[i]:14.1f} "
            f"{src:7d} -> {dst:<7d} {positive_scores[i]:14.6f} {negative_scores[i]:14.6f}"
        )


def cmd_save_model(args: argparse.Namespace, artifacts_dir: Path) -> None:
    source = select_checkpoint(artifacts_dir, args.model_path, args.seed)
    output_dir = args.out_dir.expanduser().resolve() if args.out_dir else artifacts_dir / "saved_models"
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = args.out_name or source.name
    if not filename.endswith(".pth"):
        filename += ".pth"
    destination = output_dir / filename
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
    print(f"DyGLib checkpoint saved: {destination}")


def cmd_list_checkpoints(artifacts_dir: Path) -> None:
    checkpoints = list_checkpoints(artifacts_dir / "saved_models")
    print_header("DyGLib checkpoints")
    if not checkpoints:
        print("No .pth checkpoint found.")
        return
    for checkpoint in checkpoints:
        print(f"{checkpoint} ({checkpoint.stat().st_size / 1024**2:.2f} MB)")


def main() -> int:
    args = parse_args()
    artifacts_dir = resolve_artifacts_dir(args)
    try:
        if args.command == "info":
            cmd_info(artifacts_dir)
        elif args.command == "metrics":
            cmd_metrics(artifacts_dir)
        elif args.command == "list-checkpoints":
            cmd_list_checkpoints(artifacts_dir)
        elif args.command == "evaluate":
            cmd_evaluate(args, artifacts_dir)
        elif args.command == "predict-pair":
            cmd_predict_pair(args, artifacts_dir)
        elif args.command == "recommend":
            cmd_recommend(args, artifacts_dir)
        elif args.command == "stream-test":
            cmd_stream_test(args, artifacts_dir)
        elif args.command == "save-model":
            cmd_save_model(args, artifacts_dir)
        else:
            cmd_info(artifacts_dir)
            cmd_metrics(artifacts_dir)
            cmd_list_checkpoints(artifacts_dir)
            cmd_evaluate(args, artifacts_dir)
    except (FileNotFoundError, RuntimeError, ValueError, KeyError) as error:
        print(f"[ERROR] {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
