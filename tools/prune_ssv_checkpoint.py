#!/usr/bin/env python3
"""Create a lower-d SSV checkpoint from a saved separability sweep.

This is a no-retraining shortcut: it keeps the top-d Stage 1 dimensions that
reach a requested fraction of the best separability, then zeros every other
coordinate in the saved SSV vectors.
"""

import argparse
import json
import os
from typing import Any

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prune an SSV checkpoint to the smallest d near best separation."
    )
    parser.add_argument(
        "--checkpoint",
        default="runs/scaleprobe_gpu1_sentiment_baseline/probe_results/sentiment_ssv_results.pt",
        help="Source *_ssv_results.pt checkpoint.",
    )
    parser.add_argument(
        "--stage1-dir",
        default="runs/tokenlevel_fullparams_gen10_gpu6/probe_results",
        help="Directory containing separability_sweep.json, selected_indices.npy, and stage1_probe_rank_order.npy.",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.99,
        help="Keep the smallest d with separation >= fraction * best separation.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output checkpoint path. Defaults to *_pruned_d<d>_frac<percent>.pt beside the source checkpoint.",
    )
    return parser.parse_args()


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def choose_d_from_sweep(sweep_payload: dict[str, Any], fraction: float) -> dict[str, Any]:
    best = sweep_payload["best"]
    best_sep = float(best["separation"])
    threshold = best_sep * float(fraction)
    selected = None
    for item in sweep_payload["sweep"]:
        if float(item["separation"]) >= threshold:
            selected = dict(item)
            break
    if selected is None:
        selected = dict(best)

    selected.update(
        {
            "selection_method": "best_fraction_smallest_d_checkpoint_prune",
            "selection_fraction": float(fraction),
            "selection_threshold": float(threshold),
            "global_best_d": int(best["d"]),
            "global_best_separation": best_sep,
            "global_best_class0_mean": float(best["class0_mean"]),
            "global_best_class1_mean": float(best["class1_mean"]),
        }
    )
    return selected


def prune_vector(value: Any, keep_dims: np.ndarray) -> Any:
    if isinstance(value, torch.Tensor):
        pruned = torch.zeros_like(value)
        pruned[torch.as_tensor(keep_dims, dtype=torch.long, device=value.device)] = value[
            torch.as_tensor(keep_dims, dtype=torch.long, device=value.device)
        ]
        return pruned

    array = np.asarray(value)
    if array.ndim != 1 or array.size <= int(keep_dims.max(initial=0)):
        return value

    pruned = np.zeros_like(array)
    pruned[keep_dims] = array[keep_dims]
    return pruned


def default_output_path(checkpoint: str, selected_d: int, fraction: float) -> str:
    root, ext = os.path.splitext(checkpoint)
    frac_tag = str(fraction).replace(".", "_")
    return f"{root}_pruned_d{selected_d}_frac{frac_tag}{ext or '.pt'}"


def main() -> None:
    args = parse_args()
    fraction = min(1.0, max(0.0, float(args.fraction)))

    sweep_path = os.path.join(args.stage1_dir, "separability_sweep.json")
    selected_indices_path = os.path.join(args.stage1_dir, "selected_indices.npy")
    rank_order_path = os.path.join(args.stage1_dir, "stage1_probe_rank_order.npy")

    sweep_payload = load_json(sweep_path)
    selected = choose_d_from_sweep(sweep_payload, fraction)
    selected_d = int(selected["d"])

    selected_indices = np.load(selected_indices_path).astype(np.int64)
    rank_order = np.load(rank_order_path).astype(np.int64)
    keep_dims = selected_indices[rank_order[:selected_d]].astype(np.int64)

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(payload).__name__}")

    for key in ("ssv", "unnormalized_ssv", "initial_ssv"):
        if key in payload and payload[key] is not None:
            payload[key] = prune_vector(payload[key], keep_dims)

    payload["important_dims"] = keep_dims
    payload["d_steer"] = selected_d
    payload["selected_dim_count"] = selected_d
    payload["best_separation"] = selected
    payload["dsteer_selection_method"] = selected["selection_method"]
    payload["dsteer_selection_fraction"] = fraction
    payload["pruned_from_checkpoint"] = os.path.abspath(args.checkpoint)
    payload["pruned_stage1_dir"] = os.path.abspath(args.stage1_dir)

    output_path = args.output or default_output_path(args.checkpoint, selected_d, fraction)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    torch.save(payload, output_path)

    summary_path = os.path.splitext(output_path)[0] + "_summary.json"
    save_json(
        summary_path,
        {
            "source_checkpoint": os.path.abspath(args.checkpoint),
            "output_checkpoint": os.path.abspath(output_path),
            "stage1_dir": os.path.abspath(args.stage1_dir),
            "fraction": fraction,
            "selected_d": selected_d,
            "selected": selected,
            "keep_dims": [int(dim) for dim in keep_dims.tolist()],
        },
    )

    print(f"Best d: {int(sweep_payload['best']['d'])}")
    print(f"Best separation: {float(sweep_payload['best']['separation']):.9f}")
    print(f"Fraction threshold: {float(selected['selection_threshold']):.9f}")
    print(f"Selected d: {selected_d}")
    print(f"Selected separation: {float(selected['separation']):.9f}")
    print(f"Saved pruned checkpoint: {output_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
