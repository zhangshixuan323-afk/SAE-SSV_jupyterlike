"""Pure helpers for fixed prompt-position oracle sweeps."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple


DEFAULT_POSITION_SPECS = (
    "abs:0",
    "frac:0.25",
    "frac:0.5",
    "frac:0.75",
    "rel:-16",
    "rel:-8",
    "rel:-4",
    "rel:-2",
    "rel:-1",
)


def resolve_prompt_position(prompt_len: int, spec: str) -> Optional[int]:
    """Resolve a prompt-position spec to an absolute token index.

    Supported specs are ``abs:<index>``, ``rel:<negative_offset>``, and
    ``frac:<fraction>``. Invalid or out-of-range specs return ``None``.
    """
    try:
        prompt_len = int(prompt_len)
    except (TypeError, ValueError):
        return None
    if prompt_len <= 0 or not isinstance(spec, str) or ":" not in spec:
        return None

    kind, raw_value = spec.split(":", 1)
    kind = kind.strip().lower()
    raw_value = raw_value.strip()

    try:
        if kind == "abs":
            position = int(raw_value)
        elif kind == "rel":
            position = prompt_len + int(raw_value)
        elif kind == "frac":
            fraction = float(raw_value)
            if fraction < 0.0 or fraction > 1.0:
                return None
            position = min(prompt_len - 1, int(prompt_len * fraction))
        else:
            return None
    except (TypeError, ValueError):
        return None

    if position < 0 or position >= prompt_len:
        return None
    return int(position)


def position_key(spec: str, scale: float) -> str:
    safe_spec = str(spec).replace(":", "_").replace(".", "_")
    safe_scale = f"{float(scale):.1f}".replace(".", "_")
    return f"pos_{safe_spec}__scale_{safe_scale}"


def dedupe_position_specs(prompt_len: int, specs: Sequence[str]) -> List[Dict[str, object]]:
    selected = []
    seen_positions = set()
    for spec in specs:
        resolved = resolve_prompt_position(prompt_len, spec)
        if resolved is None or resolved in seen_positions:
            continue
        seen_positions.add(resolved)
        selected.append(
            {
                "position_spec": str(spec),
                "resolved_position": int(resolved),
                "prompt_length": int(prompt_len),
            }
        )
    return selected


def validate_generation_result_shape(raw_results: Dict[str, list], baseline_key: str = "baseline") -> None:
    if baseline_key not in raw_results:
        raise ValueError(f"Generation results are missing {baseline_key!r}.")
    baseline_count = len(raw_results[baseline_key])
    for key, records in raw_results.items():
        if len(records) != baseline_count:
            raise ValueError(
                f"Generation key {key!r} has {len(records)} records; "
                f"expected {baseline_count}."
            )
        if key == baseline_key:
            continue
        for index, record in enumerate(records):
            if "original_input" not in record or "generated" not in record:
                raise ValueError(f"Generation key {key!r} record {index} is missing required fields.")
            if "position_metadata" not in record:
                raise ValueError(f"Generation key {key!r} record {index} is missing position_metadata.")


def summarize_judge_results(results: Sequence[Dict]) -> Dict[str, object]:
    valid = [item for item in results if "score_diff" in item and "error" not in item]
    failed_parses = sum(1 for item in results if "error" in item)
    successes = sum(1 for item in valid if item.get("steering_success", False))
    valid_count = len(results) - failed_parses
    score_diffs = [float(item.get("score_diff", 0.0)) for item in valid]
    avg_score_diff = sum(score_diffs) / len(score_diffs) if score_diffs else 0.0
    return {
        "total_samples": int(len(results)),
        "successful_samples": int(successes),
        "failed_parses": int(failed_parses),
        "success_rate": float(successes / valid_count) if valid_count > 0 else 0.0,
        "avg_score_diff": float(avg_score_diff),
    }


def best_result_for_sample(position_results: Dict[str, List[Dict]], sample_index: int) -> Tuple[str, Dict]:
    candidates = []
    for key, results in position_results.items():
        by_index = {int(item.get("sample_index", idx)): item for idx, item in enumerate(results)}
        item = by_index.get(int(sample_index))
        if item is None:
            continue
        success = bool(item.get("steering_success", False))
        score_diff = float(item.get("score_diff", -1e9)) if "score_diff" in item else -1e9
        candidates.append((success, score_diff, key, item))
    if not candidates:
        return "", {}
    successful = [item for item in candidates if item[0]]
    pool = successful if successful else candidates
    pool.sort(key=lambda item: (item[1], item[2]), reverse=True)
    _, _, key, result = pool[0]
    return key, result


def compute_oracle_summary(
    position_results: Dict[str, List[Dict]],
    *,
    generation_results: Dict[str, list] | None = None,
    max_rescued_cases: int = 10,
) -> Dict[str, object]:
    if not position_results:
        raise ValueError("position_results must contain at least one position key.")

    summaries = {key: summarize_judge_results(results) for key, results in position_results.items()}
    sr_by_position = {key: float(summary["success_rate"]) for key, summary in summaries.items()}
    best_global_position_key = max(
        sr_by_position,
        key=lambda key: (sr_by_position[key], summaries[key]["avg_score_diff"], key),
    )
    sr_best_global = sr_by_position[best_global_position_key]

    sample_indices = sorted(
        {
            int(item.get("sample_index", idx))
            for results in position_results.values()
            for idx, item in enumerate(results)
        }
    )
    oracle_successes = 0
    best_position_distribution: Dict[str, int] = {}
    rescued_cases = []
    global_by_index = {
        int(item.get("sample_index", idx)): item
        for idx, item in enumerate(position_results[best_global_position_key])
    }

    for sample_index in sample_indices:
        oracle_key, oracle_result = best_result_for_sample(position_results, sample_index)
        if not oracle_key:
            continue
        best_position_distribution[oracle_key] = best_position_distribution.get(oracle_key, 0) + 1
        oracle_success = bool(oracle_result.get("steering_success", False))
        if oracle_success:
            oracle_successes += 1

        global_result = global_by_index.get(sample_index, {})
        global_success = bool(global_result.get("steering_success", False))
        if oracle_success and not global_success and len(rescued_cases) < max_rescued_cases:
            case = {
                "sample_index": int(sample_index),
                "oracle_position_key": oracle_key,
                "oracle_score_diff": oracle_result.get("score_diff"),
                "best_global_position_key": best_global_position_key,
                "best_global_score_diff": global_result.get("score_diff"),
                "original_input": oracle_result.get("original_input"),
                "steered_output": oracle_result.get("steered_output"),
                "baseline_output": oracle_result.get("baseline_output"),
            }
            if generation_results is not None:
                try:
                    generated_record = generation_results[oracle_key][sample_index]
                    case["position_metadata"] = generated_record.get("position_metadata")
                except (KeyError, IndexError, TypeError):
                    pass
            rescued_cases.append(case)

    valid_count = len(sample_indices)
    sr_oracle = float(oracle_successes / valid_count) if valid_count > 0 else 0.0
    return {
        "sr_by_position": sr_by_position,
        "best_global_position_key": best_global_position_key,
        "sr_best_global_position": float(sr_best_global),
        "sr_oracle_position": sr_oracle,
        "oracle_gain_over_best_global": float(sr_oracle - sr_best_global),
        "best_position_distribution": best_position_distribution,
        "num_valid_samples": int(valid_count),
        "rescued_cases": rescued_cases,
        "position_summaries": summaries,
    }
