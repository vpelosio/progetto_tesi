"""Benchmark runner for STL2, STL[1,2], and Improved STL.

Examples:
  # STL2 tuned vs default
  python run_benchmark.py --candidate stl2 --params logs/optimization_stl2/best_stl2_params.json

  # STL[1,2] tuned vs STL2 default
  python run_benchmark.py --candidate stl12 --params logs/optimization_stl12/best_stl12_params.json

  # Improved STL tuned (json) vs STL2 default
  python run_benchmark.py --candidate improved_stl --params logs/optimization_improved_stl/best_improved_stl_params.json
"""
import argparse
import os
import tempfile
from datetime import datetime, timezone
import libsumo
from episode_bank import ensure_episode_bank, load_json, save_json, BENCHMARK_START_SEEDS, check_disjoint_from_optimisation
from algo_registry import build_stl2_spec, build_stl12_spec, build_improved_stl_spec
from experiment_common import (
    evaluate_episodes,
    improvement_pct,
    summarize_results,
    print_summary_compare,
    print_type_statistics_compare,
    print_episode_breakdown_compare,
)


def _load_params(path):
    payload = load_json(path)
    if isinstance(payload, dict) and "params" in payload and isinstance(payload["params"], dict):
        return {k: float(v) for k, v in payload["params"].items()}
    return {k: float(v) for k, v in payload.items()} if isinstance(payload, dict) else {}


def _save_episode_results(log_root, bank, spec, tuned_params, baseline_results, candidate_results):
    episodes = []
    # evaluate_episodes checks the results against bank.all_episodes for each controller.
    for base, cand in zip(baseline_results, candidate_results, strict=True):
        episode = base["episode"]
        scenario, requested = bank.metadata[episode]
        episodes.append({
            "episode": episode,
            "scenario": scenario,
            "vehicles_requested": requested,
            "baseline": {k: v for k, v in base.items() if k != "episode"},
            "candidate": {k: v for k, v in cand.items() if k != "episode"},
            "co2_avg_gain_pct": improvement_pct(base["co2_avg"], cand["co2_avg"]),
        })

    report = {
        "sumo_version": libsumo.getVersion()[1],
        "baseline": {"controller": "stl2", "params": spec.baseline_module_defaults},
        "candidate": {"controller": spec.name, "params": {**spec.candidate_module_defaults, **tuned_params}},
        "bank_config": bank.bank_config,
        "episodes": episodes,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = os.path.join(log_root, f"episode_results_{stamp}_{os.getpid()}.json")
    with tempfile.TemporaryDirectory(dir=log_root) as staging:
        temporary_path = os.path.join(staging, "episodes.json")
        save_json(temporary_path, report)
        os.replace(temporary_path, path)
    return path


def main():
    parser = argparse.ArgumentParser(description="Unified benchmark on a deterministic 5xN episode bank.")
    parser.add_argument("--candidate", choices=["stl2", "stl12", "improved_stl"], required=True)
    parser.add_argument("--params", required=True, help="JSON with tuned params (best_*.json)")
    parser.add_argument("--episodes-per-type", type=int, default=100)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--print-breakdown", action="store_true")
    args = parser.parse_args()
    
    tuned_params = _load_params(args.params)

    if args.candidate == "improved_stl":
        from algo_registry import IMPROVED_STL_RANGES

        expected = set(IMPROVED_STL_RANGES)
        actual = set(tuned_params)

        missing = expected - actual
        unexpected = actual - expected

        if missing:
            raise ValueError(
                f"Missing Improved STL parameters: {sorted(missing)}"
            )

        if unexpected:
            raise ValueError(
                f"Unexpected Improved STL parameters: {sorted(unexpected)}"
            )

        print(f"Improved STL: all {len(expected)} parameters loaded")

    if args.candidate == "stl2":
        spec = build_stl2_spec()
        candidate_label = "STL2 Tuned"
        log_root = os.path.join("logs", "benchmark_stl2_tuned")
    elif args.candidate == "stl12":
        spec = build_stl12_spec()
        candidate_label = "STL [1,2] Tuned"
        log_root = os.path.join("logs", "benchmark_stl12_tuned")
    else:
        spec = build_improved_stl_spec()
        candidate_label = "Improved STL (JSON)"
        log_root = os.path.join("logs", "benchmark_improved_stl_tuned")

    os.makedirs(log_root, exist_ok=True)

    bank_path = os.path.join(log_root, f"episode_bank_{args.episodes_per_type}x5.json")
    bank = ensure_episode_bank(bank_path, episodes_per_type=args.episodes_per_type, start_seeds=BENCHMARK_START_SEEDS)
    check_disjoint_from_optimisation(bank)
    episodes = bank.all_episodes
    metadata = bank.metadata

    print(f"Using {args.episodes_per_type} episodes per scenario ({len(episodes)} total).")
    print(f"Candidate: {args.candidate}")
    print(f"Params loaded from: {args.params}")

    baseline_results = evaluate_episodes(
        episodes=episodes,
        metadata=metadata,
        label="baseline",
        controller=spec.baseline,
        default_params=spec.baseline_module_defaults,
        params=None,
        log_dir=os.path.join(log_root, "baseline"),
        n_jobs=args.n_jobs,
    )

    candidate_results = evaluate_episodes(
        episodes=episodes,
        metadata=metadata,
        label="candidate",
        controller=spec.candidate,
        default_params=spec.candidate_module_defaults,
        params=tuned_params,
        log_dir=os.path.join(log_root, "candidate"),
        n_jobs=args.n_jobs,
    )

    results_path = _save_episode_results(log_root, bank, spec, tuned_params, baseline_results, candidate_results)
    print(f"Per-episode results saved to: {results_path}")

    base_summary = summarize_results(baseline_results)
    cand_summary = summarize_results(candidate_results)

    print_summary_compare(base_summary, cand_summary, candidate_label)
    print_type_statistics_compare(baseline_results, candidate_results, metadata, candidate_label + " (g/v)")
    if args.print_breakdown:
        print_episode_breakdown_compare(baseline_results, candidate_results, metadata, candidate_label + " (g/v)")


if __name__ == "__main__":
    main()
