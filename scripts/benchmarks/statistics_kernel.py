from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


PRIMARY_METRICS = [
    "full_x_mse_ratio",
    "full_y_mse_ratio",
    "last5_x_mse_ratio",
    "last5_y_mse_ratio",
    "tip_x_mse_ratio",
    "tip_y_mse_ratio",
]
SCORE_METRICS = ["X_response_score", "Y_response_score", "XY_response_score"]
ALL_METRICS = PRIMARY_METRICS + SCORE_METRICS
FULL_MODEL = "physics_core_full"


def add_response_scores(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["X_response_score"] = (
        0.4 * result["full_x_mse_ratio"]
        + 0.4 * result["last5_x_mse_ratio"]
        + 0.2 * result["tip_x_mse_ratio"]
    )
    result["Y_response_score"] = (
        0.4 * result["full_y_mse_ratio"]
        + 0.4 * result["last5_y_mse_ratio"]
        + 0.2 * result["tip_y_mse_ratio"]
    )
    result["XY_response_score"] = (
        0.6 * result["X_response_score"] + 0.4 * result["Y_response_score"]
    )
    return result


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ordered = p_values[order]
    adjusted_ordered = np.maximum.accumulate(
        (len(ordered) - np.arange(len(ordered))) * ordered
    )
    adjusted_ordered = np.clip(adjusted_ordered, 0.0, 1.0)
    adjusted = np.empty_like(adjusted_ordered)
    adjusted[order] = adjusted_ordered
    return adjusted


def matched_rank_biserial(differences: np.ndarray) -> float:
    differences = np.asarray(differences, dtype=float)
    nonzero = differences[differences != 0.0]
    if nonzero.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0.0].sum())
    negative = float(ranks[nonzero < 0.0].sum())
    return (positive - negative) / (positive + negative)


def hierarchical_bootstrap_ci(
    paired_differences: np.ndarray,
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    differences = np.asarray(paired_differences, dtype=float)
    n_seeds, n_cases = differences.shape
    samples = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        seed_index = rng.integers(0, n_seeds, size=n_seeds)
        case_index = rng.integers(0, n_cases, size=n_cases)
        samples[index] = differences[np.ix_(seed_index, case_index)].mean()
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def filter_formal_cases(
    metrics: pd.DataFrame, formal_case_names: list[str]
) -> pd.DataFrame:
    if len(formal_case_names) != len(set(formal_case_names)):
        raise ValueError("Formal case list contains duplicate case names")
    available = set(metrics["case_name"].astype(str))
    missing = [name for name in formal_case_names if name not in available]
    if missing:
        raise ValueError(f"Formal cases missing from metrics: {missing}")
    return (
        metrics.set_index("case_name", drop=False)
        .loc[formal_case_names]
        .reset_index(drop=True)
    )


def load_formal_case_names(snapshot: Path) -> list[str]:
    path = snapshot / "00_test_split" / "test_case_paths_lines.txt"
    names = [
        Path(line.strip()).parent.name
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(names) != 29:
        raise ValueError(f"Expected 29 formal test cases in {path}, found {len(names)}")
    return names

def load_registered_metrics(snapshot: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    registry = pd.read_csv(snapshot / "EXPERIMENT_REGISTRY.csv")
    formal_case_names = load_formal_case_names(snapshot)
    frames: list[pd.DataFrame] = []
    for row in registry.itertuples(index=False):
        metrics_path = Path(row.case_metrics)
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing case metrics: {metrics_path}")
        metrics = pd.read_csv(metrics_path)
        if len(metrics) != 31:
            raise ValueError(
                f"Expected 31-case evaluation superset in {metrics_path}, "
                f"found {len(metrics)}"
            )
        metrics = filter_formal_cases(metrics, formal_case_names)
        missing = [column for column in PRIMARY_METRICS if column not in metrics]
        if missing:
            raise ValueError(f"Missing columns in {metrics_path}: {missing}")
        metrics = metrics[["case_name", "case_path", *PRIMARY_METRICS]].copy()
        for column in PRIMARY_METRICS:
            metrics[column] = pd.to_numeric(metrics[column], errors="raise")
        metrics.insert(0, "seed", int(row.seed))
        metrics.insert(0, "model", row.model)
        frames.append(add_response_scores(metrics))
    combined = pd.concat(frames, ignore_index=True)
    expected_rows = len(registry) * len(formal_case_names)
    if len(combined) != expected_rows:
        raise ValueError(f"Expected {expected_rows} combined rows, found {len(combined)}")
    return registry, combined


def build_run_and_model_summaries(
    registry: pd.DataFrame, combined: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    run_means = (
        combined.groupby(["model", "seed"], as_index=False)[ALL_METRICS]
        .mean()
        .merge(
            registry[["model", "seed", "best_epoch", "best_score"]],
            on=["model", "seed"],
            how="left",
            validate="one_to_one",
        )
    )
    tidy_rows: list[dict[str, float | int | str]] = []
    for model, group in run_means.groupby("model", sort=True):
        for metric in ALL_METRICS:
            values = group[metric].to_numpy(dtype=float)
            tidy_rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "seed_count": len(values),
                    "mean": values.mean(),
                    "std": values.std(ddof=1),
                    "min": values.min(),
                    "max": values.max(),
                }
            )
    tidy = pd.DataFrame(tidy_rows)
    wide = tidy.pivot(index="model", columns="metric", values=["mean", "std"])
    wide.columns = [f"{metric}_{stat}" for stat, metric in wide.columns]
    wide = wide.reset_index()
    return run_means, tidy, wide


def build_paired_tests(
    combined: pd.DataFrame, *, n_bootstrap: int, random_seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    case_seed_means = (
        combined.groupby(["model", "case_name"], as_index=False)[ALL_METRICS].mean()
    )
    comparators = sorted(set(combined["model"]) - {FULL_MODEL})
    records: list[dict[str, float | int | str]] = []
    rng = np.random.default_rng(random_seed)

    for metric in ALL_METRICS:

        full_seed_case = (
            combined.loc[combined["model"] == FULL_MODEL]
            .pivot(index="seed", columns="case_name", values=metric)
            .sort_index(axis=0)
            .sort_index(axis=1)
        )
        full_case = (
            case_seed_means.loc[case_seed_means["model"] == FULL_MODEL]
            .set_index("case_name")[metric]
            .sort_index()
        )
        for comparator in comparators:
            comparator_seed_case = (
                combined.loc[combined["model"] == comparator]
                .pivot(index="seed", columns="case_name", values=metric)
                .reindex(index=full_seed_case.index, columns=full_seed_case.columns)
            )
            if comparator_seed_case.isna().any().any():
                raise ValueError(f"Unpaired seed/case values for {comparator} and {metric}")
            comparator_case = (
                case_seed_means.loc[case_seed_means["model"] == comparator]
                .set_index("case_name")[metric]
                .reindex(full_case.index)
            )
            differences = comparator_case.to_numpy() - full_case.to_numpy()
            if np.allclose(differences, 0.0):
                statistic, p_value = 0.0, 1.0
            else:
                test = wilcoxon(differences, zero_method="wilcox", alternative="two-sided")
                statistic, p_value = float(test.statistic), float(test.pvalue)
            seed_case_differences = (
                comparator_seed_case.to_numpy(dtype=float)
                - full_seed_case.to_numpy(dtype=float)
            )
            ci_low, ci_high = hierarchical_bootstrap_ci(
                seed_case_differences, n_bootstrap=n_bootstrap, rng=rng
            )
            full_mean = float(full_seed_case.to_numpy(dtype=float).mean())
            comparator_mean = float(comparator_seed_case.to_numpy(dtype=float).mean())
            records.append(
                {
                    "metric": metric,
                    "comparator": comparator,
                    "n_seeds": seed_case_differences.shape[0],
                    "n_cases": seed_case_differences.shape[1],
                    "full_mean": full_mean,
                    "comparator_mean": comparator_mean,
                    "full_improvement_percent": (
                        100.0 * (comparator_mean - full_mean) / comparator_mean
                    ),
                    "mean_difference_comparator_minus_full": float(
                        seed_case_differences.mean()
                    ),
                    "bootstrap_95ci_low": ci_low,
                    "bootstrap_95ci_high": ci_high,
                    "median_case_difference": float(np.median(differences)),
                    "wilcoxon_statistic": statistic,
                    "p_value": p_value,
                    "rank_biserial_full_better_positive": matched_rank_biserial(
                        differences
                    ),
                    "full_case_wins": int(np.sum(differences > 0.0)),
                    "ties": int(np.sum(differences == 0.0)),
                    "full_case_losses": int(np.sum(differences < 0.0)),
                }
            )

    tests = pd.DataFrame(records)
    tests["p_holm_within_metric"] = np.nan
    for _, indices in tests.groupby("metric").groups.items():
        tests.loc[indices, "p_holm_within_metric"] = holm_adjust(
            tests.loc[indices, "p_value"].to_numpy()
        )
    tests["significant_holm_0p05"] = tests["p_holm_within_metric"] < 0.05
    return case_seed_means, tests


def write_summary_markdown(model_summary: pd.DataFrame, output_path: Path) -> None:
    xy = model_summary.loc[model_summary["metric"] == "XY_response_score"].copy()
    xy = xy.sort_values("mean")
    lines = [
        "# Multiseed Test Summary",
        "",
        "All values use the same 29 held-out formal metric cases and three seeds.",
        "Lower response scores are better.",
        "",
        "| Model | XY mean | XY sample SD |",
        "|---|---:|---:|",
    ]
    for row in xy.itertuples(index=False):
        lines.append(f"| {row.model} | {row.mean:.6f} | {row.std:.6f} |")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--random-seed", type=int, default=20260728)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    snapshot = args.snapshot.resolve()
    table_dir = snapshot / "02_final_tables"
    stats_dir = snapshot / "03_statistical_tests"
    table_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    registry, combined = load_registered_metrics(snapshot)
    run_means, model_summary, model_wide = build_run_and_model_summaries(
        registry, combined
    )
    case_seed_means, paired_tests = build_paired_tests(
        combined,
        n_bootstrap=args.n_bootstrap,
        random_seed=args.random_seed,
    )

    combined.to_csv(table_dir / "multiseed_case_metrics_long.csv", index=False)
    run_means.to_csv(table_dir / "multiseed_run_mean_metrics.csv", index=False)
    model_summary.to_csv(
        table_dir / "multiseed_model_metric_mean_std_tidy.csv", index=False
    )
    model_wide.to_csv(
        table_dir / "multiseed_model_metric_mean_std_wide.csv", index=False
    )
    case_seed_means.to_csv(
        table_dir / "multiseed_case_mean_across_seeds.csv", index=False
    )
    paired_tests.to_csv(
        stats_dir / "full_vs_alternatives_paired_tests.csv", index=False
    )
    write_summary_markdown(
        model_summary, table_dir / "README_multiseed_test_summary.md"
    )
    print(f"runs={len(run_means)} models={model_summary['model'].nunique()}")
    print(f"case_rows={len(combined)} paired_tests={len(paired_tests)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


