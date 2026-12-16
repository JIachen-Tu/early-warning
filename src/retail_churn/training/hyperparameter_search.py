"""Repeat the hyperparameter search on the expanded cohort with the primary grid."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from retail_churn.data.expanded_cohort import DEFAULT_EXPANDED_INPUTS, read_expanded_dataset
from retail_churn.evaluation.primary_test import evaluate_frozen_primary
from retail_churn.training.primary_final_validation import (
    FinalValidationRun,
    read_locked_selection,
    run_final_validation,
)
from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.training.primary_screening import (
    read_primary_validation,
    run_primary_screening,
)
from retail_churn.training.primary_selection import (
    select_primary_configurations,
    write_primary_selection,
)
from retail_churn.training.primary_validation_lock import (
    FROZEN_VALIDATION_FILENAME,
    freeze_validation_runs,
)
from retail_churn.utils.paths import PROJECT_ROOT

DEFAULT_SEARCH_OUTPUT = PROJECT_ROOT / "outputs/experiments/robustness/expanded_cohort_search"
DEFAULT_LOCKED_OUTPUT = PROJECT_ROOT / "outputs/experiments/robustness/expanded_cohort_six_models"
DEFAULT_SEARCH_TABLE = PROJECT_ROOT / "reports/tables/expanded_cohort_hyperparameter_search.csv"
SELECTION_FILENAME = "searched_selection.yaml"
SCORES_FILENAME = "screening_scores.yaml"
FIT_KEYS = ["model", "warning_gap_days"]


def expanded_search_protocol(
    primary: PrimaryProtocol, inputs_root: Path = DEFAULT_EXPANDED_INPUTS
) -> PrimaryProtocol:
    """Use the complete primary candidate grid on the expanded-cohort split."""
    _, receipt = read_expanded_dataset(primary, inputs_root)
    counts = receipt["split_counts_per_gap"]
    if set(counts) != set(primary.splits) or any(
        counts[split]["weeks"] != expected["weeks"] for split, expected in primary.splits.items()
    ):
        raise ValueError("Expanded cohort must retain the primary target weeks.")
    return replace(
        primary,
        data_config=inputs_root / "data.yaml",
        data_config_hash=receipt["data_config_sha256"],
        splits=counts,
    )


def screening_scores(
    protocol: PrimaryProtocol, output_root: Path
) -> dict[str, Any]:
    """Collect the validation AP of every screened candidate and gap."""
    scores: dict[str, Any] = {}
    for job in protocol.screening_runs():
        _, metrics = read_primary_validation(
            output_root / job.relative_path,
            protocol,
            model=job.model,
            gap=job.gap,
            fitted_seed=job.seed,
        )
        model = scores.setdefault(job.model, {})
        candidate = model.setdefault(
            job.candidate, {"model_config": job.model_config, "validation_average_precision_by_gap": {}}
        )
        candidate["validation_average_precision_by_gap"][int(job.gap)] = float(
            metrics["average_precision"]
        )
    for model in scores.values():
        for candidate in model.values():
            values = list(candidate["validation_average_precision_by_gap"].values())
            candidate["mean_validation_average_precision"] = sum(values) / len(values)
    return scores


def write_screening_scores(protocol: PrimaryProtocol, output_root: Path) -> Path:
    """Save the complete validation grid as one YAML file."""
    import yaml

    scores = screening_scores(protocol, output_root)
    path = output_root / SCORES_FILENAME
    path.write_text(yaml.safe_dump(scores, sort_keys=False), encoding="utf-8")
    return path


def locked_candidate(protocol: PrimaryProtocol, model: str, model_config: dict[str, Any]) -> int:
    """Return the grid position of a locked configuration, counting from one."""
    matches = [
        index
        for index, candidate in enumerate(protocol.model_candidates[model], start=1)
        if candidate == model_config
    ]
    if len(matches) != 1:
        raise ValueError(f"The locked {model} configuration is not one grid candidate.")
    return matches[0]


def searched_protocol(
    search: PrimaryProtocol, selection: dict[str, Any], models: list[str]
) -> PrimaryProtocol:
    """Keep the searched winner of each listed model and drop every other model."""
    return replace(
        search,
        model_candidates={model: [selection["models"][model]["model_config"]] for model in models},
    )


def refit_runs(protocol: PrimaryProtocol) -> list[FinalValidationRun]:
    """Fit every reporting seed of each model, including the screening seed.

    The screening fits record the full-grid protocol, so the winners are fitted again
    under the locked protocol instead of being reused.
    """
    return [
        FinalValidationRun(model, gap, seed, configs[0])
        for model, configs in protocol.model_candidates.items()
        for gap in protocol.gaps
        for seed in protocol.seeds
        if model != "logistic_regression" or seed == protocol.screening_seed
    ]


def freeze_searched(
    protocol: PrimaryProtocol, output_root: Path, *, device: str = "auto"
) -> Path:
    """Freeze the refitted models after replaying each checkpoint on validation."""
    jobs = refit_runs(protocol)
    return freeze_validation_runs(
        protocol,
        output_root,
        validation_paths={(job.model, job.gap, job.seed): job.relative_path for job in jobs},
        model_configs={name: configs[0] for name, configs in protocol.model_candidates.items()},
        device=device,
    )


def _test_ap(test_dir: Path, models: list[str]) -> pd.Series:
    """Return mean test AP by model and gap for physical fits of the listed models."""
    scores = pd.read_csv(test_dir / "test_metrics.csv", float_precision="round_trip")
    scores = scores.drop_duplicates([*FIT_KEYS, "fitted_seed"])
    scores = scores.loc[scores["model"].isin(models)]
    return scores.groupby(FIT_KEYS, sort=False)["average_precision"].mean()


def compare_hyperparameter_search(
    search: PrimaryProtocol,
    selection: dict[str, Any],
    locked_selection: dict[str, Any],
    search_output: Path,
    locked_output: Path,
) -> pd.DataFrame:
    """Compare the searched and locked configurations on validation and test data."""
    changed = [
        model
        for model in search.model_candidates
        if selection["models"][model]["model_config"]
        != locked_selection["models"][model]["model_config"]
    ]
    locked_ap = _test_ap(locked_output / "test", list(search.model_candidates))
    searched_ap = _test_ap(search_output / "test", changed) if changed else None

    rows = []
    for model in search.model_candidates:
        locked_index = locked_candidate(search, model, locked_selection["models"][model]["model_config"])
        searched_index = selection["models"][model]["candidate"]
        validation = {locked_index: {}, searched_index: {}}
        for job in search.screening_runs():
            if job.model == model and job.candidate in validation:
                _, metrics = read_primary_validation(
                    search_output / job.relative_path,
                    search,
                    model=model,
                    gap=job.gap,
                    fitted_seed=job.seed,
                )
                validation[job.candidate][job.gap] = float(metrics["average_precision"])
        for gap in search.gaps:
            searched = (
                searched_ap.loc[(model, gap)]
                if searched_ap is not None and (model, gap) in searched_ap.index
                else locked_ap.loc[(model, gap)]
            )
            rows.append(
                {
                    "model": model,
                    "warning_gap_days": gap,
                    "locked_candidate": locked_index,
                    "searched_candidate": searched_index,
                    "configuration_changed": model in changed,
                    "locked_mean_validation_ap": pd.Series(validation[locked_index]).mean(),
                    "searched_mean_validation_ap": pd.Series(validation[searched_index]).mean(),
                    "locked_mean_test_ap": locked_ap.loc[(model, gap)],
                    "searched_mean_test_ap": searched,
                    "test_ap_change": searched - locked_ap.loc[(model, gap)],
                }
            )
    table = pd.DataFrame(rows)
    for label in ("locked", "searched"):
        rank = table.groupby("warning_gap_days")[f"{label}_mean_test_ap"]
        table[f"{label}_ap_rank"] = rank.rank(method="min", ascending=False).astype(int)
    return table


def write_search_table(
    search: PrimaryProtocol,
    selection: dict[str, Any],
    locked_selection: dict[str, Any],
    search_output: Path,
    locked_output: Path,
    destination: Path = DEFAULT_SEARCH_TABLE,
) -> pd.DataFrame:
    """Audit the searched test run when models changed and publish the comparison."""
    changed = [
        model
        for model in search.model_candidates
        if selection["models"][model]["model_config"]
        != locked_selection["models"][model]["model_config"]
    ]
    if changed:
        from retail_churn.evaluation.primary_test_audit import audit_primary_test

        audit_primary_test(
            searched_protocol(search, selection, changed),
            search_output,
            search_output / FROZEN_VALIDATION_FILENAME,
        )
    table = compare_hyperparameter_search(
        search, selection, locked_selection, search_output, locked_output
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False, float_format="%.8f")
    return table


def run_search(
    action: str,
    primary: PrimaryProtocol,
    locked_selection: dict[str, Any],
    *,
    output_root: Path = DEFAULT_SEARCH_OUTPUT,
    locked_output: Path = DEFAULT_LOCKED_OUTPUT,
    table: Path = DEFAULT_SEARCH_TABLE,
    device: str = "auto",
) -> Any:
    """Run one stage of the expanded-cohort hyperparameter search."""
    search = expanded_search_protocol(primary)
    selection_file = output_root / SELECTION_FILENAME
    if action == "plan":
        return search.screening_runs()
    if action == "screen":
        return run_primary_screening(search, search.screening_runs(), output_root, device=device)
    if action == "lock":
        selection = select_primary_configurations(search, output_root)
        write_primary_selection(selection, selection_file)
        return selection
    selection = read_locked_selection(search, output_root, selection_file)
    models = [
        model
        for model in search.model_candidates
        if selection["models"][model]["model_config"]
        != locked_selection["models"][model]["model_config"]
    ]
    fitted = searched_protocol(search, selection, models)
    if action == "scores":
        return write_screening_scores(search, output_root)
    if action == "changed":
        return models
    if action == "fit":
        if not models:
            return 0
        return run_final_validation(fitted, refit_runs(fitted), output_root, device=device)
    if not models:
        raise ValueError("Every searched winner equals the locked configuration; nothing to freeze.")
    lock = output_root / FROZEN_VALIDATION_FILENAME
    if action == "freeze":
        return freeze_searched(fitted, output_root, device=device)
    if action == "test":
        return evaluate_frozen_primary(fitted, output_root, lock, device=device)
    if action == "report":
        return write_search_table(
            search, selection, locked_selection, output_root, locked_output, table
        )
    raise ValueError(f"Unknown action: {action}")
