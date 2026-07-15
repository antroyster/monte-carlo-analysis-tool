#!/usr/bin/env python3
"""Monte Carlo tolerance analysis for rotor-to-cover pump clearance.

This script reads measurement data from CSV or XLSX, evaluates one or more
configurations (gasket type x pump population), and estimates the clearance
probability distribution using either:

- Method A: existing combined clearance mean and standard deviation; or
- Method B: simulated gasket and pump populations from measured distributions.

The clearance equation is isolated in a dedicated function so it can be
changed without editing the Monte Carlo loop.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from html import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


@dataclass
class SpecificationScenario:
    """Definition of a specification limits scenario."""

    name: str
    lower_limit: float
    upper_limit: float


@dataclass
class DistributionDefinition:
    """User-defined normal distribution parameters for a gasket or pump variable."""

    name: str
    mean: float
    std: float
    sample_size: Optional[int] = None


@dataclass
class ManualScenarioDefinition:
    """A single scenario that bundles a gasket and pump distribution."""

    name: str
    gasket: DistributionDefinition
    pump: DistributionDefinition


@dataclass
class DistributionCombination:
    """A single gasket/pump distribution pair selected for manual simulation."""

    gasket: DistributionDefinition
    pump: DistributionDefinition


@dataclass
class AnalysisConfig:
    """Configuration values for the analysis workflow."""

    input_file: Path
    sheet_name: Optional[str] = None
    gasket_type_column: str = "gasket_type"
    pump_population_column: str = "pump_population"
    gasket_measurement_column: str = "gasket_thickness_mm"
    pump_measurement_column: str = "pump_depth_mm"
    gasket_units_column: Optional[str] = "gasket_units"
    pump_units_column: Optional[str] = "pump_units"
    gasket_measurement_unit: str = "mm"
    pump_measurement_unit: str = "mm"
    specification_scenarios: List[SpecificationScenario] = field(default_factory=lambda: [
        SpecificationScenario("Current limits", 0.083, 0.310),
        SpecificationScenario("Proposed limits", 0.048, 0.201),
    ])
    iterations: int = 1_000_000
    seed: int = 12345
    std_type: str = "sample"
    analysis_method: str = "method_b"
    distribution_mode: str = "normal"
    method_a_mean_column: str = "combined_clearance_mean"
    method_a_std_column: str = "combined_clearance_std"
    exclude_extremes: bool = False
    extreme_exclusion_side: str = "both"
    extreme_exclusion_count: int = 0
    extreme_exclusion_reason: str = "manual outlier exclusion"
    save_sample_results: bool = True
    sample_output_size: int = 100_000
    output_dir: Path = field(default_factory=lambda: Path("output"))
    generate_html_report: bool = True
    generate_comparative_plot: bool = True
    use_manual_distributions: bool = False
    gasket_distributions: List[DistributionDefinition] = field(default_factory=list)
    pump_distributions: List[DistributionDefinition] = field(default_factory=list)
    manual_scenarios: List[ManualScenarioDefinition] = field(default_factory=list)


@dataclass
class GroupAnalysisResult:
    """Structured result for one gasket/pump combination and variant."""

    configuration_name: str
    gasket_type: str
    pump_population: str
    variant: str
    gasket_sample_size: int
    pump_sample_size: int
    mean_clearance: float
    std_clearance: float
    lower_3_sigma: float
    upper_3_sigma: float
    removed_observations: List[Dict[str, Any]] = field(default_factory=list)
    approval_reasons: List[str] = field(default_factory=list)
    scenario_results: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def clearance_equation(gasket_value: float, pump_value: float) -> float:
    """Default engineering equation for clearance.

    Change this function if your rotor-to-cover clearance model uses a different
    expression. The Monte Carlo loop calls this function directly.
    """

    return pump_value - gasket_value


def build_distribution_combinations(config: AnalysisConfig) -> List[DistributionCombination]:
    """Create all gasket/pump distribution combinations for the manual workflow."""

    if not config.gasket_distributions or not config.pump_distributions:
        raise ValueError("Manual distributions require at least one gasket and one pump distribution.")

    combinations: List[DistributionCombination] = []
    for gasket_dist in config.gasket_distributions:
        for pump_dist in config.pump_distributions:
            combinations.append(DistributionCombination(gasket=gasket_dist, pump=pump_dist))
    return combinations


def load_manual_config(config_path: Path) -> AnalysisConfig:
    """Load a JSON file that contains scenarios and specification limits."""

    with open(config_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    scenarios = payload.get("scenarios", [])
    limit_sets = payload.get("limit_sets", [])

    if not scenarios:
        raise ValueError("The JSON file must contain at least one scenario entry.")
    if not limit_sets:
        raise ValueError("The JSON file must contain at least one limit_set entry.")

    manual_scenarios: List[ManualScenarioDefinition] = []
    gasket_distributions: List[DistributionDefinition] = []
    pump_distributions: List[DistributionDefinition] = []

    for idx, item in enumerate(scenarios):
        gasket_entry = item.get("gasket") or item
        pump_entry = item.get("pump") or item

        gasket_dist = DistributionDefinition(
            name=gasket_entry.get("name", f"Gasket {idx + 1}"),
            mean=float(gasket_entry["mean_um"]),
            std=float(gasket_entry["standard_deviation_um"]),
            sample_size=int(gasket_entry["sample_size"]) if gasket_entry.get("sample_size") is not None else None,
        )
        pump_dist = DistributionDefinition(
            name=pump_entry.get("name", f"Pump {idx + 1}"),
            mean=float(pump_entry["mean_um"]),
            std=float(pump_entry["standard_deviation_um"]),
            sample_size=int(pump_entry["sample_size"]) if pump_entry.get("sample_size") is not None else None,
        )

        manual_scenarios.append(ManualScenarioDefinition(
            name=item.get("name", f"Scenario {idx + 1}"),
            gasket=gasket_dist,
            pump=pump_dist,
        ))
        gasket_distributions.append(gasket_dist)
        pump_distributions.append(pump_dist)

    return AnalysisConfig(
        input_file=config_path,
        use_manual_distributions=True,
        gasket_distributions=gasket_distributions,
        pump_distributions=pump_distributions,
        manual_scenarios=manual_scenarios,
        specification_scenarios=[
            SpecificationScenario(
                name=item.get("name", f"Limit set {idx + 1}"),
                lower_limit=float(item["lsl_um"]),
                upper_limit=float(item["usl_um"]),
            )
            for idx, item in enumerate(limit_sets)
        ],
    )


def generate_overlap_plots(
    results: Sequence[GroupAnalysisResult],
    clearances_by_result: Dict[str, np.ndarray],
    config: AnalysisConfig,
    output_dir: Path,
) -> None:
    """Generate overlay plots for every specification scenario."""

    for scenario in config.specification_scenarios:
        distributions: List[Tuple[str, np.ndarray]] = []
        for result in results:
            key = f"{result.configuration_name}::{result.variant}"
            if key in clearances_by_result:
                distributions.append((f"{result.configuration_name} ({result.variant})", clearances_by_result[key]))
        if not distributions:
            continue

        safe_name = "".join(ch if ch.isalnum() else "_" for ch in scenario.name).strip("_").lower()
        output_name = f"overlap_{safe_name}.png"
        make_overlap_plot(
            title=f"{scenario.name} overlap",
            distributions=distributions,
            spec_limits=(scenario.lower_limit, scenario.upper_limit),
            output_dir=output_dir,
            filename=output_name,
        )


def build_output_dir(output_dir: Path) -> Path:
    """Create the output directory if it does not exist."""

    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def load_input_data(config: AnalysisConfig) -> pd.DataFrame:
    """Load input data from CSV or XLSX depending on the file extension."""

    if config.input_file.suffix.lower() == ".csv":
        data = pd.read_csv(config.input_file)
    elif config.input_file.suffix.lower() in {".xlsx", ".xlsm", ".xltx", ".xltm"}:
        data = pd.read_excel(config.input_file, sheet_name=config.sheet_name)
    else:
        raise ValueError(f"Unsupported input format: {config.input_file.suffix}")

    if data.empty:
        raise ValueError("Input data is empty.")

    return data


def validate_input_data(data: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    """Validate columns, units, numeric values, and missing values."""

    required_columns = [
        config.gasket_type_column,
        config.pump_population_column,
        config.gasket_measurement_column,
        config.pump_measurement_column,
    ]
    missing_cols = [col for col in required_columns if col not in data.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in input data: {missing_cols}")

    if config.analysis_method == "method_a":
        method_a_columns = [config.method_a_mean_column, config.method_a_std_column]
        missing_method_a = [col for col in method_a_columns if col not in data.columns]
        if missing_method_a:
            raise ValueError(
                "Method A requires combined clearance columns that are missing: "
                f"{missing_method_a}"
            )

    for col in [config.gasket_measurement_column, config.pump_measurement_column]:
        if col not in data.columns:
            continue
        data[col] = pd.to_numeric(data[col], errors="coerce")

    if config.analysis_method == "method_a":
        for col in [config.method_a_mean_column, config.method_a_std_column]:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    numeric_issues: List[str] = []
    for col in [config.gasket_measurement_column, config.pump_measurement_column]:
        non_numeric_values = data[col].loc[data[col].isna() & data[col].astype(str).str.contains(r"[^0-9.\-eE,\s]+", regex=True)]
        if not non_numeric_values.empty:
            numeric_issues.append(f"Non-numeric values detected in {col}: {non_numeric_values.head(5).tolist()}")

    if config.analysis_method == "method_a":
        for col in [config.method_a_mean_column, config.method_a_std_column]:
            non_numeric_values = data[col].loc[data[col].isna() & data[col].astype(str).str.contains(r"[^0-9.\-eE,\s]+", regex=True)]
            if not non_numeric_values.empty:
                numeric_issues.append(f"Non-numeric values detected in {col}: {non_numeric_values.head(5).tolist()}")

    missing_values = data[required_columns].isna().sum()
    missing_value_rows = data[required_columns].isna().any(axis=1).sum()
    if missing_value_rows:
        numeric_issues.append(
            f"Missing values detected in required columns: {missing_values.to_dict()}"
        )

    if numeric_issues:
        raise ValueError("Input validation failed:\n- " + "\n- ".join(numeric_issues))

    if config.gasket_units_column and config.gasket_units_column in data.columns:
        unique_gasket_units = sorted(data[config.gasket_units_column].dropna().astype(str).unique().tolist())
        if len(unique_gasket_units) > 1:
            raise ValueError(
                f"Mixed gasket units detected: {unique_gasket_units}. "
                "Please standardize units before analysis."
            )

    if config.pump_units_column and config.pump_units_column in data.columns:
        unique_pump_units = sorted(data[config.pump_units_column].dropna().astype(str).unique().tolist())
        if len(unique_pump_units) > 1:
            raise ValueError(
                f"Mixed pump units detected: {unique_pump_units}. "
                "Please standardize units before analysis."
            )

    return data


def calculate_std(values: Sequence[float], std_type: str) -> float:
    """Return the requested standard deviation."""

    arr = np.asarray(values, dtype=float)
    if arr.size <= 1:
        return 0.0
    if std_type == "sample":
        return float(np.std(arr, ddof=1))
    return float(np.std(arr, ddof=0))


def apply_extreme_exclusion(
    values: Sequence[float],
    source_index: Sequence[int],
    side: str,
    count: int,
    reason: str,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Remove a configurable number of extreme observations and report them."""

    if count <= 0:
        return np.asarray(values, dtype=float), np.asarray(source_index, dtype=int), []

    values_arr = np.asarray(values, dtype=float)
    index_arr = np.asarray(source_index, dtype=int)
    if len(values_arr) <= count:
        raise ValueError("Requested extreme exclusion count exceeds the available sample size.")

    sort_order = np.argsort(values_arr)
    if side == "lower":
        removed_idx = sort_order[:count]
    elif side == "upper":
        removed_idx = sort_order[-count:]
    elif side == "both":
        lower_count = count // 2
        upper_count = count - lower_count
        removed_idx = np.concatenate([sort_order[:lower_count], sort_order[-upper_count:]])
    else:
        raise ValueError(f"Unsupported exclusion side: {side}")

    kept_mask = np.ones(len(values_arr), dtype=bool)
    kept_mask[removed_idx] = False
    removed_observations = []
    for idx in removed_idx:
        removed_observations.append(
            {
                "source_index": int(index_arr[idx]),
                "value": float(values_arr[idx]),
                "reason": reason,
            }
        )
    return values_arr[kept_mask], index_arr[kept_mask], removed_observations


def simulate_clearances(
    config: AnalysisConfig,
    gasket_values: np.ndarray,
    pump_values: np.ndarray,
    iterations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate clearance values from the configured method and distribution."""

    if config.analysis_method == "method_a":
        mean_clearance = float(np.mean(gasket_values))
        std_clearance = float(np.std(gasket_values, ddof=0))
        if std_clearance <= 0:
            raise ValueError("Method A requires a positive combined clearance standard deviation.")
        return rng.normal(loc=mean_clearance, scale=std_clearance, size=iterations)

    if config.distribution_mode == "normal":
        gasket_draws = rng.normal(loc=float(np.mean(gasket_values)), scale=float(calculate_std(gasket_values, config.std_type)), size=iterations)
        pump_draws = rng.normal(loc=float(np.mean(pump_values)), scale=float(calculate_std(pump_values, config.std_type)), size=iterations)
    elif config.distribution_mode == "bootstrap":
        gasket_draws = rng.choice(gasket_values, size=iterations, replace=True)
        pump_draws = rng.choice(pump_values, size=iterations, replace=True)
    else:
        raise ValueError(f"Unsupported distribution mode: {config.distribution_mode}")

    clearances = np.array([clearance_equation(float(g), float(p)) for g, p in zip(gasket_draws, pump_draws)], dtype=float)
    return clearances


def simulate_manual_clearances(
    gasket_distribution: DistributionDefinition,
    pump_distribution: DistributionDefinition,
    iterations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate clearances directly from user-defined gasket and pump distributions."""

    if gasket_distribution.std < 0 or pump_distribution.std < 0:
        raise ValueError("Distribution standard deviations must be non-negative.")

    gasket_draws = rng.normal(loc=gasket_distribution.mean, scale=gasket_distribution.std, size=iterations)
    pump_draws = rng.normal(loc=pump_distribution.mean, scale=pump_distribution.std, size=iterations)
    return np.array([clearance_equation(float(g), float(p)) for g, p in zip(gasket_draws, pump_draws)], dtype=float)


def compute_metrics(
    clearances: np.ndarray,
    config: AnalysisConfig,
    gasket_sample_size: int,
    pump_sample_size: int,
    group_label: str,
    removed_observations: Sequence[Dict[str, Any]],
    variant: str,
) -> GroupAnalysisResult:
    """Compute the requested tolerance metrics from the simulated clearance distribution."""

    mean_clearance = float(np.mean(clearances))
    std_clearance = float(np.std(clearances, ddof=1 if config.std_type == "sample" else 0))
    lower_3_sigma = mean_clearance - 3.0 * std_clearance
    upper_3_sigma = mean_clearance + 3.0 * std_clearance

    approval_reasons: List[str] = []
    if gasket_sample_size < 30 or pump_sample_size < 30:
        approval_reasons.append("insufficient sample size (<30)")
    if config.analysis_method == "method_b" and config.distribution_mode == "normal" and (gasket_sample_size < 30 or pump_sample_size < 30):
        approval_reasons.append("normal-fit extrapolation from small prototype sample")
    elif config.analysis_method == "method_a":
        approval_reasons.append("method A uses prototype-based combined estimate")

    scenario_results = {}
    for scenario in config.specification_scenarios:
        pct_below_lower = float(np.mean(clearances < scenario.lower_limit) * 100.0)
        pct_above_upper = float(np.mean(clearances > scenario.upper_limit) * 100.0)
        pct_within_limits = float(np.mean((clearances >= scenario.lower_limit) & (clearances <= scenario.upper_limit)) * 100.0)
        defects_per_million = float((1.0 - pct_within_limits / 100.0) * 1_000_000.0)

        cpl = (mean_clearance - scenario.lower_limit) / (3.0 * std_clearance) if std_clearance > 0 else np.nan
        cpu = (scenario.upper_limit - mean_clearance) / (3.0 * std_clearance) if std_clearance > 0 else np.nan
        cpk = float(min(cpl, cpu)) if np.isfinite(cpl) and np.isfinite(cpu) else np.nan

        pass_flag = bool((lower_3_sigma >= scenario.lower_limit) and (upper_3_sigma <= scenario.upper_limit))

        scenario_results[scenario.name] = {
            "lower_spec_limit": scenario.lower_limit,
            "upper_spec_limit": scenario.upper_limit,
            "pct_below_lower_limit": pct_below_lower,
            "pct_above_upper_limit": pct_above_upper,
            "pct_within_limits": pct_within_limits,
            "defects_per_million": defects_per_million,
            "cpl": cpl,
            "cpu": cpu,
            "cpk": cpk,
            "pass_flag": pass_flag,
        }

    return GroupAnalysisResult(
        configuration_name=group_label,
        gasket_type=group_label.split(" | ")[0],
        pump_population=group_label.split(" | ")[1] if " | " in group_label else "",
        variant=variant,
        gasket_sample_size=gasket_sample_size,
        pump_sample_size=pump_sample_size,
        mean_clearance=mean_clearance,
        std_clearance=std_clearance,
        lower_3_sigma=lower_3_sigma,
        upper_3_sigma=upper_3_sigma,
        removed_observations=list(removed_observations),
        approval_reasons=approval_reasons,
        scenario_results=scenario_results,
    )


def make_plot(
    result: GroupAnalysisResult,
    clearances: np.ndarray,
    config: AnalysisConfig,
    output_dir: Path,
) -> Path:
    """Create a PDF-style density plot for one configuration."""

    safe_clearances = np.asarray(clearances, dtype=float)
    if safe_clearances.size < 2:
        raise ValueError("Not enough simulated values to plot the distribution.")

    num_scenarios = len(config.specification_scenarios)
    fig, axes = plt.subplots(num_scenarios, 1, figsize=(12, 5 * num_scenarios), dpi=300)
    if num_scenarios == 1:
        axes = [axes]

    for idx, scenario in enumerate(config.specification_scenarios):
        ax = axes[idx]
        scenario_data = result.scenario_results[scenario.name]

        ax.hist(safe_clearances, bins=80, density=True, alpha=0.6, color="#4C78A8", edgecolor="black")
        x_min = float(np.min(safe_clearances))
        x_max = float(np.max(safe_clearances))
        span = max(x_max - x_min, 1e-6)
        x_axis = np.linspace(x_min - 0.05 * span, x_max + 0.05 * span, 400)
        kde = gaussian_kde(safe_clearances)
        ax.plot(x_axis, kde(x_axis), color="#F58518", linewidth=2, label="Simulated density")

        ax.axvline(result.mean_clearance, color="#0B6E4F", linestyle="--", linewidth=1.8, label="Mean")
        ax.axvline(result.lower_3_sigma, color="#C45A00", linestyle=":", linewidth=1.6, label="Lower 3σ")
        ax.axvline(result.upper_3_sigma, color="#6A3D9A", linestyle=":", linewidth=1.6, label="Upper 3σ")
        ax.axvline(scenario_data["lower_spec_limit"], color="red", linewidth=1.4, linestyle="-.", label="LSL")
        ax.axvline(scenario_data["upper_spec_limit"], color="red", linewidth=1.4, linestyle="-.", label="USL")
        ax.axvspan(scenario_data["lower_spec_limit"], scenario_data["upper_spec_limit"], color="green", alpha=0.12, label="Allowable region")

        pass_flag = scenario_data["pass_flag"]
        ax.set_title(
            f"{result.configuration_name} ({result.variant}) — {scenario.name}\n"
            f"Gasket n={result.gasket_sample_size}, Pump n={result.pump_sample_size}, PASS={pass_flag}"
        )
        ax.set_xlabel("Simulated clearance")
        ax.set_ylabel("Probability density")
        ax.grid(alpha=0.25)
        ax.legend(loc="best")

    plot_name = f"{result.configuration_name.replace(' | ', '_').replace(' ', '_')}_{result.variant}.png"
    plot_path = output_dir / plot_name
    fig.tight_layout()
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return plot_path


def make_overlap_plot(
    title: str,
    distributions: Sequence[Tuple[str, np.ndarray]],
    spec_limits: Tuple[float, float],
    output_dir: Path,
    filename: str,
) -> Path:
    """Create a single overlay plot that shows multiple simulated distributions together."""

    if not distributions:
        raise ValueError("At least one distribution is required for an overlap plot.")

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    colors = ["#4C78A8", "#F58518", "#0B6E4F", "#C45A00", "#6A3D9A", "#54A24B"]

    for idx, (label, clearances) in enumerate(distributions):
        values = np.asarray(clearances, dtype=float)
        if values.size < 2:
            continue
        ax.hist(values, bins=80, density=True, alpha=0.35, label=label, color=colors[idx % len(colors)], edgecolor="black")

    lower_limit, upper_limit = spec_limits
    if lower_limit <= upper_limit:
        ax.axvspan(lower_limit, upper_limit, color="green", alpha=0.12, label="Allowable region")
        ax.axvline(lower_limit, color="red", linestyle="-.", linewidth=1.4, label="LSL")
        ax.axvline(upper_limit, color="red", linestyle="-.", linewidth=1.4, label="USL")

    ax.set_title(title)
    ax.set_xlabel("Simulated clearance")
    ax.set_ylabel("Probability density")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()

    output_path = output_dir / filename
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_results_csv(results: Sequence[GroupAnalysisResult], config: AnalysisConfig, output_dir: Path) -> Path:
    """Write a detailed CSV report with scenario-based results."""

    rows = []
    for result in results:
        base_row = {
            "configuration_name": result.configuration_name,
            "gasket_type": result.gasket_type,
            "pump_population": result.pump_population,
            "variant": result.variant,
            "gasket_sample_size": result.gasket_sample_size,
            "pump_sample_size": result.pump_sample_size,
            "mean_clearance": result.mean_clearance,
            "std_clearance": result.std_clearance,
            "lower_3_sigma": result.lower_3_sigma,
            "upper_3_sigma": result.upper_3_sigma,
            "removed_observations": str(result.removed_observations),
            "approval_reasons": "; ".join(result.approval_reasons),
        }

        for scenario_name, scenario_data in result.scenario_results.items():
            row = base_row.copy()
            row.update({
                "scenario": scenario_name,
                "lower_spec_limit": scenario_data["lower_spec_limit"],
                "upper_spec_limit": scenario_data["upper_spec_limit"],
                "pct_below_lower_limit": scenario_data["pct_below_lower_limit"],
                "pct_above_upper_limit": scenario_data["pct_above_upper_limit"],
                "pct_within_limits": scenario_data["pct_within_limits"],
                "defects_per_million": scenario_data["defects_per_million"],
                "cpl": scenario_data["cpl"],
                "cpu": scenario_data["cpu"],
                "cpk": scenario_data["cpk"],
                "PASS": scenario_data["pass_flag"],
            })
            rows.append(row)

    output_path = output_dir / "detailed_results.csv"
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def write_summary_workbook(results: Sequence[GroupAnalysisResult], config: AnalysisConfig, output_dir: Path) -> Path:
    """Write an Excel workbook with sheets for each scenario and a removed observations sheet."""

    output_path = output_dir / "summary_workbook.xlsx"
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for scenario in config.specification_scenarios:
            scenario_name = scenario.name
            rows = []
            for result in results:
                if scenario_name not in result.scenario_results:
                    continue
                scenario_data = result.scenario_results[scenario_name]
                rows.append({
                    "configuration_name": result.configuration_name,
                    "gasket_type": result.gasket_type,
                    "pump_population": result.pump_population,
                    "variant": result.variant,
                    "gasket_sample_size": result.gasket_sample_size,
                    "pump_sample_size": result.pump_sample_size,
                    "mean_clearance": result.mean_clearance,
                    "std_clearance": result.std_clearance,
                    "lower_3_sigma": result.lower_3_sigma,
                    "upper_3_sigma": result.upper_3_sigma,
                    "lower_spec_limit": scenario_data["lower_spec_limit"],
                    "upper_spec_limit": scenario_data["upper_spec_limit"],
                    "pct_below_lower_limit": scenario_data["pct_below_lower_limit"],
                    "pct_above_upper_limit": scenario_data["pct_above_upper_limit"],
                    "pct_within_limits": scenario_data["pct_within_limits"],
                    "defects_per_million": scenario_data["defects_per_million"],
                    "cpl": scenario_data["cpl"],
                    "cpu": scenario_data["cpu"],
                    "cpk": scenario_data["cpk"],
                    "PASS": scenario_data["pass_flag"],
                    "approval_reasons": "; ".join(result.approval_reasons),
                })
            if rows:
                summary_df = pd.DataFrame(rows)
                sheet_name = scenario_name[:31]
                summary_df.to_excel(writer, sheet_name=sheet_name, index=False)

        removed_rows = []
        for result in results:
            for item in result.removed_observations:
                removed_rows.append({
                    "configuration_name": result.configuration_name,
                    "variant": result.variant,
                    "source_index": item["source_index"],
                    "value": item["value"],
                    "reason": item["reason"],
                })
        removed_df = pd.DataFrame(removed_rows)
        if not removed_df.empty:
            removed_df.to_excel(writer, sheet_name="removed_observations", index=False)
        else:
            pd.DataFrame({
                "configuration_name": [], "variant": [], "source_index": [], "value": [], "reason": []
            }).to_excel(writer, sheet_name="removed_observations", index=False)

    return output_path


def generate_html_report(
    results: Sequence[GroupAnalysisResult],
    config: AnalysisConfig,
    output_dir: Path,
) -> Path:
    """Generate a comprehensive HTML report with tables and conclusions for each scenario."""

    html_parts = [
        "<!DOCTYPE html>",
        "<html>",
        "<head>",
        '<meta charset="UTF-8">',
        "<title>Monte Carlo Rotor-to-Cover Clearance Analysis</title>",
        "<style>",
        "body { font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }",
        "h1, h2, h3 { color: #333; }",
        "table { border-collapse: collapse; margin: 15px 0; background-color: white; }",
        "th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }",
        "th { background-color: #4C78A8; color: white; }",
        "tr:nth-child(even) { background-color: #f9f9f9; }",
        ".pass { background-color: #90EE90; }",
        ".fail { background-color: #FFB6C6; }",
        ".section { background-color: white; padding: 15px; margin: 15px 0; border-radius: 5px; }",
        ".metric { font-weight: bold; }",
        ".plot-container { text-align: center; margin: 20px 0; }",
        "img { max-width: 100%; height: auto; }",
        "</style>",
        "</head>",
        "<body>",
        "<h1>Monte Carlo Rotor-to-Cover Clearance Analysis</h1>",
        f"<p><strong>Analysis Date:</strong> {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>",
        f"<p><strong>Monte Carlo Iterations:</strong> {config.iterations:,}</p>",
        f"<p><strong>Random Seed:</strong> {config.seed}</p>",
        f"<p><strong>Analysis Method:</strong> {config.analysis_method.upper()}</p>",
        f"<p><strong>Distribution Mode:</strong> {config.distribution_mode.capitalize()}</p>",
    ]

    for scenario in config.specification_scenarios:
        html_parts.append(f"<div class='section'>")
        html_parts.append(f"<h2>Results against {scenario.name}: {scenario.lower_limit:.6f}–{scenario.upper_limit:.6f}</h2>")
        html_parts.append("<table>")
        html_parts.append("<tr>")
        html_parts.extend([
            "<th>Configuration</th>",
            "<th>Gasket N</th>",
            "<th>Pump N</th>",
            "<th>Mean (µm)</th>",
            "<th>SD (µm)</th>",
            "<th>3σ Range (µm)</th>",
            "<th>% Within Limits</th>",
            "<th>Cpk</th>",
            "<th>Result</th>",
        ])
        html_parts.append("</tr>")

        for result in results:
            if scenario.name not in result.scenario_results:
                continue
            scenario_data = result.scenario_results[scenario.name]
            pass_class = "pass" if scenario_data["pass_flag"] else "fail"
            pass_text = "PASS" if scenario_data["pass_flag"] else "FAIL"
            lower_3_formatted = f"{result.lower_3_sigma:.2f}"
            upper_3_formatted = f"{result.upper_3_sigma:.2f}"

            html_parts.append(f"<tr class='{pass_class}'>")
            html_parts.extend([
                f"<td>{escape(result.configuration_name)} ({result.variant})</td>",
                f"<td>{result.gasket_sample_size}</td>",
                f"<td>{result.pump_sample_size}</td>",
                f"<td>{result.mean_clearance:.2f}</td>",
                f"<td>{result.std_clearance:.4f}</td>",
                f"<td>{lower_3_formatted}–{upper_3_formatted}</td>",
                f"<td>{scenario_data['pct_within_limits']:.2f}%</td>",
                f"<td>{scenario_data['cpk']:.2f}</td>",
                f"<td><span class='metric'>{pass_text}</span></td>",
            ])
            html_parts.append("</tr>")

        html_parts.append("</table>")

        passing = [r for r in results if scenario.name in r.scenario_results and r.scenario_results[scenario.name]["pass_flag"]]
        failing = [r for r in results if scenario.name in r.scenario_results and not r.scenario_results[scenario.name]["pass_flag"]]

        html_parts.append(f"<h3>{scenario.name} — Summary</h3>")
        html_parts.append(f"<p>Passing configurations: {len(passing)} of {len(passing) + len(failing)}</p>")

        if passing:
            html_parts.append("<h4>Passing Configurations</h4>")
            html_parts.append("<ul>")
            for result in passing:
                scenario_data = result.scenario_results[scenario.name]
                lower_margin = result.lower_3_sigma - scenario_data["lower_spec_limit"]
                upper_margin = scenario_data["upper_spec_limit"] - result.upper_3_sigma
                html_parts.append(
                    f"<li><strong>{result.configuration_name} ({result.variant})</strong>: "
                    f"Margin to LSL={lower_margin:.4f}, Margin to USL={upper_margin:.4f}, "
                    f"Cpk={scenario_data['cpk']:.2f}</li>"
                )
            html_parts.append("</ul>")

        if failing:
            html_parts.append("<h4>Failing Configurations</h4>")
            html_parts.append("<ul>")
            for result in failing:
                scenario_data = result.scenario_results[scenario.name]
                html_parts.append(
                    f"<li><strong>{result.configuration_name} ({result.variant})</strong>: "
                    f"3σ range [{result.lower_3_sigma:.4f}–{result.upper_3_sigma:.4f}] "
                    f"exceeds [{scenario_data['lower_spec_limit']:.4f}–{scenario_data['upper_spec_limit']:.4f}]</li>"
                )
            html_parts.append("</ul>")

        html_parts.append("</div>")

    html_parts.append("<div class='section'>")
    html_parts.append("<h2>Plots</h2>")
    for result in results:
        plot_name = f"{result.configuration_name.replace(' | ', '_').replace(' ', '_')}_{result.variant}.png"
        plot_path = output_dir / plot_name
        if plot_path.exists():
            html_parts.append(f"<div class='plot-container'>")
            html_parts.append(f"<img src='{plot_name}' alt='{result.configuration_name} ({result.variant})' />")
            html_parts.append(f"</div>")
    html_parts.append("</div>")

    html_parts.append("<div class='section'>")
    html_parts.append("<h2>Overlap plots by specification scenario</h2>")
    for scenario in config.specification_scenarios:
        safe_name = "".join(ch if ch.isalnum() else "_" for ch in scenario.name).strip("_").lower()
        overlap_plot_name = f"overlap_{safe_name}.png"
        overlap_plot_path = output_dir / overlap_plot_name
        if overlap_plot_path.exists():
            html_parts.append(f"<div class='plot-container'>")
            html_parts.append(f"<h3>{escape(scenario.name)}</h3>")
            html_parts.append(f"<img src='{overlap_plot_name}' alt='{escape(scenario.name)} overlap plot' />")
            html_parts.append(f"</div>")
    html_parts.append("</div>")

    html_parts.extend([
        "</body>",
        "</html>",
    ])

    output_path = output_dir / "analysis_report.html"
    with open(output_path, "w") as f:
        f.write("\n".join(html_parts))

    return output_path


def write_sample_results_csv(
    results: Sequence[GroupAnalysisResult],
    clearances_by_result: Dict[str, np.ndarray],
    config: AnalysisConfig,
    output_dir: Path,
) -> Optional[Path]:
    """Write a reproducible sample of the simulated Monte Carlo results."""

    if not config.save_sample_results:
        return None

    sample_size = min(config.sample_output_size, config.iterations)
    rng = np.random.default_rng(config.seed)
    output_rows = []
    for result in results:
        clearances = clearances_by_result[str(result.configuration_name) + "::" + result.variant]
        if clearances.size == 0:
            continue
        sample_indices = rng.choice(clearances.size, size=sample_size, replace=False)
        for idx in sample_indices:
            output_rows.append({
                "configuration_name": result.configuration_name,
                "variant": result.variant,
                "clearance": float(clearances[idx]),
            })

    if not output_rows:
        return None

    output_path = output_dir / "monte_carlo_sample.csv"
    pd.DataFrame(output_rows).to_csv(output_path, index=False)
    return output_path


def print_engineering_conclusion(results: Sequence[GroupAnalysisResult], config: AnalysisConfig) -> None:
    """Print comprehensive engineering conclusions for each specification scenario."""

    print("\n" + "=" * 80)
    print("ENGINEERING CONCLUSIONS")
    print("=" * 80)

    for scenario in config.specification_scenarios:
        print(f"\n{'─' * 80}")
        print(f"Results against {scenario.name}: {scenario.lower_limit:.6f}–{scenario.upper_limit:.6f}")
        print(f"{'─' * 80}")

        passing = [r for r in results if scenario.name in r.scenario_results and r.scenario_results[scenario.name]["pass_flag"]]
        failing = [r for r in results if scenario.name in r.scenario_results and not r.scenario_results[scenario.name]["pass_flag"]]

        print(f"\nPassing configurations (3σ within limits): {len(passing)}")
        for result in passing:
            scenario_data = result.scenario_results[scenario.name]
            lower_margin = result.lower_3_sigma - scenario_data["lower_spec_limit"]
            upper_margin = scenario_data["upper_spec_limit"] - result.upper_3_sigma
            print(
                f"  • {result.configuration_name} ({result.variant}): "
                f"Margin={min(lower_margin, upper_margin):.4f}, Cpk={scenario_data['cpk']:.2f}"
            )

        print(f"\nFailing configurations (3σ exceeds limits): {len(failing)}")
        for result in failing:
            scenario_data = result.scenario_results[scenario.name]
            if result.lower_3_sigma < scenario_data["lower_spec_limit"]:
                exceedance = scenario_data["lower_spec_limit"] - result.lower_3_sigma
                print(
                    f"  • {result.configuration_name} ({result.variant}): "
                    f"Lower 3σ exceeds lower limit by {exceedance:.4f}"
                )
            if result.upper_3_sigma > scenario_data["upper_spec_limit"]:
                exceedance = result.upper_3_sigma - scenario_data["upper_spec_limit"]
                print(
                    f"  • {result.configuration_name} ({result.variant}): "
                    f"Upper 3σ exceeds upper limit by {exceedance:.4f}"
                )

    print("\n" + "=" * 80)


def run_analysis(config: AnalysisConfig) -> List[GroupAnalysisResult]:
    """Execute the full analysis workflow."""

    output_dir = build_output_dir(config.output_dir)

    results: List[GroupAnalysisResult] = []
    clearances_by_result: Dict[str, np.ndarray] = {}

    if config.use_manual_distributions:
        scenarios = config.manual_scenarios or build_distribution_combinations(config)
        for scenario in scenarios:
            if isinstance(scenario, ManualScenarioDefinition):
                combined_mean = scenario.gasket.mean + scenario.pump.mean
                combined_std = math.sqrt((scenario.gasket.std ** 2) + (scenario.pump.std ** 2))
                clearances = np.random.default_rng(config.seed + len(results)).normal(
                    loc=combined_mean,
                    scale=combined_std,
                    size=config.iterations,
                )
                gasket_sample_size = scenario.gasket.sample_size or config.iterations
                pump_sample_size = scenario.pump.sample_size or config.iterations
                group_label = scenario.name
            else:
                clearances = simulate_manual_clearances(
                    gasket_distribution=scenario.gasket,
                    pump_distribution=scenario.pump,
                    iterations=config.iterations,
                    rng=np.random.default_rng(config.seed + len(results)),
                )
                gasket_sample_size = scenario.gasket.sample_size or config.iterations
                pump_sample_size = scenario.pump.sample_size or config.iterations
                group_label = f"{scenario.gasket.name} | {scenario.pump.name}"

            result = compute_metrics(
                clearances=clearances,
                config=config,
                gasket_sample_size=int(gasket_sample_size),
                pump_sample_size=int(pump_sample_size),
                group_label=group_label,
                removed_observations=[],
                variant="all",
            )
            results.append(result)
            clearances_by_result[f"{result.configuration_name}::{result.variant}"] = clearances
            make_plot(result, clearances, config, output_dir)

        generate_overlap_plots(results, clearances_by_result, config, output_dir)
        write_results_csv(results, config, output_dir)
        write_summary_workbook(results, config, output_dir)
        write_sample_results_csv(results, clearances_by_result, config, output_dir)
        if config.generate_html_report:
            generate_html_report(results, config, output_dir)
        print_engineering_conclusion(results, config)
        return results

    data = load_input_data(config)
    data = validate_input_data(data, config)

    group_pairs = (
        data[[config.gasket_type_column, config.pump_population_column]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    group_keys = sorted(
        [(str(gasket_type), str(pump_population)) for gasket_type, pump_population in group_pairs],
        key=lambda item: (item[0], item[1]),
    )
    if not group_keys:
        raise ValueError("No valid groups found in the input data.")

    for gasket_type, pump_population in group_keys:
        group_df = data[
            (data[config.gasket_type_column] == gasket_type) & (data[config.pump_population_column] == pump_population)
        ].copy()

        if group_df.empty:
            continue

        gasket_series = group_df[config.gasket_measurement_column].astype(float)
        pump_series = group_df[config.pump_measurement_column].astype(float)

        if len(gasket_series) < 2 or len(pump_series) < 2:
            raise ValueError(f"Need at least two observations per group for analysis: {gasket_type}/{pump_population}")

        if gasket_series.size < 30 or pump_series.size < 30:
            warnings.warn(
                f"Group {gasket_type}/{pump_population} has fewer than 30 measurements; capability estimates are weak.",
                UserWarning,
            )

        if config.analysis_method == "method_a":
            combined_mean = float(group_df[config.method_a_mean_column].astype(float).iloc[0])
            combined_std = float(group_df[config.method_a_std_column].astype(float).iloc[0])
            if combined_std <= 0:
                raise ValueError(f"Combined clearance standard deviation must be positive for {gasket_type}/{pump_population}")
            gasket_for_sim = np.array([combined_mean], dtype=float)
            pump_for_sim = np.array([combined_std], dtype=float)
            base_gasket_values = gasket_series.to_numpy(dtype=float)
            base_pump_values = pump_series.to_numpy(dtype=float)
        else:
            base_gasket_values = gasket_series.to_numpy(dtype=float)
            base_pump_values = pump_series.to_numpy(dtype=float)
            gasket_for_sim = base_gasket_values
            pump_for_sim = base_pump_values

        variants: List[Tuple[str, np.ndarray, np.ndarray, List[Dict[str, Any]]]] = [("all", base_gasket_values, base_pump_values, [])]
        if config.exclude_extremes and config.extreme_exclusion_count > 0:
            gasket_kept, gasket_idx, removed_gasket = apply_extreme_exclusion(
                base_gasket_values,
                np.arange(len(base_gasket_values)),
                config.extreme_exclusion_side,
                config.extreme_exclusion_count,
                config.extreme_exclusion_reason,
            )
            pump_kept, pump_idx, removed_pump = apply_extreme_exclusion(
                base_pump_values,
                np.arange(len(base_pump_values)),
                config.extreme_exclusion_side,
                config.extreme_exclusion_count,
                config.extreme_exclusion_reason,
            )
            variants.append(("trimmed", gasket_kept, pump_kept, removed_gasket + removed_pump))

        for variant_name, gasket_values, pump_values, removed_observations in variants:
            if config.analysis_method == "method_a":
                clearances = simulate_clearances(config, np.array([combined_mean], dtype=float), np.array([combined_std], dtype=float), config.iterations, np.random.default_rng(config.seed))
            else:
                clearances = simulate_clearances(config, gasket_values, pump_values, config.iterations, np.random.default_rng(config.seed + len(results)))

            result = compute_metrics(
                clearances=clearances,
                config=config,
                gasket_sample_size=int(len(gasket_values)),
                pump_sample_size=int(len(pump_values)),
                group_label=f"{gasket_type} | {pump_population}",
                removed_observations=removed_observations,
                variant=variant_name,
            )
            results.append(result)
            clearances_by_result[f"{result.configuration_name}::{result.variant}"] = clearances
            make_plot(result, clearances, config, output_dir)

    write_results_csv(results, config, output_dir)
    write_summary_workbook(results, config, output_dir)
    write_sample_results_csv(results, clearances_by_result, config, output_dir)
    if config.generate_html_report:
        generate_html_report(results, config, output_dir)
    print_engineering_conclusion(results, config)
    return results


def main() -> None:
    """Main entry point for the analysis workflow."""

    parser = argparse.ArgumentParser(description="Run the rotor-to-cover Monte Carlo clearance analysis")
    parser.add_argument("--input-file", default="example_input.csv")
    parser.add_argument("--sheet-name")
    parser.add_argument("--config-file", default="manual_input.json", help="Path to a JSON file with scenarios and limit_sets")
    parser.add_argument("--gasket-dist", action="append", default=[], help="name,mean,std")
    parser.add_argument("--pump-dist", action="append", default=[], help="name,mean,std")
    parser.add_argument("--spec-scenario", action="append", default=[], help="name,lower,upper")
    parser.add_argument("--iterations", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--use-manual-distributions", action="store_true")
    parser.add_argument("--analysis-method", default="method_b", choices=["method_a", "method_b"])
    parser.add_argument("--distribution-mode", default="normal", choices=["normal", "bootstrap"])
    args = parser.parse_args()

    spec_scenarios = []
    if args.spec_scenario:
        for raw_value in args.spec_scenario:
            parts = [item.strip() for item in raw_value.split(",")]
            if len(parts) != 3:
                raise ValueError("Each spec scenario must be given as name,lower,upper")
            spec_scenarios.append(SpecificationScenario(parts[0], float(parts[1]), float(parts[2])))
    else:
        spec_scenarios = [
            SpecificationScenario("Current limits", 0.20, 0.80),
            SpecificationScenario("Proposed limits", 0.048, 0.201),
        ]

    gasket_distributions = []
    if args.gasket_dist:
        for raw_value in args.gasket_dist:
            parts = [item.strip() for item in raw_value.split(",")]
            if len(parts) != 3:
                raise ValueError("Each gasket distribution must be given as name,mean,std")
            gasket_distributions.append(DistributionDefinition(parts[0], float(parts[1]), float(parts[2])))

    pump_distributions = []
    if args.pump_dist:
        for raw_value in args.pump_dist:
            parts = [item.strip() for item in raw_value.split(",")]
            if len(parts) != 3:
                raise ValueError("Each pump distribution must be given as name,mean,std")
            pump_distributions.append(DistributionDefinition(parts[0], float(parts[1]), float(parts[2])))

    if args.config_file:
        config = load_manual_config(Path(args.config_file))
        config.input_file = Path(args.input_file)
        config.output_dir = Path(args.output_dir)
        config.iterations = args.iterations
        config.seed = args.seed
        config.analysis_method = args.analysis_method
        config.distribution_mode = args.distribution_mode
        config.use_manual_distributions = True
    else:
        config = AnalysisConfig(
            input_file=Path(args.input_file),
            sheet_name=args.sheet_name,
            gasket_type_column="gasket_type",
            pump_population_column="pump_population",
            gasket_measurement_column="gasket_thickness_mm",
            pump_measurement_column="pump_depth_mm",
            gasket_units_column="gasket_units",
            pump_units_column="pump_units",
            gasket_measurement_unit="mm",
            pump_measurement_unit="mm",
            specification_scenarios=spec_scenarios,
            iterations=args.iterations,
            seed=args.seed,
            std_type="sample",
            analysis_method=args.analysis_method,
            distribution_mode=args.distribution_mode,
            exclude_extremes=False,
            extreme_exclusion_side="both",
            extreme_exclusion_count=0,
            output_dir=Path(args.output_dir),
            generate_html_report=True,
            generate_comparative_plot=True,
            use_manual_distributions=args.use_manual_distributions,
            gasket_distributions=gasket_distributions,
            pump_distributions=pump_distributions,
        )

    run_analysis(config)


if __name__ == "__main__":
    main()
