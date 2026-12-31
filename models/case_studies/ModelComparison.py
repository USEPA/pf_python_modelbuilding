"""Compare two RunDataset model configurations with repeated local CV."""

import ast
import hashlib
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.model_selection import KFold, StratifiedKFold
from utils import to_json_safe

from models.RunDataset import (
	RunDataset,
	RunParams,
)
from models.ModelToExcel import DataQuerier
import models.db_utilities.dataset_utilities_db as du
from models.db_utilities.raw_exp_data_db import ExpDataGetter
from util import predict_constants as pc

import logging
from logging import INFO, DEBUG, ERROR
import coloredlogs

custom_level_styles = {
    'debug': {'color': 'cyan'},
    'info': {'color': 'yellow'},
    'warning': {'color': 'red', 'bold': True},
    'error': {'color': 'white', 'background': 'red'},
}

level = INFO

coloredlogs.install(level=level, milliseconds=True, level_styles=custom_level_styles,
                    fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s (%(filename)s:%(lineno)d)')

RunConfiguration = Union[Mapping[str, object], RunParams]

# Constants for testing functions
AD_MEASURES = [
	pc.Applicability_Domain_TEST_Embedding_Euclidean,
	pc.Applicability_Domain_TEST_Fragment_Counts,
]

PHYSCHEM_PROPERTIES = [
	"HLC",
	"WS",
	"VP",
	"BP",
	"LogP",
	"MP"
]

DESCRIPTOR_SETS = {
	"WebTEST": "WebTEST-default",
	"Mordred": "Mordred-default",
	"ToxPrints": "ToxPrints-default",
	"RDKit": "RDKit-default",
	"PaDEL": "PaDEL-default"
}

# Hyperparameter sets
RF_HYPERPARAMETERS = {
	'estimator__max_features': ['sqrt', 'log2'],
	'estimator__min_impurity_decrease': [10 ** x for x in range(-5, 0)],
	'estimator__n_estimators': [10, 100, 250, 500]
}

XGB_HYPERPARAMETERS = {
	'estimator__n_estimators': [50, 100],
	'estimator__eta': [0.1, 0.2, 0.3],
    'estimator__gamma': [0, 1, 10],
	'estimator__max_depth': [3, 6, 9, 12],
    'estimator__min_child_weight': [1, 3, 5],
	'estimator__subsample': [0.5, 1]
}

# Dataset Names
KOC_DATASET = "KOC v2 modeling"
BCF_DATASET = "exp_prop_BCF_v1_modeling"
RBIODEG_DATASET = "exp_prop_RBIODEG_301F v1 modeling"
FISHTOX_DATASET = "ECOTOX_2024_12_12_96HR_Fish_LC50_v3a modeling"


class ModelComparison:
	"""Build and compare two model configurations on identical repeated CV folds.
    
	CV is generated locally from the configured dataset's base training portion,
	matching RunDataset's existing CV boundary while avoiding database split IDs.
	Binary targets use stratified folds; continuous targets use quantile-stratified
	folds when feasible and shuffled K-folds otherwise.
	"""

	def __init__(
		self,
		output_root: Optional[Path] = None,
		result_processors: Optional[list[Callable[[pd.DataFrame], pd.DataFrame]]] = None,
	) -> None:
		self.output_root = output_root
		self.result_processors = result_processors or []

	def compare(
		self,
		configuration_a: RunConfiguration,
		configuration_b: RunConfiguration,
		n_repeats: int = 10,
		n_splits: int = 5,
		random_state: int = 42,
		model_names: Optional[tuple[str, str]] = None,
		comparison_name: Optional[str] = None,
	) -> pd.DataFrame:
		"""Run repeated CV and write an explanatory Excel report and plots.

		Configuration mappings contain keyword arguments accepted by
		``RunDataset.generate_params``. Alternatively, callers may pass its
		``RunParams`` result. Both configurations must use the same dataset and
		source split. Different descriptor sets are restricted to their shared
		training chemicals before common folds are generated.
		"""
		if n_repeats < 1:
			raise ValueError("n_repeats must be at least 1")
		if n_splits < 2:
			raise ValueError("n_splits must be at least 2")

		runner = RunDataset()
		params_a = self._prepare_params(runner, configuration_a)
		params_b = self._prepare_params(runner, configuration_b, params_a)
		self._validate_configurations(params_a, params_b)
		logging.info(
			"Starting comparison for %s: %s vs %s (%d repeats, %d folds), (%s)",
			params_a.hyperparameters.dataset_name,
			params_a.hyperparameters.qsar_method,
			params_b.hyperparameters.qsar_method,
			n_repeats,
			n_splits,
			comparison_name or "Unnamed Comparison",
		)

		logging.info("Loading comparison training data")
		runner.query_dataframes(params_a)
		runner.query_dataframes(params_b)
		if params_a.df_training is None or params_b.df_training is None:
			raise ValueError("RunDataset did not provide both training dataframes")
		training_data_a, training_data_b = self._align_training_dataframes(
			[params_a.df_training, params_b.df_training]
		)
		training_data = training_data_a
		logging.info("Loaded %d training rows and %d columns", *training_data.shape)
		target = pd.to_numeric(training_data["Property"], errors="coerce")
		if len(training_data) < n_splits:
			raise ValueError(
				f"Cannot create {n_splits} folds from {len(training_data)} shared training chemicals"
			)
		is_binary = target.isin([0, 1]).all()
		if is_binary:
			class_counts = target.value_counts()
			if class_counts.min() < n_splits:
				raise ValueError(
					f"Cannot create {n_splits} balanced folds: each binary class must "
					"contain at least n_splits records"
				)

		default_name_a = params_a.hyperparameters.qsar_method
		default_name_b = params_b.hyperparameters.qsar_method
		if default_name_a == default_name_b:
			default_name_a = f"{default_name_a}_A"
			default_name_b = f"{default_name_b}_B"
		labels = model_names or (default_name_a, default_name_b)
		if labels[0] == labels[1]:
			raise ValueError("model_names must contain two distinct names")
		results: list[dict[str, object]] = []
		cache_path = self._make_cache_path(params_a.hyperparameters.dataset_name)
		cache = self._load_run_cache(cache_path)
		cache_configurations = [self._configuration_cache_data(params) for params in (params_a, params_b)]
		training_fingerprints = [
			self._training_fingerprint(frame) for frame in (training_data_a, training_data_b)
		]
		for repeat in range(n_repeats):
			seed = random_state + repeat
			if is_binary:
				splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
				splits = splitter.split(training_data, target)
			else:
				target_bins = self._balanced_regression_bins(target, n_splits)
				if target_bins is None:
					splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
					splits = splitter.split(training_data)
				else:
					splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
					splits = splitter.split(training_data, target_bins)

			for fold, (train_indices, test_indices) in enumerate(splits, start=1):
				fold_training_data = [
					frame.iloc[train_indices].copy()
					for frame in (training_data_a, training_data_b)
				]
				fold_prediction_data = [
					frame.iloc[test_indices].copy()
					for frame in (training_data_a, training_data_b)
				]
				fold_training = fold_training_data[0]
				fold_prediction = fold_prediction_data[0]
				logging.info(
					"Evaluating repeat %d/%d, fold %d/%d (%d train, %d test rows)\n\t(%s)",
					repeat + 1,
					n_repeats,
					fold,
					n_splits,
					len(fold_training),
					len(fold_prediction),
					comparison_name,
				)
				for (
					label,
					params,
					cache_configuration,
					training_fingerprint,
					model_training,
					model_prediction,
				) in zip(
					labels,
					(params_a, params_b),
					cache_configurations,
					training_fingerprints,
					fold_training_data,
					fold_prediction_data,
				):
					configuration_key, configuration_data = cache_configuration
					logging.debug("Building %s for repeat %d, fold %d", label, repeat + 1, fold)
					row: dict[str, object] = {
						"model": label,
						"repeat": repeat + 1,
						"fold": fold,
						"random_state": seed,
						"training_size": len(fold_training),
						"test_size": len(fold_prediction),
					}
					cached_statistics = self._get_cached_fold(
						cache,
						configuration_key,
						seed,
						fold,
						n_splits,
						training_fingerprint,
						len(fold_training),
						len(fold_prediction),
					)
					if cached_statistics is not None:
						logging.info("Reusing cached %s results for seed %d, fold %d", label, seed, fold)
						row.update(cached_statistics)
					else:
						statistics = self._evaluate_fold(
							runner,
							params,
							model_training,
							model_prediction,
							is_binary,
							n_splits,
						)
						row.update(statistics)
						self._store_cached_fold(
							cache,
							cache_path,
							configuration_key,
							configuration_data,
							seed,
							fold,
							n_splits,
							training_fingerprint,
							len(fold_training),
							len(fold_prediction),
							statistics,
						)
					results.append(row)

		results_df = self.process_results(pd.DataFrame(results))
		output_dir = self._make_output_dir(params_a.hyperparameters.dataset_name, comparison_name)
		logging.info("Saving comparison outputs to %s", output_dir.resolve())
		configuration_details = (
			self._format_configuration(configuration_a, params_a),
			self._format_configuration(configuration_b, params_b),
		)
		self.save_results(
			results_df,
			output_dir,
			labels,
			params_a.hyperparameters.dataset_name,
			configuration_details,
			n_repeats,
			n_splits,
		)
		logging.info("Comparison complete: %d result rows saved to %s", len(results_df), output_dir.resolve())
		return results_df

	def build_configurations(
		self,
		configurations: Sequence[RunConfiguration],
		n_repeats: int = 10,
		n_splits: int = 5,
		random_state: int = 42,
	) -> pd.DataFrame:
		"""Build configurations on repeated local CV and save fold outputs to JSON.

		Each configuration uses the same folds and the same cache format as
		``compare``. No pairwise reports or plots are generated.
		"""
		if not configurations:
			raise ValueError("At least one configuration is required")
		if n_repeats < 1:
			raise ValueError("n_repeats must be at least 1")
		if n_splits < 2:
			raise ValueError("n_splits must be at least 2")

		runner = RunDataset()
		params = [self._prepare_params(runner, configurations[0])]
		params.extend(
			self._prepare_params(runner, configuration, params[0])
			for configuration in configurations[1:]
		)
		for candidate in params[1:]:
			self._validate_configurations(params[0], candidate)

		logging.info(
			"Building %d configurations for %s (%d repeats, %d folds)",
			len(params),
			params[0].hyperparameters.dataset_name,
			n_repeats,
			n_splits,
		)
		logging.info("Loading comparison training data")
		for candidate in params:
			runner.query_dataframes(candidate)
		if any(candidate.df_training is None for candidate in params):
			raise ValueError("RunDataset did not provide every configuration's training dataframe")
		training_dataframes = self._align_training_dataframes(
			[candidate.df_training for candidate in params if candidate.df_training is not None]
		)
		training_data = training_dataframes[0]
		logging.info("Loaded %d training rows and %d columns", *training_data.shape)
		target = pd.to_numeric(training_data["Property"], errors="coerce")
		if len(training_data) < n_splits:
			raise ValueError(
				f"Cannot create {n_splits} folds from {len(training_data)} shared training chemicals"
			)
		is_binary = target.isin([0, 1]).all()
		if is_binary:
			class_counts = target.value_counts()
			if class_counts.min() < n_splits:
				raise ValueError(
					f"Cannot create {n_splits} balanced folds: each binary class must "
					"contain at least n_splits records"
				)

		labels: list[str] = []
		label_counts: dict[str, int] = {}
		for candidate in params:
			base_label = candidate.hyperparameters.qsar_method
			label_counts[base_label] = label_counts.get(base_label, 0) + 1
			labels.append(
				base_label if label_counts[base_label] == 1
				else f"{base_label}_{label_counts[base_label]}"
			)

		cache_path = self._make_cache_path(params[0].hyperparameters.dataset_name)
		cache = self._load_run_cache(cache_path)
		cache_configurations = [self._configuration_cache_data(candidate) for candidate in params]
		training_fingerprints = [
			self._training_fingerprint(frame) for frame in training_dataframes
		]
		results: list[dict[str, object]] = []		
		for repeat in range(n_repeats):
			seed = random_state + repeat
			if is_binary:
				splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
				splits = splitter.split(training_data, target)
			else:
				target_bins = self._balanced_regression_bins(target, n_splits)
				if target_bins is None:
					splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
					splits = splitter.split(training_data)
				else:
					splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
					splits = splitter.split(training_data, target_bins)

			for fold, (train_indices, test_indices) in enumerate(splits, start=1):
				fold_training_data = [
					frame.iloc[train_indices].copy() for frame in training_dataframes
				]
				fold_prediction_data = [
					frame.iloc[test_indices].copy() for frame in training_dataframes
				]
				fold_training = fold_training_data[0]
				fold_prediction = fold_prediction_data[0]
				logging.info(
					"Evaluating repeat %d/%d, fold %d/%d (%d train, %d test rows)",
					repeat + 1,
					n_repeats,
					fold,
					n_splits,
					len(fold_training),
					len(fold_prediction),
				)
				for (
					label,
					candidate,
					cache_configuration,
					training_fingerprint,
					fold_training,
					fold_prediction,
				) in zip(
					labels,
					params,
					cache_configurations,
					training_fingerprints,
					fold_training_data,
					fold_prediction_data,
				):
					configuration_key, configuration_data = cache_configuration
					logging.debug("Building %s for repeat %d, fold %d", label, repeat + 1, fold)
					row: dict[str, object] = {
						"model": label,
						"repeat": repeat + 1,
						"fold": fold,
						"random_state": seed,
						"training_size": len(fold_training),
						"test_size": len(fold_prediction),
					}
					cached_statistics = self._get_cached_fold(
						cache,
						configuration_key,
						seed,
						fold,
						n_splits,
						training_fingerprint,
						len(fold_training),
						len(fold_prediction),
					)
					if cached_statistics is not None:
						logging.info("Reusing cached %s results for seed %d, fold %d", label, seed, fold)
						row.update(cached_statistics)
					else:
						cached_statistics = self._evaluate_fold(
							runner,
							candidate,
							fold_training,
							fold_prediction,
							is_binary,
							n_splits,
						)
						row.update(cached_statistics)
						self._store_cached_fold(
							cache,
							cache_path,
							configuration_key,
							configuration_data,
							seed,
							fold,
							n_splits,
							training_fingerprint,
							len(fold_training),
							len(fold_prediction),
							cached_statistics,
						)
					results.append(row)

		return self.process_results(pd.DataFrame(results))

	def summarize_results(
		self,
		filters: Optional[
			Dict[str, Union[str, bool, Sequence[Union[str, bool]]]]
		] = None,
		baseline: Optional[
			Dict[str, Union[str, bool]]
		] = None,
		summary_filename: Optional[Union[str, Path]] = None,
		summary_statistic: str = "MAE_Test",
	) -> pd.DataFrame:
		"""Combine comparison reports into metric and configuration-comparison sheets.

		Filters are combined with AND; each value may be a scalar or a sequence
		of accepted values for that summary column. The comparison sheet aggregates
		the selected statistic's mean scores across datasets.
		"""
		if not isinstance(summary_statistic, str) or not summary_statistic:
			raise ValueError("summary_statistic must be a non-empty string")

		root = self._model_comparisons_root()
		summary_columns = [
			"Dataset",
			"Average Standard Deviation of Property Value",
			"QSAR Method",
			"Descriptor Set",
			"Feature Selection",
			"Additional Hyperparameter Set",
			"Metric",
			"Available Fold Scores",
			"Mean Score",
			"Normalized Mean Score",
			"Standard Deviation",
			"Median Score",
			"Minimum Score",
			"Maximum Score",
		]
		normalized_filters: Dict[str, Sequence[Union[str, bool]]] = {}
		if filters is not None:
			unknown_columns = set(filters).difference(summary_columns)
			if unknown_columns:
				raise ValueError(
					f"Filters must use summary columns; unknown columns: "
					f"{sorted(unknown_columns)}"
				)
			for column, filter_values in filters.items():
				if isinstance(filter_values, (str, bool)):
					values = (filter_values,)
				elif isinstance(filter_values, Sequence):
					values = tuple(filter_values)
				else:
					raise TypeError(
						f"Filter for {column!r} must be a string, Boolean, or sequence "
						"of strings and Booleans"
					)
				if not all(isinstance(value, (str, bool)) for value in values):
					raise TypeError(
						f"Filter for {column!r} must contain only strings and Booleans"
					)
				normalized_filters[column] = values

		baseline_columns: set[str] = {
			"QSAR Method",
			"Descriptor Set",
			"Feature Selection",
			"Additional Hyperparameter Set",
		}
		normalized_baseline: Dict[str, Union[str, bool]] = {}
		if baseline is not None:
			unknown_columns = set(baseline).difference(baseline_columns)
			if unknown_columns:
				raise ValueError(
					f"Baseline must use baseline columns; unknown columns: "
					f"{sorted(unknown_columns)}"
				)
			
			normalized_baseline["QSAR Method"] = baseline.get("QSAR Method", "rf")
			normalized_baseline["Descriptor Set"] = baseline.get("Descriptor Set", "WebTEST-default")
			normalized_baseline["Feature Selection"] = baseline.get("Feature Selection", False)
			normalized_baseline["Additional Hyperparameter Set"] = baseline.get("Additional Hyperparameter Set", False)

			if not isinstance(normalized_baseline["QSAR Method"], str):
				raise TypeError("Baseline QSAR Method must be a string")
			if not isinstance(normalized_baseline["Descriptor Set"], str):
				raise TypeError("Baseline Descriptor Set must be a string")
			if not isinstance(normalized_baseline["Feature Selection"], bool):
				raise TypeError("Baseline Feature Selection must be a Boolean")
			if not isinstance(normalized_baseline["Additional Hyperparameter Set"], bool):
				raise TypeError("Baseline Additional Hyperparameter Set must be a Boolean")

		summary_rows: list[dict[str, object]] = []
		dataset_average_std: dict[str, float] = {}

		for report_path in sorted(root.rglob("model_comparison.xlsx")):
			with pd.ExcelFile(report_path) as workbook:
				required_sheets = {"Comparison Summary", "Model Summary"}
				if not required_sheets.issubset(workbook.sheet_names):
					logging.warning(
						"Skipping incomplete model-comparison report %s: missing required worksheets",
						report_path,
					)
					continue
				comparison_summary = pd.read_excel(
					workbook, sheet_name="Comparison Summary", header=None
				)
				model_summary = pd.read_excel(workbook, sheet_name="Model Summary")

			if comparison_summary.shape[0] < 7 or comparison_summary.shape[1] < 2:
				logging.warning("Skipping malformed model-comparison report %s", report_path)
				continue
			dataset_name = comparison_summary.iat[3, 1]
			configuration_details = [
				comparison_summary.iat[5, 1],
				comparison_summary.iat[6, 1],
			]
			if not isinstance(dataset_name, str) or not all(
				isinstance(details, str) for details in configuration_details
			):
				logging.warning("Skipping model-comparison report with missing metadata: %s", report_path)
				continue
			if not {"Model", "Metric"}.issubset(model_summary.columns):
				logging.warning("Skipping model-comparison report with invalid summary sheet: %s", report_path)
				continue

			model_names = model_summary["Model"].drop_duplicates().tolist()
			if len(model_names) != len(configuration_details):
				logging.warning(
					"Skipping model-comparison report with mismatched configurations and model summaries: %s",
					report_path,
				)
				continue

			if dataset_name not in dataset_average_std:
				dataset_average_std[dataset_name] = self._get_dataset_average_std(dataset_name)
			average_std = dataset_average_std[dataset_name]
			for configuration_index, (model_name, details) in enumerate(
				zip(model_names, configuration_details)
			):
				metadata = self._parse_configuration_metadata(details)
				if (
					metadata["additional_hyperparameters"] is None
					and configuration_index == 1
					and "hyperparameter" in report_path.parent.name.lower()
				):
					metadata["additional_hyperparameters"] = True
				if metadata["additional_hyperparameters"] is None:
					metadata["additional_hyperparameters"] = False
				model_rows = model_summary.loc[model_summary["Model"] == model_name]
				for _, statistics in model_rows.iterrows():
					row: dict[str, object] = {
						"Dataset": dataset_name,
						"Average Standard Deviation of Property Value": average_std,
						"Comparison": report_path.parent.name,
						"QSAR Method": metadata["qsar_method"],
						"Descriptor Set": metadata["descriptor_set_name"],
						"Feature Selection": metadata["feature_selection"],
						"Additional Hyperparameter Set": metadata["additional_hyperparameters"],
					}
					row.update({
						column: statistics[column]
						for column in model_summary.columns
						if column != "Model"
					})
					summary_rows.append(row)

		summary = pd.DataFrame(summary_rows, columns=summary_columns)
		available_statistics = set(summary["Metric"].dropna())
		if available_statistics and summary_statistic not in available_statistics:
			raise ValueError(
				f"summary_statistic {summary_statistic!r} is not available; "
				f"available statistics: {sorted(available_statistics)}"
			)
		for column, values in normalized_filters.items():
			summary = summary.loc[summary[column].isin(values)]
		unique_columns = [
			"Dataset",
			"QSAR Method",
			"Descriptor Set",
			"Feature Selection",
			"Additional Hyperparameter Set",
			"Metric",
		]
		summary = (
			summary.sort_values("Available Fold Scores", ascending=False, kind="stable")
			.drop_duplicates(subset=unique_columns, keep="first")
			.reset_index(drop=True)
		)
		summary.sort_values(
			by=["Dataset", "QSAR Method", "Descriptor Set", "Feature Selection", "Additional Hyperparameter Set", "Metric"],
			ascending=[True, True, True, True, True, True],
			kind="stable",
			inplace=True,
		)

		baseline_mask = (
			summary["QSAR Method"].eq(normalized_baseline.get("QSAR Method", "rf"))
			& summary["Descriptor Set"].eq(normalized_baseline.get("Descriptor Set", "WebTEST-default"))
			& summary["Feature Selection"].eq(normalized_baseline.get("Feature Selection", False))
			& summary["Additional Hyperparameter Set"].eq(normalized_baseline.get("Additional Hyperparameter Set", False))
		)
		baseline_scores = {
			(dataset, metric): score
			for dataset, metric, score in zip(
				summary.loc[baseline_mask, "Dataset"],
				summary.loc[baseline_mask, "Metric"],
				summary.loc[baseline_mask, "Mean Score"],
			)
		}
		normalized_scores: list[float] = []
		missing_baselines: set[tuple[object, object]] = set()
		zero_baselines: set[tuple[object, object]] = set()
		for dataset, metric, mean_score in zip(
			summary["Dataset"], summary["Metric"], summary["Mean Score"]
		):
			key = (dataset, metric)
			baseline_score = baseline_scores.get(key)
			if baseline_score is None or pd.isna(baseline_score):
				missing_baselines.add(key)
				normalized_scores.append(float("nan"))
			elif baseline_score == 0:
				zero_baselines.add(key)
				normalized_scores.append(float("nan"))
			elif pd.isna(mean_score):
				normalized_scores.append(float("nan"))
			else:
				normalized_scores.append(mean_score / baseline_score)
		summary["Normalized Mean Score"] = normalized_scores
		for dataset, metric in sorted(missing_baselines):
			logging.warning(
				"No %s/%s baseline score is available for dataset %s and metric %s with filters %s; cannot normalize scores",
				normalized_baseline.get("QSAR Method", "rf"),
				normalized_baseline.get("Descriptor Set", "WebTEST-default"),
				dataset,
				metric,
				tuple(normalized_baseline.items()),
			)
		for dataset, metric in sorted(zero_baselines):
			logging.warning(
				"Cannot normalize scores for dataset %s and metric %s because the baseline is zero",
				dataset,
				metric,
			)

		configuration_columns = [
			"QSAR Method",
			"Descriptor Set",
			"Feature Selection",
			"Additional Hyperparameter Set",
		]
		comparison_columns = [
			*configuration_columns,
			"Average Ranking",
			"Best Dataset Count",
			f"Average {summary_statistic}",
			f"Median {summary_statistic}",
		]
		selected_scores = summary.loc[
			summary["Metric"].eq(summary_statistic),
			["Dataset", *configuration_columns, "Mean Score"],
		]
		dataset_scores = (
			selected_scores.groupby(
				["Dataset", *configuration_columns],
				as_index=False,
				sort=False,
				dropna=False,
			)["Mean Score"]
			.mean()
		)
		lower_is_better = any(
			name in summary_statistic.upper()
			for name in ("MAE", "MSE", "RMSE", "ERROR", "LOSS")
		)
		dataset_configuration_counts = dataset_scores.groupby("Dataset")[
			"Mean Score"
		].transform("count")
		dataset_ranks = dataset_scores.groupby("Dataset")["Mean Score"].rank(
			method="average", ascending=lower_is_better
		)
		dataset_scores["Ranking"] = dataset_ranks
		best_scores = dataset_scores.groupby("Dataset", sort=False)[
			"Mean Score"
		].transform("min" if lower_is_better else "max")
		dataset_scores["Best Dataset Count"] = dataset_scores["Mean Score"].eq(
			best_scores
		)
		comparison_summary = (
			dataset_scores.groupby(
				configuration_columns, as_index=False, sort=False, dropna=False
			)
			.agg(
				**{"Average Ranking": ("Ranking", "mean")},
				**{
					f"Average {summary_statistic}": ("Mean Score", "mean"),
					f"Median {summary_statistic}": ("Mean Score", "median"),
				}
			)
			.merge(
				dataset_scores.loc[dataset_scores["Best Dataset Count"]]
				.groupby(configuration_columns, as_index=False, sort=False, dropna=False)
				.agg(**{"Best Dataset Count": ("Dataset", "nunique")}),
				on=configuration_columns,
				how="left",
			)
		)
		comparison_summary["Best Dataset Count"] = (
			comparison_summary["Best Dataset Count"].fillna(0).astype(int)
		)
		comparison_summary = comparison_summary.loc[:, comparison_columns]
		comparison_summary.sort_values(
			[
				"Average Ranking",
				"Best Dataset Count",
				f"Average {summary_statistic}",
			],
			ascending=[True, False, lower_is_better],
			kind="stable",
			inplace=True,
		)

		root.mkdir(parents=True, exist_ok=True)
		output_path = root / f"{summary_filename or 'summary'}.xlsx"
		summary_sheets = [("Average Performance", comparison_summary)] + [
			(str(metric), metric_summary.drop(columns=["Metric"]))
			for metric, metric_summary in summary.groupby("Metric", sort=False, dropna=False)
		]
		if not summary_sheets:
			summary_sheets = [("Summary", summary.drop(columns=["Metric"]))]
		with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
			header_format = writer.book.add_format({
				"bold": True,
				"bg_color": "#D9EAF7",
				"border": 1,
				"text_wrap": True,
				"valign": "vcenter",
			})
			for sheet_name, metric_summary in summary_sheets:
				metric_summary.to_excel(writer, sheet_name=sheet_name, index=False)
				worksheet = writer.sheets[sheet_name]
				worksheet.freeze_panes(1, 0)
				worksheet.autofilter(
					0, 0, max(len(metric_summary), 1), len(metric_summary.columns) - 1
				)
				for column_index, column in enumerate(metric_summary.columns):
					if len(metric_summary):
						content_width = metric_summary[column].astype(str).map(len).max()
					else:
						content_width = 0
					width = min(max(len(str(column)), content_width) + 2, 42)
					worksheet.set_column(column_index, column_index, max(width, 12))
				worksheet.set_row(0, 32, header_format)
		logging.info("Saved model-comparison summary with %d rows to %s", len(summary), output_path)
		return summary

	@staticmethod
	def _get_dataset_average_std(dataset_name: str) -> float:
		"""Get the average within-chemical target standard deviation for a dataset."""
		try:
			session = DataQuerier.getSession()
			dataset_info = du.get_dataset_details(session, dataset_name)
			property_name = dataset_info.get("property_name")
			if not isinstance(property_name, str) or not property_name:
				logging.warning(
					"No property name is available for dataset %s", dataset_name
				)
				return float("nan")
			df_pv, _ = ExpDataGetter().get_mapped_property_values(
				session,
				dataset_name,
				4,
				duplicate_strategy="id_suffix",
			)
			return DataQuerier.get_average_within_chemical_std(
				df_pv,
				property_name=property_name,
			)
		except Exception:
			logging.exception(
				"Could not calculate average within-chemical standard deviation for dataset %s",
				dataset_name,
			)
			return float("nan")

	def process_results(self, results: pd.DataFrame) -> pd.DataFrame:
		"""Apply configured result transformations; override to add analyses."""
		processed = results.copy()
		for processor in self.result_processors:
			processed = processor(processed)
		return processed

	def save_results(
		self,
		results: pd.DataFrame,
		output_dir: Path,
		model_names: tuple[str, str],
		dataset_name: str,
		configuration_details: tuple[str, str],
		n_repeats: int,
		n_splits: int,
	) -> None:
		"""Write an Excel report and metric distribution plots to the output folder."""
		output_dir.mkdir(parents=True, exist_ok=True)
		metric_columns = [
			column for column in results.select_dtypes(include=[np.number]).columns
			if column not in {"repeat", "fold", "random_state", "training_size", "test_size"}
		]
		model_summary = self._build_summary(results, metric_columns)
		paired_differences = self._build_paired_differences(results, metric_columns, model_names)
		paired_summary = self._build_paired_summary(
			results, paired_differences, metric_columns, model_names, n_splits
		)
		self._write_excel_report(
			results,
			model_summary,
			paired_differences,
			paired_summary,
			output_dir / "model_comparison.xlsx",
			dataset_name,
			model_names,
			configuration_details,
			n_repeats,
			n_splits,
		)
		self._write_metric_plots(results, metric_columns, model_names, output_dir)

	@staticmethod
	def _format_configuration(configuration: RunConfiguration, params: RunParams) -> str:
		if isinstance(configuration, Mapping):
			values = dict(configuration)
			has_additional_hyperparameters = bool(configuration.get("hyperparameters"))
		else:
			values = vars(params.hyperparameters)
			has_additional_hyperparameters = bool(params.hyperparameters.hyperparameter_grid)
		dataset_name = getattr(params.hyperparameters, "dataset_name", "")
		qsar_method = getattr(params.hyperparameters, "qsar_method", "")
		values.setdefault("dataset_name", dataset_name)
		values.setdefault("qsar_method", qsar_method)
		values.setdefault(
			"descriptor_set_name",
			getattr(params.hyperparameters, "descriptor_set_name", "WebTEST-default"),
		)
		feature_selection = getattr(params.hyperparameters, "feature_selection", None)
		if feature_selection is None:
			feature_selection = qsar_method not in {"gcm", "svm"}
		values.setdefault("feature_selection", feature_selection)
		values["additional_hyperparameters"] = has_additional_hyperparameters
		excluded = {"engine", "session", "df_training", "df_prediction", "df_external"}
		display_values = []
		for key, value in values.items():
			if key in excluded or isinstance(value, pd.DataFrame):
				continue
			if value is None or isinstance(value, (str, bool, int, float, list, tuple)):
				display_values.append(f"{key}={value!r}")
		return "; ".join(display_values) or params.hyperparameters.qsar_method

	@staticmethod
	def _configuration_detail_value(details: str, key: str) -> Optional[object]:
		match = re.search(
			rf"(?:^|;\s*){re.escape(key)}=(.*?)(?=;\s*[A-Za-z_]\w*=|$)",
			details,
		)
		if match is None:
			return None
		raw_value = match.group(1).strip()
		try:
			return ast.literal_eval(raw_value)
		except (SyntaxError, ValueError):
			return raw_value

	@classmethod
	def _parse_configuration_metadata(cls, details: str) -> dict[str, object]:
		qsar_method = cls._configuration_detail_value(details, "qsar_method")
		descriptor_set_name = cls._configuration_detail_value(details, "descriptor_set_name")
		feature_selection = cls._configuration_detail_value(details, "feature_selection")
		additional_hyperparameters = cls._configuration_detail_value(
			details, "additional_hyperparameters"
		)

		if feature_selection is None:
			feature_selection = qsar_method not in {"gcm", "svm"}
		if descriptor_set_name is None:
			descriptor_set_name = "WebTEST-default"
		if not isinstance(additional_hyperparameters, bool):
			hyperparameters = cls._configuration_detail_value(details, "hyperparameters")
			hyperparameter_grid = cls._configuration_detail_value(details, "hyperparameter_grid")
			if hyperparameters is not None:
				additional_hyperparameters = hyperparameters not in ({}, [], "")
			elif hyperparameter_grid is not None:
				additional_hyperparameters = hyperparameter_grid not in ({}, [], "")
			else:
				additional_hyperparameters = None

		return {
			"qsar_method": qsar_method if isinstance(qsar_method, str) else "",
			"descriptor_set_name": descriptor_set_name,
			"feature_selection": bool(feature_selection),
			"additional_hyperparameters": additional_hyperparameters,
		}

	def _prepare_params(
		self,
		runner: RunDataset,
		configuration: RunConfiguration,
		shared_params: Optional[RunParams] = None,
	) -> RunParams:
		if isinstance(configuration, RunParams):
			return replace(configuration, cross_validate=False, write_to_db=False,
				write_excel_files=False, write_results_dict=False,
				dataset_name_ext=None, df_external=None, df_prediction_ext=None)

		config = dict(configuration)
		if shared_params is not None:
			config.setdefault("engine", shared_params.engine)
			config.setdefault("session", shared_params.session)
		config["cross_validate"] = False
		config["write_to_db"] = False
		config["write_excel_files"] = False
		config["write_results_dict"] = False
		config["dataset_name_ext"] = None
		config["df_external"] = None
		params = runner.generate_params(**config)
		params.dataset_name_ext = None
		params.df_external = None
		params.df_prediction_ext = None
		return params

	@staticmethod
	def _validate_configurations(params_a: RunParams, params_b: RunParams) -> None:
		required_equal = ("dataset_name", "splitting_name")
		for field_name in required_equal:
			value_a = getattr(params_a.hyperparameters, field_name)
			value_b = getattr(params_b.hyperparameters, field_name)
			if value_a != value_b:
				raise ValueError(f"Both configurations must use the same {field_name}")

	@staticmethod
	def _align_training_dataframes(
		training_dataframes: Sequence[pd.DataFrame],
	) -> list[pd.DataFrame]:
		"""Align descriptor-specific dataframes to the first frame's shared IDs."""
		if not training_dataframes:
			raise ValueError("At least one training dataframe is required")
		for training_data in training_dataframes:
			if training_data.empty:
				raise ValueError("RunDataset did not provide a non-empty training dataframe")
			if "ID" not in training_data.columns:
				raise ValueError("Training dataframe must contain an 'ID' column")
			if training_data["ID"].isna().any():
				raise ValueError("Training dataframe IDs must not be missing")
			if training_data["ID"].duplicated().any():
				raise ValueError("Training dataframe IDs must be unique")
			if "Property" not in training_data.columns:
				raise ValueError("Training dataframe must contain a 'Property' target column")

		shared_ids = pd.Index(training_dataframes[0]["ID"])
		for training_data in training_dataframes[1:]:
			shared_ids = shared_ids[shared_ids.isin(training_data["ID"])]
		if shared_ids.empty:
			raise ValueError("Training dataframes do not share any chemical IDs")

		aligned_dataframes = [
			training_data.set_index("ID", drop=False).loc[shared_ids].reset_index(drop=True)
			for training_data in training_dataframes
		]
		targets = [
			pd.to_numeric(training_data["Property"], errors="coerce")
			for training_data in aligned_dataframes
		]
		if any(target.isna().any() for target in targets):
			raise ValueError("Training target contains missing or non-numeric values")
		if any(not np.array_equal(targets[0].to_numpy(), target.to_numpy()) for target in targets[1:]):
			raise ValueError("Training target values differ for shared chemical IDs")
		return aligned_dataframes

	def _evaluate_fold(
		self,
		runner: RunDataset,
		params: RunParams,
		fold_training: pd.DataFrame,
		fold_prediction: pd.DataFrame,
		is_binary: bool,
		n_splits: int,
	) -> dict[str, object]:
		fold_params = replace(
			params,
			embedding=list(params.embedding) if params.embedding is not None else None,
		)
		fold_params.df_training = fold_training.reset_index(drop=True)
		fold_params.df_prediction = fold_prediction.reset_index(drop=True)
		fold_params.df_cv_dict = None
		fold_params.dataset_name_ext = None
		fold_params.df_external = None
		fold_params.df_prediction_ext = None
		fold_params.cv = n_splits
		fold_params.is_binary = is_binary
		fold_params.cross_validate = False

		runner.apply_outlier_filtering(fold_params)
		runner.setup_logp_martin(fold_params)
		runner.run_feature_selection(fold_params)
		runner.run_model_building(fold_params)
		runner.run_post_build_feature_selection(fold_params)
		runner.run_applicability_domain(fold_params)
		runner.extract_ad_stats(fold_params)
		return fold_params.test_stats.copy() | fold_params.ad_stats

	@staticmethod
	def _balanced_regression_bins(target: pd.Series, n_splits: int) -> Optional[pd.Series]:
		max_bins = min(10, len(target) // n_splits)
		for bin_count in range(max_bins, 1, -1):
			bins = pd.qcut(target, q=bin_count, labels=False, duplicates="drop")
			counts = bins.value_counts()
			if len(counts) > 1 and counts.min() >= n_splits:
				return bins
		return None

	@staticmethod
	def _build_summary(results: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
		summary_rows: list[dict[str, object]] = []
		for model_name, group in results.groupby("model", sort=False):
			for metric in metrics:
				values = pd.to_numeric(group[metric], errors="coerce").dropna()
				summary_rows.append({
					"model": model_name,
					"metric": metric,
					"count": int(values.count()),
					"mean": values.mean(),
					"std": values.std(),
					"median": values.median(),
					"min": values.min(),
					"max": values.max(),
				})
		return pd.DataFrame(summary_rows)

	@staticmethod
	def _build_paired_differences(
		results: pd.DataFrame,
		metrics: list[str],
		model_names: tuple[str, str],
	) -> pd.DataFrame:
		keys = ["repeat", "fold"]
		paired = results.pivot(index=keys, columns="model", values=metrics)
		difference_rows: list[dict[str, object]] = []
		for metric in metrics:
			if (metric, model_names[0]) not in paired or (metric, model_names[1]) not in paired:
				continue
			score_a = paired[(metric, model_names[0])]
			score_b = paired[(metric, model_names[1])]
			differences = score_b - score_a
			for (repeat, fold), difference in differences.items():
				difference_rows.append({
					"repeat": repeat,
					"fold": fold,
					"metric": metric,
					f"Score - {model_names[0]}": score_a.loc[(repeat, fold)],
					f"Score - {model_names[1]}": score_b.loc[(repeat, fold)],
					f"Difference ({model_names[1]} - {model_names[0]})": difference,
				})
		return pd.DataFrame(difference_rows)

	@classmethod
	def _build_paired_summary(
		cls,
		results: pd.DataFrame,
		paired_differences: pd.DataFrame,
		metrics: list[str],
		model_names: tuple[str, str],
		n_splits: int,
		alpha: float = 0.05,
	) -> pd.DataFrame:
		rows: list[dict[str, object]] = []
		difference_column = f"Difference ({model_names[1]} - {model_names[0]})"
		fold_ratio = (results[["repeat", "fold", "test_size", "training_size"]]
			.drop_duplicates(["repeat", "fold"])
			.assign(ratio=lambda frame: frame["test_size"] / frame["training_size"])
			["ratio"].mean())
		for metric in metrics:
			metric_differences = paired_differences.loc[
				paired_differences["metric"] == metric, difference_column
			].dropna()
			if metric_differences.empty:
				continue
			paired_metric = paired_differences.loc[
				paired_differences["metric"] == metric
			].dropna(subset=[difference_column])
			score_a = pd.to_numeric(paired_metric[f"Score - {model_names[0]}"], errors="coerce").dropna()
			score_b = pd.to_numeric(paired_metric[f"Score - {model_names[1]}"], errors="coerce").dropna()
			differences = pd.to_numeric(metric_differences, errors="coerce").dropna()
			count = len(differences)
			mean_difference = float(differences.mean())
			std_difference = float(differences.std(ddof=1)) if count > 1 else float("nan")
			correction = (1 / count) + fold_ratio if count else float("nan")
			standard_error = float(np.sqrt(correction * std_difference ** 2)) if count > 1 else float("nan")
			if count < 2:
				t_statistic, p_value = float("nan"), float("nan")
				ci_lower, ci_upper = float("nan"), float("nan")
			elif standard_error > 0:
				t_statistic = mean_difference / standard_error
				p_value = float(2 * student_t.sf(abs(t_statistic), df=count - 1))
				critical_value = float(student_t.ppf(1 - alpha / 2, df=count - 1))
				ci_lower = mean_difference - critical_value * standard_error
				ci_upper = mean_difference + critical_value * standard_error
			elif mean_difference == 0:
				t_statistic, p_value = 0.0, 1.0
				ci_lower, ci_upper = 0.0, 0.0
			else:
				t_statistic, p_value = float(np.sign(mean_difference) * np.inf), 0.0
				ci_lower, ci_upper = mean_difference, mean_difference
			significant = p_value < alpha
			direction = cls._metric_direction(metric)
			if count < 2:
				conclusion = "Insufficient paired folds to test significance"
			elif not significant:
				conclusion = "No statistically significant difference"
			elif direction == "higher":
				conclusion = f"{model_names[1] if mean_difference > 0 else model_names[0]} performs better"
			elif direction == "lower":
				conclusion = f"{model_names[1] if mean_difference < 0 else model_names[0]} performs better"
			else:
				conclusion = "Statistically significant difference; metric direction is not ranked"
			rows.append({
				"Metric": metric,
				"Model A": model_names[0],
				"Mean Score - Model A": float(score_a.mean()) if not score_a.empty else float("nan"),
				"Model B": model_names[1],
				"Mean Score - Model B": float(score_b.mean()) if not score_b.empty else float("nan"),
				"Mean Difference (B - A)": mean_difference,
				"Std. Dev. of Differences": std_difference,
				"Paired Folds": count,
				"Fold/Test-to-Train Ratio": fold_ratio if pd.notna(fold_ratio) else 1 / (n_splits - 1),
				"Corrected Standard Error": standard_error,
				"Corrected 95% CI Lower": ci_lower,
				"Corrected 95% CI Upper": ci_upper,
				"t Statistic": t_statistic,
				"Degrees of Freedom": count - 1,
				"p-value (corrected paired t-test)": p_value,
				f"Significant at alpha={alpha:.2f}": significant,
				"Metric Direction": f"{direction}-is-better" if direction else "not ranked",
				"Conclusion": conclusion,
			})
		return pd.DataFrame(rows)

	@staticmethod
	def _metric_direction(metric: str) -> Optional[str]:
		name = metric.lower()
		if any(token in name for token in ("mae", "rmse", "mse", "error")):
			return "lower"
		if any(token in name for token in (
			"r2", "q2", "pearson", "concordance", "balanced_accuracy", "accuracy",
			"recall", "sensitivity", "specificity",
		)):
			return "higher"
		if name.startswith(("sn_", "sp_", "ba_")):
			return "higher"
		return None

	@staticmethod
	def _write_excel_report(
		fold_results: pd.DataFrame,
		model_summary: pd.DataFrame,
		paired_differences: pd.DataFrame,
		paired_summary: pd.DataFrame,
		output_path: Path,
		dataset_name: str,
		model_names: tuple[str, str],
		configuration_details: tuple[str, str],
		n_repeats: int,
		n_splits: int,
	) -> None:
		with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
			workbook = writer.book
			cover = workbook.add_worksheet("Comparison Summary")
			writer.sheets["Comparison Summary"] = cover
			cover_formats = {
				"title": workbook.add_format({"bold": True, "font_size": 16, "font_color": "#FFFFFF", "bg_color": "#1F4E78", "valign": "vcenter"}),
				"section": workbook.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": "#4472C4"}),
				"label": workbook.add_format({"bold": True, "bg_color": "#D9EAF7", "valign": "top", "text_wrap": True}),
				"value": workbook.add_format({"valign": "top", "text_wrap": True}),
				"header": workbook.add_format({"bold": True, "bg_color": "#D9EAF7", "border": 1, "text_wrap": True, "valign": "vcenter"}),
				"number": workbook.add_format({"num_format": "0.000", "border": 1}),
				"text": workbook.add_format({"border": 1, "text_wrap": True, "valign": "top"}),
			}
			cover.merge_range("A1:F1", "Model Comparison Summary", cover_formats["title"])
			cover.set_row(0, 28)
			cover.write("A3", "Comparison", cover_formats["label"])
			cover.write("B3", f"{model_names[0]} vs {model_names[1]}", cover_formats["value"])
			cover.write("A4", "Dataset", cover_formats["label"])
			cover.write("B4", dataset_name, cover_formats["value"])
			cover.write("A5", "Validation design", cover_formats["label"])
			cover.write("B5", f"{n_repeats} repeats of {n_splits}-fold CV; same folds for both models", cover_formats["value"])
			cover.write("A6", "Model A configuration", cover_formats["label"])
			cover.merge_range("B6:F6", configuration_details[0], cover_formats["value"])
			cover.write("A7", "Model B configuration", cover_formats["label"])
			cover.merge_range("B7:F7", configuration_details[1], cover_formats["value"])
			cover.set_row(5, 42)
			cover.set_row(6, 42)
			cover.merge_range("A9:F9", "Statistical comparison", cover_formats["section"])
			cover.merge_range(
				"A10:F10",
				"Differences are Model B minus Model A. Significance uses a two-sided corrected repeated-k-fold paired t-test (alpha = 0.05), with the fold test-to-train ratio correction for overlap between training sets. Metric direction is used only where it is recognizable from the metric name.",
				cover_formats["value"],
			)
			cover.set_row(9, 36)
			# cover.set_row(10, 48)
			cover_headers = [
				"Metric", "Mean Score - Model A", "Mean Score - Model B",
				"Mean Difference (B - A)", "Corrected p-value", "Conclusion",
			]
			start_row = 11
			for column, header in enumerate(cover_headers):
				cover.write(start_row, column, header, cover_formats["header"])
			for row_index, row in paired_summary.iterrows():
				values = [
					row["Metric"], row["Mean Score - Model A"], row["Mean Score - Model B"],
					row["Mean Difference (B - A)"], row["p-value (corrected paired t-test)"], row["Conclusion"],
				]
				for column, value in enumerate(values):
					cell_format = cover_formats["number"] if column in (1, 2, 3, 4) else cover_formats["text"]
					cover.write(start_row + row_index + 1, column, value, cell_format)
			cover.set_column("A:A", 24)
			cover.set_column("B:C", 21)
			cover.set_column("D:E", 22)
			cover.set_column("F:F", 48)
			cover.set_column("A:A", 24, cover_formats["label"])
			cover.autofilter(start_row, 0, start_row + max(len(paired_summary), 1), len(cover_headers) - 1)
			# cover.freeze_panes(start_row + 1, 0)

			model_summary = model_summary.rename(columns={
				"model": "Model",
				"metric": "Metric",
				"count": "Available Fold Scores",
				"mean": "Mean Score",
				"std": "Standard Deviation",
				"median": "Median Score",
				"min": "Minimum Score",
				"max": "Maximum Score",
			})
			paired_differences = paired_differences.rename(columns={
				"repeat": "Repeat",
				"fold": "Fold",
				"metric": "Metric",
			})
			fold_results = fold_results.rename(columns={
				"model": "Model",
				"repeat": "Repeat",
				"fold": "Fold",
				"random_state": "Random State",
				"training_size": "Training Size",
				"test_size": "Test Size",
			})
			sheets = (
				("Paired Summary", paired_summary),
				("Paired Differences", paired_differences),
				("Model Summary", model_summary),
				("Fold Results", fold_results),
			)
			for sheet_name, dataframe in sheets:
				dataframe.to_excel(writer, sheet_name=sheet_name, index=False)
				worksheet = writer.sheets[sheet_name]
				worksheet.freeze_panes(1, 0)
				if len(dataframe.columns):
					worksheet.autofilter(0, 0, max(len(dataframe), 1), len(dataframe.columns) - 1)
					for column_index, column in enumerate(dataframe.columns):
						if column in {"Conclusion"}:
							width = 48
						elif column in {"Metric"}:
							width = 24
						elif column in {"ad_measure"}:
							width = min(max(len(str(dataframe[column].iloc[0])) + 2, 12), 42)
						else:
							width = min(max(len(str(column)) + 2, 12), 42)
						worksheet.set_column(column_index, column_index, width)
					worksheet.set_row(0, 32, cover_formats["header"])

	@staticmethod
	def _write_metric_plots(
		results: pd.DataFrame,
		metrics: list[str],
		model_names: tuple[str, str],
		output_dir: Path,
	) -> None:
		plot_dir = output_dir / "plots"
		plot_dir.mkdir(exist_ok=True)
		for metric in metrics:
			series = [
				pd.to_numeric(results.loc[results["model"] == name, metric], errors="coerce").dropna()
				for name in model_names
			]
			fig, axis = plt.subplots(figsize=(7, 5))
			axis.boxplot(series, tick_labels=list(model_names), showmeans=True)
			axis.set_title(f"{metric} across repeated CV folds")
			axis.set_ylabel(metric)
			axis.grid(axis="y", alpha=0.25)
			fig.tight_layout()
			slug = re.sub(r"[^A-Za-z0-9._-]+", "_", metric).strip("_")
			fig.savefig(plot_dir / f"{slug}.png", dpi=160)
			plt.close(fig)

	def _make_output_dir(self, dataset_name: str, comparison_name: Optional[str]) -> Path:
		root = self._model_comparisons_root()
		timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		name = comparison_name or f"comparison_{timestamp}"
		safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
		return root / dataset_name / "comparisons" / safe_name

	def _make_cache_path(self, dataset_name: str) -> Path:
		return self._model_comparisons_root() / dataset_name / "model_comparison_runs.json"

	def _model_comparisons_root(self) -> Path:
		return self.output_root or Path(__file__).resolve().parents[2] / "data" / "model_comparisons"

	@classmethod
	def _configuration_cache_data(cls, params: RunParams) -> tuple[str, dict[str, object]]:
		configuration = {
			"hyperparameters": cls._normalize_cache_value(vars(params.hyperparameters)),
			"run_settings": cls._normalize_cache_value({
				"embedding": params.embedding,
				"folder_embedding": params.folder_embedding,
				"run_AD": params.run_AD,
				"fs_previous_embedding": params.fs_previous_embedding,
				"add_LOGP_Martin": params.add_LOGP_Martin,
			}),
		}
		canonical = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
		return hashlib.sha256(canonical.encode("utf-8")).hexdigest(), configuration

	@classmethod
	def _normalize_cache_value(cls, value: object) -> object:
		if isinstance(value, Mapping):
			return {str(key): cls._normalize_cache_value(item) for key, item in value.items()}
		if isinstance(value, (list, tuple)):
			return [cls._normalize_cache_value(item) for item in value]
		if isinstance(value, set):
			return sorted((cls._normalize_cache_value(item) for item in value), key=repr)
		if isinstance(value, Path):
			return str(value)
		if callable(value):
			return f"{value.__module__}.{value.__qualname__}"
		if isinstance(value, np.generic):
			return cls._normalize_cache_value(value.item())
		if value is None or isinstance(value, (str, int, float, bool)):
			return value
		return f"{type(value).__module__}.{type(value).__qualname__}"

	@staticmethod
	def _training_fingerprint(training_data: pd.DataFrame) -> str:
		digest = hashlib.sha256()
		digest.update(json.dumps(
			[(str(column), str(dtype)) for column, dtype in zip(training_data.columns, training_data.dtypes)],
			separators=(",", ":"),
		).encode("utf-8"))
		digest.update(pd.util.hash_pandas_object(training_data, index=False).to_numpy().tobytes())
		return digest.hexdigest()

	@staticmethod
	def _load_run_cache(cache_path: Path) -> dict[str, object]:
		if not cache_path.exists():
			return {"schema_version": 1, "configurations": {}}
		try:
			with cache_path.open(encoding="utf-8") as cache_file:
				cache = json.load(cache_file)
			if cache.get("schema_version") != 1 or not isinstance(cache.get("configurations"), dict):
				raise ValueError("unsupported or malformed cache structure")
			return cache
		except (OSError, json.JSONDecodeError, AttributeError, ValueError) as error:
			logging.warning("Unable to read model comparison cache %s: %s", cache_path, error)
			return {"schema_version": 1, "configurations": {}}

	@staticmethod
	def _get_cached_fold(
		cache: dict[str, object],
		configuration_key: str,
		seed: int,
		fold: int,
		n_splits: int,
		training_fingerprint: str,
		training_size: int,
		test_size: int,
	) -> Optional[dict[str, object]]:
		configurations = cache.get("configurations")
		if not isinstance(configurations, dict):
			return None
		configuration = configurations.get(configuration_key)
		if not isinstance(configuration, dict):
			return None
		runs = configuration.get("runs")
		if not isinstance(runs, dict):
			return None
		run_keys = (
			f"{seed}:{n_splits}:{training_fingerprint}",
			str(seed),
		)
		for run_key in run_keys:
			run = runs.get(run_key)
			if (
				not isinstance(run, dict)
				or run.get("n_splits") != n_splits
				or run.get("training_fingerprint") != training_fingerprint
			):
				continue
			folds = run.get("folds")
			if not isinstance(folds, dict):
				continue
			fold_result = folds.get(str(fold))
			if (
				not isinstance(fold_result, dict)
				or fold_result.get("training_size") != training_size
				or fold_result.get("test_size") != test_size
			):
				continue
			statistics = fold_result.get("statistics")
			if isinstance(statistics, dict):
				return statistics
		return None

	@staticmethod
	def _store_cached_fold(
		cache: dict[str, object],
		cache_path: Path,
		configuration_key: str,
		configuration_data: dict[str, object],
		seed: int,
		fold: int,
		n_splits: int,
		training_fingerprint: str,
		training_size: int,
		test_size: int,
		statistics: dict[str, object],
	) -> None:
		configurations = cache.setdefault("configurations", {})
		if not isinstance(configurations, dict):
			configurations = {}
			cache["configurations"] = configurations
		configuration = configurations.setdefault(configuration_key, {
			"configuration": configuration_data,
			"runs": {},
		})
		if not isinstance(configuration, dict):
			configuration = {"configuration": configuration_data, "runs": {}}
			configurations[configuration_key] = configuration
		runs = configuration.setdefault("runs", {})
		if not isinstance(runs, dict):
			runs = {}
			configuration["runs"] = runs
		run_key = str(seed)
		existing_run = runs.get(run_key)
		if (
			isinstance(existing_run, dict)
			and (
				existing_run.get("n_splits") != n_splits
				or existing_run.get("training_fingerprint") != training_fingerprint
			)
		):
			run_key = f"{seed}:{n_splits}:{training_fingerprint}"
		run = runs.setdefault(run_key, {
			"n_splits": n_splits,
			"training_fingerprint": training_fingerprint,
			"folds": {},
		})
		if not isinstance(run, dict) or run.get("n_splits") != n_splits or run.get("training_fingerprint") != training_fingerprint:
			run = {
				"n_splits": n_splits,
				"training_fingerprint": training_fingerprint,
				"folds": {},
			}
			runs[str(seed)] = run
		folds = run.setdefault("folds", {})
		if not isinstance(folds, dict):
			folds = {}
			run["folds"] = folds
		folds[str(fold)] = {
			"training_size": training_size,
			"test_size": test_size,
			"statistics": to_json_safe(statistics),
		}
		cache_path.parent.mkdir(parents=True, exist_ok=True)
		temporary_path: Optional[Path] = None
		try:
			with NamedTemporaryFile(
				mode="w",
				encoding="utf-8",
				dir=cache_path.parent,
				prefix=f"{cache_path.name}.",
				suffix=".tmp",
				delete=False,
			) as cache_file:
				temporary_path = Path(cache_file.name)
				json.dump(cache, cache_file, indent=2, allow_nan=False)

			for attempt in range(6):
				try:
					temporary_path.replace(cache_path)
					break
				except PermissionError:
					if attempt == 5:
						raise
					time.sleep(0.1 * (2 ** attempt))
		finally:
			if temporary_path is not None:
				try:
					temporary_path.unlink(missing_ok=True)
				except OSError as error:
					logging.warning(
						"Unable to remove temporary model comparison cache %s: %s",
						temporary_path,
						error,
					)

# --------------------------------------------------------------------------------------------------------

class KocComparisons:
	"""Run model comparisons on the KOC dataset."""

	@staticmethod
	def koc_rf_vs_gcm() -> pd.DataFrame:
		"""Compare random forest and group contribution models on the KOC v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": KOC_DATASET,
			"feature_selection": False,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_gcm = shared_configuration | {"qsar_method": "gcm"}
		
		comparison = ModelComparison()
		
		return comparison.compare(
			configuration_rf,
			configuration_gcm,
			n_repeats=10,
			comparison_name="KOC_v1_RF_vs_GCM",
		)

	@staticmethod
	def koc_rf_vs_xgboost() -> pd.DataFrame:
		"""Compare random forest and XGBoost models on the KOC v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": KOC_DATASET,
			"feature_selection": False,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_xgb = shared_configuration | {"qsar_method": "xgb"}
		
		comparison = ModelComparison()
		
		return comparison.compare(
			configuration_rf,
			configuration_xgb,
			n_repeats=10,
			comparison_name="KOC_v1_RF_vs_XGB",
		)

	@staticmethod
	def koc_rf_vs_knn() -> pd.DataFrame:
		"""Compare random forest and KNN models on the KOC v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": KOC_DATASET,
			"feature_selection": False,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_knn = shared_configuration | {"qsar_method": "knn"}
		
		comparison = ModelComparison()
		
		return comparison.compare(
			configuration_rf,
			configuration_knn,
			n_repeats=10,
			comparison_name="KOC_v1_RF_vs_KNN",
		)

	@staticmethod
	def koc_rf_feature_selection_comparison() -> pd.DataFrame:
		"""Compare random forest models with and without feature selection on the KOC v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": KOC_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "rf",
		}
		
		configuration_fs = shared_configuration | {"feature_selection": True}
		configuration_no_fs = shared_configuration | {"feature_selection": False}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_fs,
			configuration_no_fs,
			n_repeats=5,
			comparison_name="KOC_v1_RF_FS_vs_No_FS"
		)

		return result

	@staticmethod
	def koc_xgb_feature_selection_comparison() -> pd.DataFrame:
		"""Compare XGBoost models with and without feature selection on the KOC v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": KOC_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "xgb",
		}
		
		configuration_fs = shared_configuration | {"feature_selection": True}
		configuration_no_fs = shared_configuration | {"feature_selection": False}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_fs,
			configuration_no_fs,
			n_repeats=5,
			comparison_name="KOC_v1_XGB_FS_vs_No_FS"
		)

		return result

	@staticmethod
	def koc_rf_hyperparameters_comparison() -> pd.DataFrame:
		"""Compare random forest models with and without hyperparameter tuning on the KOC v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": KOC_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "rf",
		}
		
		configuration_no_hp = shared_configuration
		configuration_hp = shared_configuration | {
			"hyperparameters": {"hyperparameter_grid": RF_HYPERPARAMETERS}
		}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_no_hp,
			configuration_hp,
			n_repeats=5,
			comparison_name="KOC_v1_RF_hyperparameters_comparison"
		)

		return result

	@staticmethod
	def koc_xgb_hyperparameters_comparison() -> pd.DataFrame:
		"""Compare XGBoost models with and without hyperparameter tuning on the KOC v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": KOC_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "xgb",
		}
		
		configuration_no_hp = shared_configuration
		configuration_hp = shared_configuration | {
			"hyperparameters": {"hyperparameter_grid": XGB_HYPERPARAMETERS}
		}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_no_hp,
			configuration_hp,
			n_repeats=5,
			comparison_name="KOC_v1_XGB_hyperparameters_comparison"
		)

		return result

	@staticmethod
	def koc_rf_feature_set_comparisons() -> pd.DataFrame:
		"""Compare random forest models with different feature sets on the KOC v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": KOC_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"feature_selection": False,
			"write_to_db": False,
			"qsar_method": "rf"
		}

		configurations = []
		for descriptor_set in DESCRIPTOR_SETS:
			configurations.append(shared_configuration | {"descriptor_set_name": DESCRIPTOR_SETS[descriptor_set]})

		comparison = ModelComparison()

		# comparisons = comparison.build_configurations(
		# 	configurations,
		# 	n_repeats=10,
		# )

		comparisons = pd.DataFrame()
		for i in range(len(configurations)):
			for j in range(i + 1, len(configurations)):
				if i != j:
					temp = comparison.compare(
						configurations[i],
						configurations[j],
						n_repeats=10,
						comparison_name=f"KOC_v1_RF_{list(DESCRIPTOR_SETS.keys())[i]}_vs_{list(DESCRIPTOR_SETS.keys())[j]}",
					)

					comparisons = pd.concat([comparisons, temp], ignore_index=True)

		return comparisons

	@staticmethod
	def koc_xgb_feature_set_comparisons() -> pd.DataFrame:
		"""Compare XGBoost models with different feature sets on the KOC v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": KOC_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"feature_selection": False,
			"write_to_db": False,
			"qsar_method": "xgb"
		}

		configurations = []
		for descriptor_set in DESCRIPTOR_SETS:
			configurations.append(shared_configuration | {"descriptor_set_name": DESCRIPTOR_SETS[descriptor_set]})

		comparison = ModelComparison()

		# comparisons = comparison.build_configurations(
		# 	configurations,
		# 	n_repeats=10,
		# )

		comparisons = pd.DataFrame()
		for i in range(len(configurations)):
			for j in range(i + 1, len(configurations)):
				if i != j:
					temp = comparison.compare(
						configurations[i],
						configurations[j],
						n_repeats=10,
						comparison_name=f"KOC_v1_XGB_{list(DESCRIPTOR_SETS.keys())[i]}_vs_{list(DESCRIPTOR_SETS.keys())[j]}",
					)

					comparisons = pd.concat([comparisons, temp], ignore_index=True)

		return comparisons


class BcfComparisons:
	"""Run comparisons on the BCF dataset."""

	@staticmethod
	def bcf_rf_vs_gcm() -> pd.DataFrame:
		"""Compare random forest and group contribution models on the BCF v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": BCF_DATASET,
			"feature_selection": False,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_gcm = shared_configuration | {"qsar_method": "gcm"}
		
		comparison = ModelComparison()
		
		return comparison.compare(
			configuration_rf,
			configuration_gcm,
			n_repeats=10,
			comparison_name="BCF_v1_RF_vs_GCM",
		)

	@staticmethod
	def bcf_rf_vs_xgboost() -> pd.DataFrame:
		"""Compare random forest and XGBoost models on the BCF v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": BCF_DATASET,
			"feature_selection": False,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_xgb = shared_configuration | {"qsar_method": "xgb"}
		
		comparison = ModelComparison()
		
		return comparison.compare(
			configuration_rf,
			configuration_xgb,
			n_repeats=10,
			comparison_name="BCF_v1_RF_vs_XGB",
		)

	@staticmethod
	def bcf_rf_vs_knn() -> pd.DataFrame:
		"""Compare random forest and KNN models on the BCF v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": BCF_DATASET,
			"feature_selection": False,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_knn = shared_configuration | {"qsar_method": "knn"}
		
		comparison = ModelComparison()
		
		return comparison.compare(
			configuration_rf,
			configuration_knn,
			n_repeats=10,
			comparison_name="BCF_v1_RF_vs_KNN",
		)

	@staticmethod
	def bcf_rf_feature_selection_comparison() -> pd.DataFrame:
		"""Compare random forest models with and without feature selection on the BCF v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": BCF_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "rf",
		}
		
		configuration_fs = shared_configuration | {"feature_selection": True}
		configuration_no_fs = shared_configuration | {"feature_selection": False}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_fs,
			configuration_no_fs,
			n_repeats=5,
			comparison_name="BCF_v1_RF_FS_vs_No_FS"
		)

		return result

	@staticmethod
	def bcf_xgb_feature_selection_comparison() -> pd.DataFrame:
		"""Compare XGBoost models with and without feature selection on the BCF v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": BCF_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "xgb",
		}
		
		configuration_fs = shared_configuration | {"feature_selection": True}
		configuration_no_fs = shared_configuration | {"feature_selection": False}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_fs,
			configuration_no_fs,
			n_repeats=5,
			comparison_name="BCF_v1_XGB_FS_vs_No_FS"
		)

		return result

	@staticmethod
	def bcf_rf_hyperparameters_comparison() -> pd.DataFrame:
		"""Compare random forest models with and without hyperparameter tuning on the BCF v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": BCF_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "rf",
		}
		
		configuration_no_hp = shared_configuration
		configuration_hp = shared_configuration | {
			"hyperparameters": {"hyperparameter_grid": RF_HYPERPARAMETERS}
		}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_no_hp,
			configuration_hp,
			n_repeats=5,
			comparison_name="BCF_v1_RF_hyperparameters_comparison"
		)

		return result

	@staticmethod
	def bcf_xgb_hyperparameters_comparison() -> pd.DataFrame:
		"""Compare XGBoost models with and without hyperparameter tuning on the BCF v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": BCF_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "xgb",
		}
		
		configuration_no_hp = shared_configuration
		configuration_hp = shared_configuration | {
			"hyperparameters": {"hyperparameter_grid": XGB_HYPERPARAMETERS}
		}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_no_hp,
			configuration_hp,
			n_repeats=5,
			comparison_name="BCF_v1_XGB_hyperparameters_comparison"
		)

		return result

	@staticmethod
	def bcf_feature_set_comparisons() -> pd.DataFrame:
		"""Compare random forest models with and without feature selection on the BCF v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": BCF_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"feature_selection": False,
			"write_to_db": False,
			"qsar_method": "rf"
		}

		configurations = []
		for descriptor_set in DESCRIPTOR_SETS:
			configurations.append(shared_configuration | {"descriptor_set_name": DESCRIPTOR_SETS[descriptor_set]})

		comparison = ModelComparison()

		comparisons = pd.DataFrame()
		for i in range(len(configurations)):
			for j in range(i + 1, len(configurations)):
				if i != j:
					temp = comparison.compare(
						configurations[i],
						configurations[j],
						n_repeats=10,
						comparison_name=f"BCF_v1_RF_{list(DESCRIPTOR_SETS.keys())[i]}_vs_{list(DESCRIPTOR_SETS.keys())[j]}",
					)

					comparisons = pd.concat([comparisons, temp], ignore_index=True)

		return comparisons

	@staticmethod
	def bcf_xgb_feature_set_comparisons() -> pd.DataFrame:
		"""Compare XGBoost models with and without feature selection on the BCF v1 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": BCF_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"feature_selection": False,
			"write_to_db": False,
			"qsar_method": "xgb"
		}

		configurations = []
		for descriptor_set in DESCRIPTOR_SETS:
			configurations.append(shared_configuration | {"descriptor_set_name": DESCRIPTOR_SETS[descriptor_set]})

		comparison = ModelComparison()

		comparisons = pd.DataFrame()
		for i in range(len(configurations)):
			for j in range(i + 1, len(configurations)):
				if i != j:
					temp = comparison.compare(
						configurations[i],
						configurations[j],
						n_repeats=10,
						comparison_name=f"BCF_v1_XGB_{list(DESCRIPTOR_SETS.keys())[i]}_vs_{list(DESCRIPTOR_SETS.keys())[j]}",
					)

					comparisons = pd.concat([comparisons, temp], ignore_index=True)

		return comparisons


class PhyschemComparisons:
	"""Run comparisons on the Physchem datasets."""

	@staticmethod
	def physchem_rf_vs_gcm() -> pd.DataFrame:
		"""Compare random forest and GCM models on the Physchem v1 datasets."""
		shared_configuration: dict[str, object] = {
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"feature_selection": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_gcm = shared_configuration | {"qsar_method": "gcm"}
		
		comparison = ModelComparison()
		
		results = []
		for prop in PHYSCHEM_PROPERTIES:
			configuration_rf["dataset_name"] = f"{prop} v1 modeling"
			configuration_gcm["dataset_name"] = f"{prop} v1 modeling"

			result = comparison.compare(
				configuration_rf,
				configuration_gcm,
				n_repeats=10,
				comparison_name=f"{prop}_v1_RF_vs_GCM"
			)
			results.append(result)

		return results

	@staticmethod
	def physchem_rf_vs_xgboost() -> pd.DataFrame:
		"""Compare random forest and XGBoost models on the Physchem v1 datasets."""
		shared_configuration: dict[str, object] = {
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"feature_selection": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_xgb = shared_configuration | {"qsar_method": "xgb"}
		
		comparison = ModelComparison()
		
		results = []
		for prop in PHYSCHEM_PROPERTIES:
			configuration_rf["dataset_name"] = f"{prop} v1 modeling"
			configuration_xgb["dataset_name"] = f"{prop} v1 modeling"

			result = comparison.compare(
				configuration_rf,
				configuration_xgb,
				n_repeats=10,
				comparison_name=f"{prop}_v1_RF_vs_XGB"
			)
			results.append(result)

		return results

	@staticmethod
	def physchem_rf_vs_knn() -> pd.DataFrame:
		"""Compare random forest and KNN models on the Physchem v1 datasets."""
		shared_configuration: dict[str, object] = {
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"feature_selection": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_knn = shared_configuration | {"qsar_method": "knn"}
		
		comparison = ModelComparison()
		
		results = []
		for prop in PHYSCHEM_PROPERTIES:
			configuration_rf["dataset_name"] = f"{prop} v1 modeling"
			configuration_knn["dataset_name"] = f"{prop} v1 modeling"

			result = comparison.compare(
				configuration_rf,
				configuration_knn,
				n_repeats=10,
				comparison_name=f"{prop}_v1_RF_vs_KNN"
			)
			results.append(result)

		return results

	@staticmethod
	def physchem_rf_feature_selection_comparison() -> pd.DataFrame:
		"""Compare random forest models with and without feature selection on the Physchem v1 datasets."""
		shared_configuration: dict[str, object] = {
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "rf",
		}
		
		configuration_fs = shared_configuration | {"feature_selection": True}
		configuration_no_fs = shared_configuration | {"feature_selection": False}
		
		comparison = ModelComparison()
		
		results = []
		for prop in PHYSCHEM_PROPERTIES:
			configuration_fs["dataset_name"] = f"{prop} v1 modeling"
			configuration_no_fs["dataset_name"] = f"{prop} v1 modeling"

			result = comparison.compare(
				configuration_fs,
				configuration_no_fs,
				n_repeats=5,
				comparison_name=f"{prop}_v1_RF_FS_vs_No_FS"
			)
			results.append(result)

		return results

	@staticmethod
	def physchem_xgb_feature_selection_comparison() -> pd.DataFrame:
		"""Compare XGBoost models with and without feature selection on the Physchem v1 datasets."""
		shared_configuration: dict[str, object] = {
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "xgb",
		}
		
		configuration_fs = shared_configuration | {"feature_selection": True}
		configuration_no_fs = shared_configuration | {"feature_selection": False}
		
		comparison = ModelComparison()
		
		results = []
		for prop in PHYSCHEM_PROPERTIES:
			configuration_fs["dataset_name"] = f"{prop} v1 modeling"
			configuration_no_fs["dataset_name"] = f"{prop} v1 modeling"

			result = comparison.compare(
				configuration_fs,
				configuration_no_fs,
				n_repeats=5,
				comparison_name=f"{prop}_v1_XGB_FS_vs_No_FS"
			)
			results.append(result)

		return results

	@staticmethod
	def physchem_rf_hyperparameters_comparison() -> pd.DataFrame:
		"""Compare random forest models with and without hyperparameter tuning on the Physchem v1 datasets."""
		shared_configuration: dict[str, object] = {
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"feature_selection": False,
			"qsar_method": "rf",
		}
		
		comparison = ModelComparison()
		
		comparisons = pd.DataFrame()
		for prop in PHYSCHEM_PROPERTIES:
			configuration = shared_configuration | {"dataset_name": f"{prop} v1 modeling"}
			configuration_a = configuration
			configuration_b = configuration | {
				"hyperparameters": {"hyperparameter_grid": RF_HYPERPARAMETERS}
			}

			result = comparison.compare(
				configuration_a,
				configuration_b,
				n_repeats=5,
				comparison_name=f"{prop}_v1_RF_hyperparameters_comparison"
			)
			comparisons = pd.concat([comparisons, result], ignore_index=True)

		return comparisons

	@staticmethod
	def physchem_xgb_hyperparameters_comparison() -> pd.DataFrame:
		"""Compare XGBoost models with and without hyperparameter tuning on the Physchem v1 datasets."""
		shared_configuration: dict[str, object] = {
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"feature_selection": False,
			"qsar_method": "xgb",
		}
		
		comparison = ModelComparison()
		
		comparisons = pd.DataFrame()
		for prop in PHYSCHEM_PROPERTIES:
			configuration = shared_configuration | {"dataset_name": f"{prop} v1 modeling"}
			configuration_a = configuration
			configuration_b = configuration | {
				"hyperparameters": {"hyperparameter_grid": XGB_HYPERPARAMETERS}
			}

			result = comparison.compare(
				configuration_a,
				configuration_b,
				n_repeats=5,
				comparison_name=f"{prop}_v1_XGB_hyperparameters_comparison"
			)
			comparisons = pd.concat([comparisons, result], ignore_index=True)

		return comparisons

	@staticmethod
	def physchem_feature_set_comparisons() -> pd.DataFrame:
		"""Compare descriptor sets on each Physchem v1 dataset using one shared cohort."""
		shared_configuration: dict[str, object] = {
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"feature_selection": False,
			"qsar_method": "rf",
		}
		
		comparison = ModelComparison()
		
		comparisons = pd.DataFrame()
		for prop in PHYSCHEM_PROPERTIES:
			configuration = shared_configuration | {"dataset_name": f"{prop} v1 modeling"}
			configurations = [
				configuration | {"descriptor_set_name": descriptor_set_name}
				for descriptor_set_name in DESCRIPTOR_SETS.values()
			]
			runner = RunDataset()
			params = [comparison._prepare_params(runner, candidate) for candidate in configurations]
			for candidate in params:
				runner.query_dataframes(candidate)
			if any(candidate.df_training is None for candidate in params):
				raise ValueError("RunDataset did not provide every descriptor set's training dataframe")
			aligned_training_data = comparison._align_training_dataframes(
				[candidate.df_training for candidate in params if candidate.df_training is not None]
			)
			for candidate, training_data in zip(params, aligned_training_data):
				candidate.df_training = training_data

			for i in range(len(DESCRIPTOR_SETS)):
				for j in range(i + 1, len(DESCRIPTOR_SETS)):
					result = comparison.compare(
						params[i],
						params[j],
						n_repeats=10,
						comparison_name=f"{prop}_v1_RF_{list(DESCRIPTOR_SETS.keys())[i]}_vs_{list(DESCRIPTOR_SETS.keys())[j]}"
					)

					comparisons = pd.concat([comparisons, result], ignore_index=True)

		return comparisons

	@staticmethod
	def physchem_xgb_feature_set_comparisons() -> pd.DataFrame:
		"""Compare descriptor sets on each Physchem v1 dataset using one shared cohort."""
		shared_configuration: dict[str, object] = {
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"feature_selection": False,
			"qsar_method": "xgb",
		}
		
		comparison = ModelComparison()
		
		comparisons = pd.DataFrame()
		for prop in PHYSCHEM_PROPERTIES:
			configuration = shared_configuration | {"dataset_name": f"{prop} v1 modeling"}
			configurations = [
				configuration | {"descriptor_set_name": descriptor_set_name}
				for descriptor_set_name in DESCRIPTOR_SETS.values()
			]
			runner = RunDataset()
			params = [comparison._prepare_params(runner, candidate) for candidate in configurations]
			for candidate in params:
				runner.query_dataframes(candidate)
			if any(candidate.df_training is None for candidate in params):
				raise ValueError("RunDataset did not provide every descriptor set's training dataframe")
			aligned_training_data = comparison._align_training_dataframes(
				[candidate.df_training for candidate in params if candidate.df_training is not None]
			)
			for candidate, training_data in zip(params, aligned_training_data):
				candidate.df_training = training_data

			for i in range(len(DESCRIPTOR_SETS)):
				for j in range(i + 1, len(DESCRIPTOR_SETS)):
					result = comparison.compare(
						params[i],
						params[j],
						n_repeats=10,
						comparison_name=f"{prop}_v1_XGB_{list(DESCRIPTOR_SETS.keys())[i]}_vs_{list(DESCRIPTOR_SETS.keys())[j]}"
					)

					comparisons = pd.concat([comparisons, result], ignore_index=True)

		return comparisons


class RBiodegComparisons:
	"""Run comparisons on the RBiodeg dataset."""

	@staticmethod
	def rbiodeg_rf_vs_gcm() -> pd.DataFrame:
		"""Compare random forest and group contribution models on the RBIODEG_301F v4 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": RBIODEG_DATASET,
			"feature_selection": False,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_gcm = shared_configuration | {"qsar_method": "gcm"}
		
		comparison = ModelComparison()
		
		return comparison.compare(
			configuration_rf,
			configuration_gcm,
			n_repeats=10,
			comparison_name="RBIODEG_301F_v4_RF_vs_GCM",
		)

	@staticmethod
	def rbiodeg_rf_vs_xgboost() -> pd.DataFrame:
		"""Compare random forest and XGBoost models on the RBIODEG_301F v4 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": RBIODEG_DATASET,
			"feature_selection": False,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_xgb = shared_configuration | {"qsar_method": "xgb"}
		
		comparison = ModelComparison()
		
		return comparison.compare(
			configuration_rf,
			configuration_xgb,
			n_repeats=10,
			comparison_name="RBIODEG_301F_v4_RF_vs_XGB",
		)

	@staticmethod
	def rbiodeg_rf_vs_knn() -> pd.DataFrame:
		"""Compare random forest and KNN models on the RBIODEG_301F v4 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": RBIODEG_DATASET,
			"feature_selection": False,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_knn = shared_configuration | {"qsar_method": "knn"}
		
		comparison = ModelComparison()
		
		return comparison.compare(
			configuration_rf,
			configuration_knn,
			n_repeats=10,
			comparison_name="RBIODEG_301F_v4_RF_vs_KNN",
		)

	@staticmethod
	def rbiodeg_rf_feature_selection_comparison() -> pd.DataFrame:
		"""Compare random forest models with and without feature selection on the RBIODEG_301F v4 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": RBIODEG_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "rf",
		}
		
		configuration_fs = shared_configuration | {"feature_selection": True}
		configuration_no_fs = shared_configuration | {"feature_selection": False}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_fs,
			configuration_no_fs,
			n_repeats=5,
			comparison_name="RBIODEG_301F_v4_RF_FS_vs_No_FS"
		)

		return result

	@staticmethod
	def rbiodeg_xgb_feature_selection_comparison() -> pd.DataFrame:
		"""Compare XGBoost models with and without feature selection on the RBIODEG_301F v4 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": RBIODEG_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "xgb",
		}
		
		configuration_fs = shared_configuration | {"feature_selection": True}
		configuration_no_fs = shared_configuration | {"feature_selection": False}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_fs,
			configuration_no_fs,
			n_repeats=5,
			comparison_name="RBIODEG_301F_v4_XGB_FS_vs_No_FS"
		)

		return result

	@staticmethod
	def rbiodeg_rf_hyperparameters_comparison() -> pd.DataFrame:
		"""Compare random forest models with and without hyperparameter tuning on the RBIODEG_301F v4 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": RBIODEG_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "rf",
		}
		
		configuration_no_hp = shared_configuration
		configuration_hp = shared_configuration | {
			"hyperparameters": {"hyperparameter_grid": RF_HYPERPARAMETERS}
		}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_no_hp,
			configuration_hp,
			n_repeats=5,
			comparison_name="RBIODEG_301F_v4_RF_hyperparameters_comparison"
		)

		return result

	@staticmethod
	def rbiodeg_xgb_hyperparameters_comparison() -> pd.DataFrame:
		"""Compare XGBoost models with and without hyperparameter tuning on the RBIODEG_301F v4 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": RBIODEG_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "xgb",
		}
		
		configuration_no_hp = shared_configuration
		configuration_hp = shared_configuration | {
			"hyperparameters": {"hyperparameter_grid": XGB_HYPERPARAMETERS}
		}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_no_hp,
			configuration_hp,
			n_repeats=5,
			comparison_name="RBIODEG_301F_v4_XGB_hyperparameters_comparison"
		)

		return result

	@staticmethod
	def rbiodeg_feature_set_comparisons() -> pd.DataFrame:
		"""Compare random forest models with and without feature selection on the RBIODEG_301F v4 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": RBIODEG_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"feature_selection": False,
			"write_to_db": False,
			"qsar_method": "rf"
		}

		configurations = []
		for descriptor_set in DESCRIPTOR_SETS:
			configurations.append(shared_configuration | {"descriptor_set_name": DESCRIPTOR_SETS[descriptor_set]})

		comparison = ModelComparison()

		comparisons = pd.DataFrame()
		for i in range(len(configurations)):
			for j in range(i + 1, len(configurations)):
				if i != j:
					temp = comparison.compare(
						configurations[i],
						configurations[j],
						n_repeats=10,
						comparison_name=f"RBIODEG_301F_v4_RF_{list(DESCRIPTOR_SETS.keys())[i]}_vs_{list(DESCRIPTOR_SETS.keys())[j]}",
					)
					
					comparisons = pd.concat([comparisons, temp], ignore_index=True)

		return comparisons

	@staticmethod
	def rbiodeg_xgb_feature_set_comparisons() -> pd.DataFrame:
		"""Compare XGBoost models with and without feature selection on the RBIODEG_301F v4 dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": RBIODEG_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"feature_selection": False,
			"write_to_db": False,
			"qsar_method": "xgb"
		}

		configurations = []
		for descriptor_set in DESCRIPTOR_SETS:
			configurations.append(shared_configuration | {"descriptor_set_name": DESCRIPTOR_SETS[descriptor_set]})

		comparison = ModelComparison()

		comparisons = pd.DataFrame()
		for i in range(len(configurations)):
			for j in range(i + 1, len(configurations)):
				if i != j:
					temp = comparison.compare(
						configurations[i],
						configurations[j],
						n_repeats=10,
						comparison_name=f"RBIODEG_301F_v4_XGB_{list(DESCRIPTOR_SETS.keys())[i]}_vs_{list(DESCRIPTOR_SETS.keys())[j]}",
					)
					
					comparisons = pd.concat([comparisons, temp], ignore_index=True)

		return comparisons


class FishtoxComparisons:
	"""Run comparisons on the Fishtox dataset."""
	
	@staticmethod
	def fishtox_rf_vs_gcm() -> pd.DataFrame:
		"""Compare random forest and group contribution models on the ECOTOX_2024_12_12_96HR_Fish_LC50_v3a dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": FISHTOX_DATASET,
			"feature_selection": False,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_gcm = shared_configuration | {"qsar_method": "gcm"}
		
		comparison = ModelComparison()
		
		return comparison.compare(
			configuration_rf,
			configuration_gcm,
			n_repeats=10,
			comparison_name="FISHTOX_v3a_RF_vs_GCM",
		)

	@staticmethod
	def fishtox_rf_vs_xgboost() -> pd.DataFrame:
		"""Compare random forest and XGBoost models on the ECOTOX_2024_12_12_96HR_Fish_LC50_v3a dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": FISHTOX_DATASET,
			"feature_selection": False,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_xgb = shared_configuration | {"qsar_method": "xgb"}
		
		comparison = ModelComparison()
		
		return comparison.compare(
			configuration_rf,
			configuration_xgb,
			n_repeats=10,
			comparison_name="FISHTOX_v3a_RF_vs_XGB",
		)

	@staticmethod
	def fishtox_rf_vs_knn() -> pd.DataFrame:
		"""Compare random forest and KNN models on the ECOTOX_2024_12_12_96HR_Fish_LC50_v3a dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": FISHTOX_DATASET,
			"feature_selection": False,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
		}
		
		configuration_rf = shared_configuration | {"qsar_method": "rf"}
		configuration_knn = shared_configuration | {"qsar_method": "knn"}
		
		comparison = ModelComparison()
		
		return comparison.compare(
			configuration_rf,
			configuration_knn,
			n_repeats=10,
			comparison_name="FISHTOX_v3a_RF_vs_KNN",
		)

	@staticmethod
	def fishtox_rf_feature_selection_comparison() -> pd.DataFrame:
		"""Compare random forest models with and without feature selection on the ECOTOX_2024_12_12_96HR_Fish_LC50_v3a dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": FISHTOX_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "rf",
		}
		
		configuration_fs = shared_configuration | {"feature_selection": True}
		configuration_no_fs = shared_configuration | {"feature_selection": False}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_fs,
			configuration_no_fs,
			n_repeats=5,
			comparison_name="FISHTOX_v3a_RF_FS_vs_No_FS"
		)

		return result

	@staticmethod
	def fishtox_xgb_feature_selection_comparison() -> pd.DataFrame:
		"""Compare XGBoost models with and without feature selection on the ECOTOX_2024_12_12_96HR_Fish_LC50_v3a dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": FISHTOX_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "xgb",
		}
		
		configuration_fs = shared_configuration | {"feature_selection": True}
		configuration_no_fs = shared_configuration | {"feature_selection": False}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_fs,
			configuration_no_fs,
			n_repeats=5,
			comparison_name="FISHTOX_v3a_XGB_FS_vs_No_FS"
		)

		return result

	@staticmethod
	def fishtox_rf_hyperparameters_comparison() -> pd.DataFrame:
		"""Compare random forest models with and without hyperparameter tuning on the ECOTOX_2024_12_12_96HR_Fish_LC50_v3a dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": FISHTOX_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "rf",
		}
		
		configuration_no_hp = shared_configuration
		configuration_hp = shared_configuration | {
			"hyperparameters": {"hyperparameter_grid": RF_HYPERPARAMETERS}
		}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_no_hp,
			configuration_hp,
			n_repeats=5,
			comparison_name="FISHTOX_v3a_RF_hyperparameters_comparison"
		)

		return result

	@staticmethod
	def fishtox_xgb_hyperparameters_comparison() -> pd.DataFrame:
		"""Compare XGBoost models with and without hyperparameter tuning on the ECOTOX_2024_12_12_96HR_Fish_LC50_v3a dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": FISHTOX_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"write_to_db": False,
			"qsar_method": "xgb",
		}
		
		configuration_no_hp = shared_configuration
		configuration_hp = shared_configuration | {
			"hyperparameters": {"hyperparameter_grid": XGB_HYPERPARAMETERS}
		}
		
		comparison = ModelComparison()
		
		result = comparison.compare(
			configuration_no_hp,
			configuration_hp,
			n_repeats=5,
			comparison_name="FISHTOX_v3a_XGB_hyperparameters_comparison"
		)

		return result

	@staticmethod
	def fishtox_feature_set_comparisons() -> pd.DataFrame:
		"""Compare random forest models with and without feature selection on the ECOTOX_2024_12_12_96HR_Fish_LC50_v3a dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": FISHTOX_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"feature_selection": False,
			"write_to_db": False,
			"qsar_method": "rf"
		}

		configurations = []
		for descriptor_set in DESCRIPTOR_SETS:
			configurations.append(shared_configuration | {"descriptor_set_name": DESCRIPTOR_SETS[descriptor_set]})

		comparison = ModelComparison()

		comparisons = pd.DataFrame()
		for i in range(len(configurations)):
			for j in range(i + 1, len(configurations)):
				if i != j:
					temp = comparison.compare(
						configurations[i],
						configurations[j],
						n_repeats=10,
						comparison_name=f"FISHTOX_v3a_RF_{list(DESCRIPTOR_SETS.keys())[i]}_vs_{list(DESCRIPTOR_SETS.keys())[j]}",
					)

					comparisons = pd.concat([comparisons, temp], ignore_index=True)

		return comparisons

	@staticmethod
	def fishtox_xgb_feature_set_comparisons() -> pd.DataFrame:
		"""Compare XGBoost models with and without feature selection on the ECOTOX_2024_12_12_96HR_Fish_LC50_v3a dataset."""
		shared_configuration: dict[str, object] = {
			"dataset_name": FISHTOX_DATASET,
			"ad_measure": AD_MEASURES,
			"run_AD": True,
			"feature_selection": False,
			"write_to_db": False,
			"qsar_method": "xgb"
		}

		configurations = []
		for descriptor_set in DESCRIPTOR_SETS:
			configurations.append(shared_configuration | {"descriptor_set_name": DESCRIPTOR_SETS[descriptor_set]})

		comparison = ModelComparison()

		comparisons = pd.DataFrame()
		for i in range(len(configurations)):
			for j in range(i + 1, len(configurations)):
				if i != j:
					temp = comparison.compare(
						configurations[i],
						configurations[j],
						n_repeats=10,
						comparison_name=f"FISHTOX_v3a_XGB_{list(DESCRIPTOR_SETS.keys())[i]}_vs_{list(DESCRIPTOR_SETS.keys())[j]}",
					)

					comparisons = pd.concat([comparisons, temp], ignore_index=True)

		return comparisons

# --------------------------------------------------------------------------------------------------------

def summarize_results() -> None:
	"""Summarize the results of the model comparisons."""
	summarizer = ModelComparison()
	summarizer.summarize_results()


def summarize_physchem_results() -> None:
	"""Summarize the results of the model comparisons on the Physchem datasets."""
	summarizer = ModelComparison()
	summarizer.summarize_results(
		filters = {
			"Dataset": [f"{prop} v1 modeling" for prop in PHYSCHEM_PROPERTIES],
		},
		summary_filename = "summary_physchem"
	)


def main():
	summarize_results()
	summarize_physchem_results()

	# KocComparisons.koc_rf_vs_gcm()  # Done
	# KocComparisons.koc_rf_vs_xgboost()  # Done
	# KocComparisons.koc_rf_vs_knn()  # Done
	# KocComparisons.koc_rf_feature_selection_comparison()  # Done
	# KocComparisons.koc_rf_hyperparameters_comparison()  # Done
	# KocComparisons.koc_rf_feature_set_comparisons()  # Done
	# KocComparisons.koc_xgb_feature_selection_comparison()  # Done
	# KocComparisons.koc_xgb_hyperparameters_comparison()  # Done
	# KocComparisons.koc_xgb_feature_set_comparisons()  # Done
	
	# BcfComparisons.bcf_rf_vs_gcm()  # Done
	# BcfComparisons.bcf_rf_vs_xgboost()  # Done
	# BcfComparisons.bcf_rf_vs_knn()  # Done
	# BcfComparisons.bcf_rf_feature_selection_comparison()  # Done
	# BcfComparisons.bcf_rf_hyperparameters_comparison()  # Done
	# BcfComparisons.bcf_feature_set_comparisons()  # Done
	# BcfComparisons.bcf_xgb_feature_selection_comparison()  # Done
	# BcfComparisons.bcf_xgb_hyperparameters_comparison()  # Done
	# BcfComparisons.bcf_xgb_feature_set_comparisons()  # Done
	
	# PhyschemComparisons.physchem_rf_vs_gcm()  # Done
	# PhyschemComparisons.physchem_rf_vs_xgboost()  # Done
	# PhyschemComparisons.physchem_rf_vs_knn()  # Done
	# PhyschemComparisons.physchem_rf_feature_selection_comparison()  # Done
	# PhyschemComparisons.physchem_rf_hyperparameters_comparison()  # Done
	# PhyschemComparisons.physchem_feature_set_comparisons()  # Done
	# PhyschemComparisons.physchem_xgb_feature_selection_comparison()  # Done
	PhyschemComparisons.physchem_xgb_hyperparameters_comparison() # TODO: This is taking a long time to run, so skipping for now
	PhyschemComparisons.physchem_xgb_feature_set_comparisons() # TODO: This is taking a long time to run, so skipping for now

	RBiodegComparisons.rbiodeg_rf_vs_gcm()  # Done
	RBiodegComparisons.rbiodeg_rf_vs_xgboost()  # Done
	RBiodegComparisons.rbiodeg_rf_vs_knn()  # Done
	RBiodegComparisons.rbiodeg_rf_feature_selection_comparison() # TODO: This is taking a long time to run, so skipping for now
	RBiodegComparisons.rbiodeg_rf_hyperparameters_comparison() # TODO: This is taking a long time to run, so skipping for now
	RBiodegComparisons.rbiodeg_feature_set_comparisons() # TODO: This is taking a long time to run, so skipping for now
	RBiodegComparisons.rbiodeg_xgb_feature_selection_comparison() # TODO: This is taking a long time to run, so skipping for now
	RBiodegComparisons.rbiodeg_xgb_hyperparameters_comparison() # TODO: This is taking a long time to run, so skipping for now
	RBiodegComparisons.rbiodeg_xgb_feature_set_comparisons() # TODO: This is taking a long time to run, so skipping for now

	FishtoxComparisons.fishtox_rf_vs_gcm()  # Done
	FishtoxComparisons.fishtox_rf_vs_xgboost()  # Done
	FishtoxComparisons.fishtox_rf_vs_knn()  # Done
	FishtoxComparisons.fishtox_rf_feature_selection_comparison()  # Done
	FishtoxComparisons.fishtox_rf_hyperparameters_comparison()  # Done
	FishtoxComparisons.fishtox_feature_set_comparisons()  # Done
	FishtoxComparisons.fishtox_xgb_feature_selection_comparison() # TODO: This is taking a long time to run, so skipping for now
	FishtoxComparisons.fishtox_xgb_hyperparameters_comparison() # TODO: This is taking a long time to run, so skipping for now
	FishtoxComparisons.fishtox_xgb_feature_set_comparisons() # TODO: This is taking a long time to run, so skipping for now

	summarize_results()
	summarize_physchem_results()


if __name__ == "__main__":
	main()