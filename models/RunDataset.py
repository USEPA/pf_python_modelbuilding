"""Run database-backed QSAR model building and persist outputs.

This refactor keeps the public behavior of the legacy module while:
- restoring `ModelLoader` persistence methods,
- normalizing method signatures,
- removing duplicate/dead code,
- keeping MongoDB loading support,
- and making imports and lints cleaner.
- stores the data in config, state, result, model_obj objects
 
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
import warnings
from copy import deepcopy
from dataclasses import asdict, dataclass, field, is_dataclass
from io import StringIO
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union
import re

import coloredlogs
import numpy as np
import pandas as pd
from logging import INFO
from sqlalchemy import Engine, URL, create_engine, text
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit

from StatsCalculator import calculate_statistics_sklearn
from applicability_domain import applicability_domain_utilities as adu
from db.project_data_store import get_project_repository, is_mongo_repository
from model_ws_db_utilities import ModelInitializer
from model_ws_utilities import (
    apply_outlier_filter,
    call_build_embedding_ga_db,
    call_build_embedding_importance_from_df,
    call_build_model_with_preselected_descriptors_from_df,
    call_do_predictions_from_df,
)
from models import make_test_plots as mtp
from models.EmbeddingFromImportance import (
    perform_iterative_recursive_feature_elimination as run_rfe,
)
from models.EmbeddingFromImportance import (
    perform_iterative_sequential_feature_selection as run_sfs,
)
from models.ModelBuilder import Model as _QSARModel
from models.ModelToExcel import ModelDataObjects, ModelToExcel
from models.db_utilities import dataset_utilities_db as du
from models.db_utilities.raw_exp_data_db import ExpDataGetter
from util import predict_constants as pc
from util.database_utilities import DatabaseUtilities
from util.serialization_compat import serialize_model

PROJECT_ROOT: Optional[str] = os.getenv("PROJECT_ROOT")

FEATURE_SELECTION_METHOD_GENETIC_ALGORITHM = "Genetic algorithm"
FEATURE_SELECTION_METHOD_GROUP_CONTRIBUTION = "Group contribution"
FEATURE_SELECTION_METHOD_IMPORTANCE = "Importance"

SNAPSHOT_ID = 4
DUPLICATE_STRATEGY = "id_suffix"

custom_level_styles = {
    "debug": {"color": "cyan"},
    "info": {"color": "yellow"},
    "warning": {"color": "red", "bold": True},
    "error": {"color": "white", "background": "red"},
}

coloredlogs.install(
    level=INFO,
    milliseconds=True,
    level_styles=custom_level_styles,
    fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s (%(filename)s:%(lineno)d)",
)


def _data_backend(backend: Optional[str] = None) -> str:
    selected = (backend or os.getenv("PREDICTOR_DATA_BACKEND", "mongo")).strip().lower()
    if selected not in {"mongo", "postgres"}:
        raise ValueError("PREDICTOR_DATA_BACKEND must be mongo or postgres")
    return selected


def _jsonable(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.to_list()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


@dataclass
class RunConfig:
    dataset_name: str
    qsar_method: str
    descriptor_set_name: str
    ad_measure: List[str]

    dataset_description: Optional[str] = None
    dataset_name_ext: Optional[str] = None
    dataset_description_ext: Optional[str] = None

    splitting_name: str = "RND_REPRESENTATIVE"
    feature_selection_method: str = FEATURE_SELECTION_METHOD_GROUP_CONTRIBUTION
    hyperparameter_grid: Optional[Dict[str, object]] = None
    feature_selection: bool = False
    remove_log_p_descriptors: bool = False
    n_threads: Optional[int] = 10
    scale_features: bool = False
    use_pmml_pipeline: bool = False
    logp_columns: Optional[List[str]] = None
    
    #TODO: dont initialize all the outlier variables if not using outlier removal
    outlier_filter_methods: Optional[List[str]] = None
    outlier_filter_columns: Optional[List[str]] = None
    outlier_filter_trim_mode: Optional[str] = None
    outlier_filter_iqr_k: float = 1.5
    outlier_filter_hampel_k: float = 3.0
    outlier_filter_robust_z_thresh: float = 3.5
    outlier_filter_esd_alpha: float = 0.05
    outlier_filter_esd_max_outliers: int = 10
    binary_cutoff: float = 0.5
    max_descriptor_count: Optional[int] = None
    max_features: Optional[int] = None
    run_rfe: bool = True
    run_sfs: bool = True
    write_to_db: bool = False

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @staticmethod
    def set_hyper_parameters(
        qsar_method: str,
        feature_selection: bool,
        descriptor_set_name: str,
        splitting_name: str,
        dataset_name: str,
        ad_measure: List[str],
    ) -> "RunConfig":
        common = {
            "dataset_name": dataset_name,
            "qsar_method": qsar_method,
            "descriptor_set_name": descriptor_set_name,
            "splitting_name": splitting_name,
            "feature_selection": feature_selection,
            "ad_measure": ad_measure,
        }
        method = qsar_method.lower()
        if method in {"xgb", "lgb", "rf"}:
            grids = {
                "xgb": {"estimator__booster": ["gbtree"]},
                "lgb": {},
                "rf": {"estimator__max_features": ["sqrt", "log2"]},
            }
            return ParametersImportance(**common, hyperparameter_grid=grids[method])
        if method == "knn":
            return ParametersGeneticAlgorithm(
                **common,
                hyperparameter_grid={"estimator__n_neighbors": [3], "estimator__weights": ["distance"]},
            )
        if method in {"reg", "las"}:
            return ParametersGeneticAlgorithm(**common, hyperparameter_grid={})
        if method == "gcm":
            return ParametersGroupContribution(**common, hyperparameter_grid={})
        if method == "svm":
            return ParametersGeneric(**common, hyperparameter_grid={})
        if method == "huber":
            return ParametersHuber(**common, hyperparameter_grid={})
        if method == "ransac":
            return ParametersRansac(**common, hyperparameter_grid={})
        if method == "theil_sen":
            return ParametersTheilSen(**common, hyperparameter_grid={})
        raise ValueError(f"Unsupported qsar_method: {qsar_method}")


@dataclass
class ParametersImportance(RunConfig):
    feature_selection_method: str = FEATURE_SELECTION_METHOD_IMPORTANCE
    n_threads: Optional[int] = 4
    num_generations: int = 1
    use_permutative: bool = True
    use_wards: bool = False
    n_features_to_select: Union[int, str] = "auto"
    min_descriptor_count: int = 30
    max_descriptor_count: int = 40
    n_min: int = 2
    n_max: int = 20
    descriptor_coefficient: float = 0.006
    alpha: float = 0.7
    fraction_of_max_importance: float = field(init=False)
    remove_fragment_descriptors: bool = True
    remove_acnt_descriptors: bool = True

    def __post_init__(self) -> None:
        importance_fractions = {"rf": 0.25, "xgb": 0.03, "lgb": 0.03}
        try:
            self.fraction_of_max_importance = importance_fractions[self.qsar_method.lower()]
        except KeyError as exc:
            raise ValueError(f"Invalid importance method: {self.qsar_method}") from exc


@dataclass
class ParametersGroupContribution(RunConfig):
    feature_selection: bool = True
    min_count: int = 3


@dataclass
class ParametersGeneticAlgorithm(RunConfig):
    feature_selection_method: str = FEATURE_SELECTION_METHOD_GENETIC_ALGORITHM
    num_generations: int = 100
    num_optimizers: int = 100
    num_jobs: int = 4
    n_threads: Optional[int] = None
    max_length: int = 24
    max_features: int = 25
    descriptor_coefficient: float = 0.006
    alpha: float = 0.7
    threshold: int = 1
    elitism: bool = True
    crossover_probability: float = 0.9
    mutation_probability: float = 0.05
    use_wards: bool = False
    remove_fragment_descriptors: bool = True
    remove_acnt_descriptors: bool = True


@dataclass
class ParametersHuber(ParametersGeneticAlgorithm):
    n_threads: Optional[int] = 10
    scale_features: bool = True
    min_descriptor_count: int = 5
    min_count: int = 3


@dataclass
class ParametersTheilSen(ParametersGeneticAlgorithm):
    n_threads: Optional[int] = 10
    scale_features: bool = True
    min_descriptor_count: int = 5
    min_count: int = 3


@dataclass
class ParametersRansac(ParametersGeneticAlgorithm):
    n_threads: Optional[int] = 10
    scale_features: bool = True
    min_descriptor_count: int = 5
    min_count: int = 3


@dataclass
class ParametersGeneric(RunConfig):
    feature_selection: bool = False


@dataclass
class RunState:
    engine: Optional[Engine] = None
    session: Any = None
    cv: object = 5
    is_binary: bool = False
    num_categories: Optional[int] = None

    df_training: Optional[pd.DataFrame] = None
    df_prediction: Optional[pd.DataFrame] = None
    df_external: Optional[pd.DataFrame] = None

    df_cv_dict: Optional[Dict[int, Dict[str, pd.DataFrame]]] = None
    
    #TODO: should the prediction dataframes be stored in the model directly?
    df_pred_training: Optional[pd.DataFrame] = None
    df_pred_test: Optional[pd.DataFrame] = None
    df_pred_cv: Optional[pd.DataFrame] = None
    df_pred_ext: Optional[pd.DataFrame] = None

    df_pv: Optional[pd.DataFrame] = None
    df_pv_external: Optional[pd.DataFrame] = None

    df_dps: Optional[pd.DataFrame] = None
    df_dps_ext: Optional[pd.DataFrame] = None

    def set_is_binary(self) -> None:
        s = self.df_training.iloc[:, 1]
        self.num_categories = 2 if s.isin([0, 1]).all() else 3 if s.isin([0, 1, 2]).all() else None
        self.is_binary = self.num_categories is not None

    def add_cv_info_to_df_training(self) -> None:
        if self.df_cv_dict is None or self.df_training is None:
            return

        frames = []
        for fold_index, (_, fold_dict) in enumerate(sorted(self.df_cv_dict.items())):
            pred_df = fold_dict.get("pred")
            if pred_df is not None and not pred_df.empty:
                frames.append(pred_df[["ID"]].assign(cv_fold=fold_index + 1))

        if frames:
            cv_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["ID"])
            self.df_training = self.df_training.merge(cv_df, on="ID", how="left")


    def save_to_excel(self, file_path: str) -> None:
        used_names = set()
    
        def make_sheet_name(name: str) -> str:
            # Remove invalid Excel sheet name characters
            name = re.sub(r'[:\\/?*\[\]]', '_', str(name))
    
            # Remove leading/trailing apostrophes
            name = name.strip("'")
    
            # Fallback if empty
            if not name:
                name = "Sheet"
    
            base = name[:31]
            sheet_name = base
            i = 1
    
            while sheet_name in used_names:
                suffix = f"_{i}"
                sheet_name = f"{base[:31 - len(suffix)]}{suffix}"
                i += 1
    
            used_names.add(sheet_name)
            return sheet_name
    
        def sanitize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
            df = df.copy()
        
            # Replace infinite values
            df = df.replace([float("inf"), float("-inf")], pd.NA)
        
            # # Convert timezone-aware datetimes to naive if needed
            # for col in df.columns:
            #     if isinstance(df[col].dtype, pd.DatetimeTZDtype):
            #         df[col] = df[col].dt.tz_convert(None)
            #
            # # Convert unsupported object types and neutralize formulas
            # for col in df.columns:
            #     if df[col].dtype == "object":
            #         def clean_value(x):
            #             if isinstance(x, (list, dict, set, tuple)):
            #                 x = str(x)
            #             # Prevent Excel formula interpretation
            #             if isinstance(x, str) and x.startswith("="):
            #                 return "'" + x
            #             return x
            #
            #         df[col] = df[col].apply(clean_value)
            

            from models.ModelToExcel import ExcelFormatter            
            df = ExcelFormatter.handle_accidental_formulas(df)
            return df
    
        with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
            for attr_name, value in self.__dict__.items():
                if isinstance(value, pd.DataFrame) and not value.empty:
                    sheet_name = make_sheet_name(attr_name)
                    safe_df = sanitize_dataframe(value)
                    safe_df.to_excel(writer, sheet_name=sheet_name, index=False)
                    


@dataclass
class RunResult:

    #TODO: should some of these stats be instead stored directly in the model rather than this class? or just copy to model later?
    training_stats: Dict[str, object] = field(default_factory=dict)
    test_stats: Dict[str, object] = field(default_factory=dict)
    cv_stats: Optional[Dict[str, object]] = None
    ext_stats: Optional[Dict[str, object]] = None
    ad_stats: Dict[str, object] = field(default_factory=dict)
    external_ad_stats: Dict[str, object] = field(default_factory=dict)
    stats_dict: Dict[str, Dict[str, object]] = field(default_factory=dict)
    ext_stats_dict: Dict[str, Dict[str, object]] = field(default_factory=dict)
    
    #TODO: move following RunConfig:
    folder_path: str = "" 
    json_path: str = "" 
    detailed_summary_path: str = "" 
    results_dict: Dict[str, object] = field(default_factory=dict)
    write_excel_files: bool = True 
    write_results_dict: bool = True 

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class QSARModel:
    model: Optional[_QSARModel] = None


class StaticHelpers:
    @staticmethod
    def binary_cutoff(config: RunConfig) -> float:
        return float(config.binary_cutoff)

    @staticmethod
    def write_prediction_csvs(df_pred_test: pd.DataFrame, df_pred_ext: Optional[pd.DataFrame], folder_path: str) -> None:
        df_pred_test.to_csv(os.path.join(folder_path, "test set predictions.csv"), index=False)
        if df_pred_ext is not None:
            df_pred_ext.to_csv(os.path.join(folder_path, "external set predictions.csv"), index=False)

    @staticmethod
    def write_plots(
        df_pred_test: pd.DataFrame,
        model: _QSARModel,
        df_pred_cv: Optional[pd.DataFrame],
        folder_path: str,
        df_pred_training: Optional[pd.DataFrame] = None,
    ) -> None:
        training_predictions = df_pred_cv if df_pred_cv is not None else df_pred_training
        mps_training = training_predictions.to_dict(orient="records") if training_predictions is not None else []
        mps_test = df_pred_test.to_dict(orient="records")
        training_label = "Training Set (CV)" if df_pred_cv is not None else "Training Set"
        mtp.generateHistogram2(
            os.path.join(folder_path, "histogram.png"),
            model.propertyName,
            model.unitsModel,
            mps_training,
            mps_test,
            seriesNameTrain=training_label,
            seriesNameTest="Test Set",
        )
        if not model.is_binary:
            mtp.generateScatterPlot2(
                filePathOut=os.path.join(folder_path, "scatter_plot.png"),
                title="Prediction results for " + model.propertyName,
                unitName=model.unitsModel,
                mpsTraining=mps_training,
                mpsTest=mps_test,
                seriesNameTrain=training_label,
                seriesNameTest="Test Set",
            )

    @staticmethod
    def getEngine(connect_args: Optional[dict] = None, backend: Optional[str] = None) -> Optional[Engine]:
        if _data_backend(backend) == "mongo":
            return None
        connect_url = URL.create(
            drivername="postgresql+psycopg2",
            username=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PASSWORD"),
            host=os.getenv("POSTGRES_HOST", "localhost"),
            port=os.getenv("POSTGRES_PORT", 5432),
            database=os.getenv("POSTGRES_DB"),
            **(connect_args or {}),
        )
        return create_engine(connect_url, echo=False)

    @staticmethod
    def getSession(engine: Optional[Engine] = None, backend: Optional[str] = None, repository: Any = None) -> Any:
        if repository is not None:
            return repository
        if engine is None and _data_backend(backend) == "mongo":
            return get_project_repository(backend="mongo")
        if engine is None:
            engine = StaticHelpers.getEngine(backend="postgres")
        return sessionmaker(bind=engine)()

    @staticmethod
    def get_current_user_id() -> str:
        user_id = os.getenv("USER_ID")
        if user_id is None:
            logging.warning("USER_ID environment variable is not set, falling back to default (tmarti02)")
            user_id = "tmarti02"
        return user_id

    @staticmethod
    def ensure_static_session(session: Any) -> Any:
        if is_mongo_repository(session):
            return session
        try:
            session.execute(text("SELECT 1"))
            return session
        except OperationalError:
            try:
                session.close()
            except Exception:
                pass
            return StaticHelpers.getSession(backend="postgres")

    @staticmethod
    def build_output_subfolder(
        params: RunConfig,
        folder_embedding: Optional[Union[str, List[str]]] = None,
        logp_columns: Optional[Union[str, List[str]]] = None,
        include_feature_count: bool = False,
    ) -> str:
        if isinstance(logp_columns, str):
            logp_columns = [logp_columns]
        selected_columns = [c for c in (logp_columns or []) if c]
        if selected_columns:
            subfolder = f"{params.qsar_method}_{'_'.join(selected_columns)}"
        else:
            subfolder = f"{params.qsar_method}_{params.descriptor_set_name}_fs={str(params.feature_selection)}"
        if include_feature_count and params.max_descriptor_count is not None:
            subfolder = f"{subfolder}_max_descriptor_count={str(params.max_descriptor_count)}"
        elif include_feature_count and params.max_features is not None:
            subfolder = f"{subfolder}_max_features={str(params.max_features)}"
        if params.outlier_filter_methods:
            subfolder = f"{subfolder}_outlier_filter_methods={'_'.join(params.outlier_filter_methods)}"
        if folder_embedding is not None:
            subfolder = f"{subfolder}_{folder_embedding}"
        return subfolder

    @staticmethod
    def safe_div(n: Union[int, float], d: Union[int, float, None]) -> float:
        try:
            return n / d if (d is not None and d != 0 and not (isinstance(d, float) and math.isnan(d))) else float("nan")
        except ZeroDivisionError:
            return float("nan")

    @staticmethod
    def add_source_chemical_info(df_pred: pd.DataFrame, df_dps: pd.DataFrame) -> pd.DataFrame:
        df_pred = df_pred.copy()
        df_pred.rename(columns={"id": "canon_qsar_smiles"}, inplace=True)
        df_pred = df_pred.merge(df_dps, on="canon_qsar_smiles", how="left")
        df_pred.rename(columns={"qsar_exp_prop_property_values_id_first": "exp_prop_id"}, inplace=True)
        return df_pred

    @staticmethod
    def add_log_p_martin_columns(
        df_training: Optional[pd.DataFrame],
        df_prediction: Optional[pd.DataFrame],
        cross_validate: bool,
        df_cv_dict: Optional[Dict[int, Dict[str, pd.DataFrame]]] = None,
        df_external: Optional[pd.DataFrame] = None,
    ) -> tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
            warnings.filterwarnings("ignore", message=".*serialized model.*XGBoost.*")
            warnings.filterwarnings("ignore", message=".*old JSON model.*XGBoost.*")

            model_id = "1069"
            prediction_name = "LOGP_Martin"

            from models.db_utilities.dataset_utilities_db import add_model_prediction_to_df

            def add_columns(frame: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
                return None if frame is None else add_model_prediction_to_df(frame, model_id, prediction_name)

            df_training = add_columns(df_training)
            df_prediction = add_columns(df_prediction)
            df_external = add_columns(df_external)

            if cross_validate and df_cv_dict is not None:
                for fold in df_cv_dict.values():
                    fold["train"] = add_columns(fold["train"])
                    fold["pred"] = add_columns(fold["pred"])

        return df_training, df_prediction, df_external

    @staticmethod
    def get_identifier(
        unique_identifier: Optional[str],
        test_stats: Dict[str, object],
        ext_stats: Optional[Dict[str, object]],
    ) -> Optional[str]:
        if unique_identifier is not None and "stat" in unique_identifier:
            if "ext" in unique_identifier:
                unique_identifier = "external_stat"
            elif "test" in unique_identifier:
                unique_identifier = "test_stat"
        if unique_identifier == "time":
            return f"_{int(time.time() * 1000)}"
        if unique_identifier == "external_stat" and ext_stats:
            return f"{'RMSE' if ext_stats.get('RMSE_External') else 'BA'}_external_{ext_stats.get('RMSE_External', ext_stats.get('BA_External', '')):.3f}"
        if unique_identifier == "test_stat" or (unique_identifier == "external_stat" and not ext_stats):
            return f"{'RMSE' if test_stats.get('RMSE_Test') else 'BA'}_test_{test_stats.get('RMSE_Test', test_stats.get('BA_Test', '')):.3f}"
        return None

    @staticmethod
    def feature_selection(
        df_training: pd.DataFrame,
        df_prediction: pd.DataFrame,
        params: RunConfig,
        cv: object = 5,
    ) -> Optional[List[str]]:
        if params.feature_selection_method == FEATURE_SELECTION_METHOD_GENETIC_ALGORITHM:
            embedding, _ = call_build_embedding_ga_db(df_training, df_prediction, params, cv)
        elif params.feature_selection_method == FEATURE_SELECTION_METHOD_IMPORTANCE:
            ip = params
            embedding, _ = call_build_embedding_importance_from_df(
                params.qsar_method,
                df_training,
                df_prediction,
                ip.remove_log_p_descriptors,
                ip.remove_fragment_descriptors,
                ip.remove_acnt_descriptors,
                ip.n_threads,
                ip.num_generations,
                ip.use_permutative,
                ip.run_rfe,
                ip.fraction_of_max_importance,
                ip.min_descriptor_count,
                ip.max_descriptor_count,
                ip.use_wards,
                hyperparameter_grid=ip.hyperparameter_grid,
                run_sfs=ip.run_sfs,
                cv=cv,
                descriptor_coefficient=ip.descriptor_coefficient,
                alpha=ip.alpha,
                n_min=ip.n_min,
                n_max=ip.n_max,
            )
        elif params.feature_selection_method == FEATURE_SELECTION_METHOD_GROUP_CONTRIBUTION:
            embedding = None
        else:
            logging.error("Invalid qsar_method for feature selection: %s", params.qsar_method)
            return None
        return embedding

    @staticmethod
    def create_cv_dict(
        df: pd.DataFrame,
        n: int = 5,
        mode: str = "kfold",
        seed: Optional[int] = None,
        splitter_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[int, Dict[str, pd.DataFrame]]]:
        splitter_kwargs = splitter_kwargs or {}
        split_method = {"kfold": KFold, "stratified": StratifiedKFold, "group": GroupKFold, "time": TimeSeriesSplit}.get(mode)
        if split_method is None:
            logging.error("Invalid mode provided to create_cv_dict.")
            return None
        cv_splitter = split_method(n_splits=n, **splitter_kwargs) if seed is None else split_method(n_splits=n, random_state=seed, **splitter_kwargs)
        if "Property" not in df.columns.to_list():
            logging.error("'Property' must be a column in df provided to create_cv_dict.")
            return None
        X = df.drop(columns=["Property"], inplace=False)
        y = df.Property
        df_cv_dict: Dict[int, Dict[str, pd.DataFrame]] = {}
        for fold, (train_idx, test_idx) in enumerate(cv_splitter.split(X, y)):
            df_cv_dict[fold] = {"train": df.iloc[train_idx].copy(), "pred": df.iloc[test_idx].copy()}
        return df_cv_dict


class ModelBuilder:
    @staticmethod
    def predict(
        model: _QSARModel,
        df: pd.DataFrame,
        tag: str,
        cutoff: float,
        mean_exp_training: Optional[float] = None,
    ) -> tuple[pd.DataFrame, Dict[str, object]]:
        json_predictions = call_do_predictions_from_df(df, model)
        df_predictions = pd.read_json(StringIO(json_predictions), orient="records")
        stats = calculate_statistics_sklearn(
            is_categorical=model.is_binary,
            num_categories=model.num_categories,
            df_predictions=df_predictions,
            tag=tag,
            mean_exp_training=mean_exp_training,
            binary_cutoff=cutoff,
        )
        return df_predictions, stats

    @staticmethod
    def build_and_test_model(
        df_training: pd.DataFrame,
        df_prediction: pd.DataFrame,
        cv: object,
        params: RunConfig,
        embedding: Optional[List[str]],
        is_binary: bool,
    ) -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, object], Dict[str, object], _QSARModel]:
        model = call_build_model_with_preselected_descriptors_from_df(
            params,
            df_training.copy(),
            df_prediction.copy(),
            cv,
            descriptor_names_tsv=embedding,
            filterColumnsInBothSets=True,
        )
        df_predictions_test = pd.read_json(StringIO(call_do_predictions_from_df(df_prediction, model)), orient="records")
        df_predictions_training = pd.read_json(StringIO(call_do_predictions_from_df(df_training, model)), orient="records")
        mean_exp_training = df_training["Property"].mean()
        cutoff = StaticHelpers.binary_cutoff(params)
        training_stats = calculate_statistics_sklearn(
            is_categorical=model.is_binary,
            num_categories=model.num_categories,
            df_predictions=df_predictions_training,
            mean_exp_training=mean_exp_training,
            binary_cutoff=cutoff,
            tag="_Training",
        )
        test_stats = calculate_statistics_sklearn(
            is_categorical=model.is_binary,
            num_categories=model.num_categories,
            df_predictions=df_predictions_test,
            mean_exp_training=mean_exp_training,
            binary_cutoff=cutoff,
            tag="_Test",
        )
        return df_predictions_training, df_predictions_test, training_stats, test_stats, model

    @staticmethod
    def crossvalidate(config: RunConfig, state: RunState, model_obj: QSARModel) -> tuple[pd.DataFrame, Dict[str, object]]:
        logging.info("Start running CV calculations ...")
        df_cv_dict = state.df_cv_dict
        embedding = model_obj.model.embedding
        is_binary = state.is_binary
        num_categories = getattr(model_obj.model, "num_categories", None)

        def _fold_predictions() -> Iterator[pd.DataFrame]:
            for fold_index, (_, fold_dict) in enumerate(sorted(df_cv_dict.items())):
                df_predictions = ModelBuilder.build_and_test_model(
                    fold_dict["train"].copy(),
                    fold_dict["pred"].copy(),
                    config.cv if hasattr(config, "cv") else 5,
                    config,
                    embedding,
                    is_binary,
                )[1]
                yield df_predictions.assign(cv_fold=fold_index + 1)

        df_predictions_all = pd.concat(_fold_predictions(), ignore_index=True)
        cv_stats = calculate_statistics_sklearn(
            is_categorical=is_binary,
            num_categories=num_categories,
            df_predictions=df_predictions_all,
            tag="_CV_Training",
            mean_exp_training=None,
            binary_cutoff=StaticHelpers.binary_cutoff(config),
        )
        logging.info("Done running CV calculations")
        return df_predictions_all, cv_stats


class ModelLoader:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.dbl = DatabaseUtilities(schema="qsar_models", session=self.session)

    def load_model_file(
        self,
        file_path: Union[str, Path],
        username: str,
        fk_model_id: int,
        fk_file_type_id: int,
    ) -> Optional[int]:
        p = Path(file_path)
        if not p.is_file():
            logging.warning("File does not exist: %s", p)
            return None
        try:
            binary_data = p.read_bytes()
            if not binary_data:
                logging.warning("File length is zero: %s", p)
                return None
            record = {
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "created_by": username,
                "file": binary_data,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "updated_by": username,
                "fk_file_type_id": fk_file_type_id,
                "fk_model_id": fk_model_id,
            }
            return self.dbl.create_row(table="model_files", record=record)
        except Exception as exc:
            self.dbl.session.rollback()
            logging.exception("Failed loading model file: %s", exc)
            return None

    def update_model_file(
        self,
        file_path: Union[str, Path],
        username: str,
        fk_model_id: int,
        fk_file_type_id: int,
    ) -> Optional[int]:
        try:
            binary_data = Path(file_path).read_bytes()
            values = {"file": binary_data, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "updated_by": username}
            return self.dbl.update_row(table="model_files", values=values, fk_model_id=fk_model_id, fk_file_type_id=fk_file_type_id)
        except Exception as exc:
            self.dbl.session.rollback()
            logging.exception("Failed updating model file: %s", exc)
            return None

    def add_model_statistics(
        self,
        user: str,
        fk_model_id: int,
        stats_dict_name: str,
        model_statistics_dict: Dict[str, object],
        stats_lookup: Dict[str, int],
        created_at: Any,
        model_statistics_rows: List[Dict[str, object]],
    ) -> None:
        if stats_dict_name not in model_statistics_dict:
            return
        stats = model_statistics_dict[stats_dict_name]
        for stat_name, stat_value in stats.items():
            if "AD" not in stats_dict_name and "Coverage" in stat_name:
                continue
            if stat_name in ("ad_measure", "mae_ratio"):
                continue
            if stat_name not in stats_lookup:
                continue
            if isinstance(stat_value, np.generic):
                stat_value = stat_value.item()
            if stat_value is None or pd.isna(stat_value):
                stat_value = None
            model_statistics_rows.append(
                {
                    "statistic_value": stat_value,
                    "fk_model_id": fk_model_id,
                    "fk_statistic_id": stats_lookup[stat_name],
                    "created_by": user,
                    "updated_by": user,
                    "created_at": created_at,
                    "updated_at": created_at,
                }
            )

    def load_stats(self, results: Dict[str, object], user: str, fk_model_id: int) -> None:
        stats_rows = self.dbl.get_rows("statistics")
        stats_lookup = {row.name: row.id for row in stats_rows}
        created_at = time.strftime("%Y-%m-%d %H:%M:%S")
        model_statistics_rows: List[Dict[str, object]] = []
        for dict_name in ["training_stats", "test_stats", "cv_stats", "test_stats_AD", "ext_stats", "ext_stats_AD"]:
            self.add_model_statistics(user, fk_model_id, dict_name, results["model_statistics"], stats_lookup, created_at, model_statistics_rows)
        if model_statistics_rows:
            self.dbl.create_many("model_statistics", model_statistics_rows)

    def divide_array(self, source: Union[bytes, bytearray], chunksize: int = 26214400) -> Optional[List[Union[bytes, bytearray]]]:
        parts = [source[i : i + chunksize] for i in range(0, len(source), chunksize)]
        logging.info("Size of model bytes=%s", len(source))
        logging.info("# Parts = %s", len(parts))
        if sum(len(p) for p in parts) != len(source):
            return None
        return parts

    def load_model_from_object(
        self,
        user: str,
        model: _QSARModel,
        params: Dict[str, object],
        fk_descriptor_embedding_id: int,
        fk_method_id: int,
        fk_ad_method: int,
    ) -> int:
        created_at = time.strftime("%Y-%m-%d %H:%M:%S")
        model_row = {
            "name": model.modelName,
            "dataset_name": params["dataset_name"],
            "descriptor_set_name": params["descriptor_set_name"],
            "splitting_name": params["splitting_name"],
            "fk_method_id": fk_method_id,
            "fk_descriptor_embedding_id": fk_descriptor_embedding_id,
            "fk_source_id": 3,
            "fk_ad_method": fk_ad_method,
            "hyperparameter_grid": json.dumps(model.hyperparameter_grid),
            "hyperparameters": json.dumps(model.hyperparameters),
            "details": model.get_model_description().encode("utf-8"),
            "details_text": model.get_model_description(),
            "is_public": False,
            "name_ccd": model.modelName,
            "has_qmrf": False,
            "created_by": user,
            "updated_by": user,
            "created_at": created_at,
            "updated_at": created_at,
            "external_dataset_name": model.external_dataset_name,
        }
        new_id = self.dbl.create_row(table="models", record=model_row)
        new_name = f"{user}_{new_id}"
        self.dbl.update_row(
            table="models",
            values={"name": new_name, "name_ccd": new_name, "updated_by": user, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")},
            id=new_id,
        )
        return new_id

    def create_model_bytes(self, bytes_list: List[Dict[str, object]]) -> List[int]:
        try:
            result = self.dbl.create_many(table="model_bytes", records=bytes_list)
            logging.info("Model bytes loaded")
            return result
        except SQLAlchemyError:
            self.session.rollback()
            raise

    def load_model_bytes(self, user: str, model: _QSARModel, fk_model_id: int) -> List[int]:
        model_bytes = serialize_model(model)
        bytes_list = self.divide_array(model_bytes)
        if not bytes_list:
            return []
        created_at = time.strftime("%Y-%m-%d %H:%M:%S")
        bytes_rows = [
            {
                "fk_model_id": fk_model_id,
                "bytes": chunk,
                "created_by": user,
                "updated_by": user,
                "created_at": created_at,
                "updated_at": created_at,
            }
            for chunk in bytes_list
        ]
        return self.create_model_bytes(bytes_rows)

    def normalize_ad_method_name(self, ad_name: str) -> str:
        return ad_name[3:].replace("_", " ").strip() if ad_name.startswith("AD_") else ad_name.replace("_", " ").strip()

    def get_ad_method_id_by_name(self, ad_name: str) -> Optional[int]:
        db_name = self.normalize_ad_method_name(ad_name)
        row_ad_method = self.dbl.get_row("ad_methods", name=db_name)
        if row_ad_method is None:
            logging.warning("Could not find ad_methods row for name=%r (from %r)", db_name, ad_name)
            return None
        return row_ad_method.id

    def build_predictions_ad_estimates_df(
        self,
        df: pd.DataFrame,
        prediction_ids: List[int],
        user: str,
    ) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        if len(df) != len(prediction_ids):
            raise ValueError(f"Row mismatch: df has {len(df)} rows but prediction_ids has {len(prediction_ids)} ids")
        created_at = time.strftime("%Y-%m-%d %H:%M:%S")
        rows: List[Dict[str, object]] = []
        ad_cols = [c for c in df.columns if c.startswith("AD_")]
        for idx, (_, row) in enumerate(df.iterrows()):
            fk_predictions_id = prediction_ids[idx]
            for ad_col in ad_cols:
                db_ad_name = self.normalize_ad_method_name(ad_col)
                fk_ad_method_id = self.get_ad_method_id_by_name(ad_col)
                if fk_ad_method_id is None:
                    continue
                raw_value = row.get(f"{db_ad_name}_value", row.get(ad_col, None))
                conclusion_val = row.get(f"{db_ad_name}_conclusion", row.get(ad_col, None))
                if isinstance(conclusion_val, (bool, np.bool_)):
                    conclusion_text = "TRUE" if conclusion_val else "FALSE"
                elif conclusion_val is None or pd.isna(conclusion_val):
                    conclusion_text = None
                else:
                    conclusion_text = str(conclusion_val)
                reasoning = row.get(f"{db_ad_name}_reasoning", None)
                if reasoning is None or pd.isna(reasoning):
                    cutoff = row.get(f"{db_ad_name}_cutoff", None)
                    if raw_value is not None and not pd.isna(raw_value) and cutoff is not None and not pd.isna(cutoff):
                        reasoning = f"Applicability value {raw_value} compared to cutoff {cutoff} for AD '{db_ad_name}'."
                    else:
                        reasoning = f"Applicability domain evaluation for AD '{db_ad_name}'."
                rows.append(
                    {
                        "created_at": created_at,
                        "created_by": user,
                        "updated_at": created_at,
                        "updated_by": user,
                        "applicability_value": None if raw_value is None or pd.isna(raw_value) else float(raw_value),
                        "conclusion": conclusion_text,
                        "reasoning": reasoning,
                        "fk_ad_method_id": fk_ad_method_id,
                        "fk_predictions_id": fk_predictions_id,
                    }
                )
        return pd.DataFrame(rows)

    def load_predictions(
        self,
        user: str,
        set_name: str,
        df: pd.DataFrame,
        fk_model_id: int,
        fk_splitting_id: Optional[int] = None,
        chunk_size: int = 1000,
    ) -> int:
        if df is None or df.empty:
            logging.info("For %s set, no predictions to load.", set_name)
            return 0
        required_cols = ["canon_qsar_smiles", "pred"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"DataFrame missing required columns: {missing}")
        prediction_df = df.copy()
        prediction_df["canon_qsar_smiles"] = prediction_df["canon_qsar_smiles"].astype(str)
        prediction_df["qsar_predicted_value"] = pd.to_numeric(prediction_df["pred"], errors="coerce")
        if "cv_fold" in prediction_df.columns:
            cv = pd.to_numeric(prediction_df["cv_fold"], errors="coerce")
            if cv.isna().any():
                raise ValueError("cv_fold contains null or non-numeric values.")
            prediction_df["fk_splitting_id"] = cv.astype(int) + 1
        else:
            if fk_splitting_id is None:
                raise ValueError("fk_splitting_id must be provided when cv_fold is not present.")
            prediction_df["fk_splitting_id"] = fk_splitting_id
        prediction_key = ["canon_qsar_smiles", "fk_splitting_id"]
        output_columns = [
            "qsar_predicted_value",
            *[c for c in prediction_df.columns if c.startswith("AD_") or c.endswith(("_value", "_conclusion", "_reasoning", "_cutoff"))],
        ]
        output_columns = list(dict.fromkeys(output_columns))
        conflicting_outputs = prediction_df.groupby(prediction_key, dropna=False)[output_columns].nunique(dropna=False).gt(1).any(axis=1)
        if conflicting_outputs.any():
            conflicting_key = conflicting_outputs[conflicting_outputs].index[0]
            raise ValueError(
                "Duplicate prediction key has conflicting predicted or applicability-domain outputs: "
                f"canon_qsar_smiles={conflicting_key[0]!r}, fk_splitting_id={conflicting_key[1]!r}."
            )
        if prediction_df.duplicated(subset=prediction_key).any():
            prediction_df = prediction_df.drop_duplicates(subset=prediction_key, keep="first").reset_index(drop=True)
        total_count = 0
        try:
            for start in range(0, len(prediction_df), chunk_size):
                batch_df = prediction_df.iloc[start : start + chunk_size].copy()
                created_at = time.strftime("%Y-%m-%d %H:%M:%S")
                rows_df = batch_df[["canon_qsar_smiles", "qsar_predicted_value", "fk_splitting_id"]].copy()
                rows_df["fk_model_id"] = fk_model_id
                rows_df["created_by"] = user
                rows_df["updated_by"] = user
                rows_df["created_at"] = created_at
                rows_df["updated_at"] = created_at
                prediction_ids = self.dbl.create_many(table="predictions", records=rows_df.replace({np.nan: None}).to_dict(orient="records"), commit=False)
                total_count += len(prediction_ids)
                ad_cols = [c for c in batch_df.columns if c.startswith("AD_")]
                if ad_cols:
                    ad_df = self.build_predictions_ad_estimates_df(batch_df, prediction_ids, user)
                    if not ad_df.empty:
                        self.dbl.create_many(table="predictions_ad_estimates", records=ad_df.replace({np.nan: None}).to_dict(orient="records"), commit=False)
                self.dbl.session.commit()
        except SQLAlchemyError:
            self.dbl.session.rollback()
            raise
        return total_count

    def create_method(self, user: str, is_binary: bool, fullMethodName: str) -> int:
        created_at = time.strftime("%Y-%m-%d %H:%M:%S")
        record = {
            "created_by": user,
            "updated_by": user,
            "created_at": created_at,
            "updated_at": created_at,
            "description": "todo",
            "is_binary": is_binary,
            "name": fullMethodName,
            "description_url": "todo",
        }
        return self.dbl.create_row("methods", record)

    def create_descriptor_embedding_from_params(self, user: str, results: Dict[str, object]) -> int:
        params = results["params"]
        epoch_ms = time.time_ns() // 1_000_000
        created_at = time.strftime("%Y-%m-%d %H:%M:%S")
        descriptor_embedding = {
            "name": "_".join([params["dataset_name"], params["descriptor_set_name"], str(epoch_ms)]),
            "description": "Genetic algorithm with RFE and SFS",
            "dataset_name": params["dataset_name"],
            "descriptor_set_name": params["descriptor_set_name"],
            "qsar_method": params["qsar_method"],
            "splitting_name": params["splitting_name"],
            "embedding_tsv": "\t".join(results["model_details"]["embedding"]),
            "importance_tsv": "Not used",
            "created_by": user,
            "updated_by": user,
            "created_at": created_at,
            "updated_at": created_at,
        }
        return self.dbl.create_row(table="descriptor_embeddings", record=descriptor_embedding)

    def load_model(
        self,
        user: str,
        model: _QSARModel,
        results: Dict[str, object],
        df_pred_training: pd.DataFrame,
        df_pred_test: pd.DataFrame,
        df_pred_cv: Optional[pd.DataFrame],
        folder_path: str,
        df_pred_external: Optional[pd.DataFrame] = None,
    ) -> None:
        params = results["params"]
        embedding_tsv = "\t".join(results["model_details"]["embedding"])
        embedding_row = self.dbl.get_row("descriptor_embeddings", embedding_tsv=embedding_tsv, dataset_name=params["dataset_name"])
        fk_descriptor_embedding_id = embedding_row.id if embedding_row is not None else self.create_descriptor_embedding_from_params(user, results)
        if fk_descriptor_embedding_id is None:
            raise RuntimeError("Unable to create descriptor embedding")
        is_binary = results["model_details"]["is_binary"]
        method_name = results["model_details"]["qsar_method"]
        full_method_name = method_name + ("_classifier" if is_binary else "_regressor")
        row_method = self.dbl.get_row("methods", name=full_method_name)
        fk_method_id = row_method.id if row_method is not None else self.create_method(user, is_binary, full_method_name)
        ad_measure = " and ".join(params["ad_measure"])
        row_ad_method = self.dbl.get_row("ad_methods", name=ad_measure)
        if row_ad_method is None:
            raise RuntimeError(f"Cant find fk for ad_measure={ad_measure}")
        fk_ad_method = row_ad_method.id
        fk_model_id = self.load_model_from_object(user, model, params, fk_descriptor_embedding_id, fk_method_id, fk_ad_method)
        model.modelId = fk_model_id
        results["model_details"]["modelId"] = fk_model_id
        self.load_model_bytes(user, model, fk_model_id)
        self.load_stats(results, user, fk_model_id)
        self.load_predictions(user, "training", df_pred_training, fk_model_id, fk_splitting_id=1)
        self.load_predictions(user, "test", df_pred_test, fk_model_id, fk_splitting_id=1)
        self.load_predictions(user, "training cv", df_pred_cv, fk_model_id)
        if df_pred_external is not None:
            self.load_predictions(user, "external", df_pred_external, fk_model_id, fk_splitting_id=43)
        if not is_binary:
            self.load_model_file(os.path.join(folder_path, "scatter_plot.png"), user, fk_model_id, 3)
        self.load_model_file(os.path.join(folder_path, "histogram.png"), user, fk_model_id, 4)


class RunDataset:
    def generate_params_from_model_id(self, model_id: int) -> RunConfig:
        if not isinstance(model_id, int) or isinstance(model_id, bool) or model_id < 1:
            raise ValueError("model_id must be a positive integer")
        model = ModelInitializer().initModel(model_id)
        if model is None:
            raise LookupError(f"Model {model_id} could not be loaded from the database")
        qsar_method = getattr(model, "qsar_method", None) or getattr(model, "regressor_name", None)
        dataset_name = getattr(model, "datasetName", None)
        descriptor_set_name = getattr(model, "descriptorSetName", None)
        splitting_name = getattr(model, "splittingName", None)
        embedding = getattr(model, "embedding", None)
        if not all(isinstance(value, str) and value for value in (qsar_method, dataset_name, descriptor_set_name, splitting_name)):
            raise ValueError(f"Model {model_id} is missing required metadata")
        if not isinstance(embedding, list) or not embedding or not all(isinstance(descriptor, str) for descriptor in embedding):
            raise ValueError(f"Model {model_id} does not have a saved descriptor embedding")
        ad_measure_name = getattr(model, "applicabilityDomainName", None)
        ad_measure = ad_measure_name.split(" and ") if ad_measure_name else []
        hyperparameters = RunConfig.set_hyper_parameters(qsar_method, False, descriptor_set_name, splitting_name, dataset_name, ad_measure)
        selected_parameters = getattr(model, "hyperparameters", None)
        if isinstance(selected_parameters, dict):
            hyperparameters.hyperparameter_grid = {name: [value] for name, value in selected_parameters.items()}
        else:
            stored_grid = getattr(model, "hyperparameter_grid", None)
            if not isinstance(stored_grid, dict):
                raise ValueError(f"Model {model_id} does not have saved hyperparameter configuration")
            hyperparameters.hyperparameter_grid = deepcopy(stored_grid)
        return hyperparameters

    def generate_params(
        self,
        dataset_name: Optional[str] = None,
        dataset_name_ext: Optional[str] = None,
        qsar_method: Optional[str] = None,
        embedding: Optional[List[str]] = None,
        folder_embedding: Optional[str] = None,
        cross_validate: bool = True,
        run_AD: bool = True,
        feature_selection: Optional[bool] = None,
        fs_previous_embedding: bool = True,
        hyperparameters: Optional[Union[RunConfig, Dict[str, object]]] = None,
        descriptor_set_name: Optional[str] = None,
        splitting_name: Optional[str] = None,
        ad_measure: Optional[List[str]] = None,
        add_LOGP_Martin: bool = False,
        logp_columns: Optional[Union[str, List[str]]] = None,
        write_to_db: bool = False,
        user: str = "",
        unique_identifier: Optional[str] = None,
        append_to_models_folder: str = "",
        subfolder: Optional[str] = None,
        save_initial_dfs: bool = False,
        outlier_filter_methods: Optional[List[str]] = None,
        include_feature_count_in_subfolder: bool = False,
        engine: Optional[Engine] = None,
        session: Optional[Session] = None,
        df_training: Optional[pd.DataFrame] = None,
        df_prediction: Optional[pd.DataFrame] = None,
        df_external: Optional[pd.DataFrame] = None,
        df_cv_dict: Optional[Dict[int, Dict[str, pd.DataFrame]]] = None,
        write_excel_files: bool = True,
        write_results_dict: bool = True,
    ) -> tuple[RunConfig, RunState, RunResult]:
        if hyperparameters is None:
            if dataset_name is None or qsar_method is None:
                raise ValueError("dataset_name and qsar_method are required without hyperparameters")
            descriptor_set_name = descriptor_set_name or "WebTEST-default"
            splitting_name = splitting_name or "RND_REPRESENTATIVE"
            if feature_selection is None:
                feature_selection = qsar_method not in {"gcm", "svm"}
            ad_measure = list(ad_measure) if ad_measure is not None else [
                pc.Applicability_Domain_TEST_Embedding_Euclidean,
                pc.Applicability_Domain_TEST_All_Descriptors_Euclidean,
            ]
            hyperparameters = RunConfig.set_hyper_parameters(
                qsar_method, feature_selection, descriptor_set_name, splitting_name, dataset_name, list(ad_measure)
            )
        state = RunState(
            engine=engine,
            session=session,
            df_training=df_training,
            df_prediction=df_prediction,
            df_external=df_external,
            df_cv_dict=df_cv_dict,
        )
        result = RunResult(write_excel_files=write_excel_files, write_results_dict=write_results_dict)
        self.post_init(hyperparameters, state, result, embedding, folder_embedding, append_to_models_folder, subfolder, include_feature_count_in_subfolder)
        return hyperparameters, state, result

    def post_init(
        self,
        config: RunConfig,
        state: RunState,
        result: RunResult,
        embedding: Optional[List[str]],
        folder_embedding: Optional[str],
        append_to_models_folder: str,
        subfolder: Optional[str],
        include_feature_count_in_subfolder: bool,
    ) -> None:
        backend = _data_backend()
        if backend == "mongo":
            state.session = state.session or get_project_repository(backend="mongo")
        else:
            state.engine = state.engine or StaticHelpers.getEngine(backend="postgres")
            state.session = state.session or StaticHelpers.getSession(engine=state.engine, backend="postgres")
        if config.outlier_filter_methods and config.outlier_filter_columns is None:
            config.outlier_filter_columns = ["Property"]
        if config.outlier_filter_methods and config.outlier_filter_trim_mode is None:
            config.outlier_filter_trim_mode = "remove"
        subfolder = subfolder or StaticHelpers.build_output_subfolder(
            config, folder_embedding, config.logp_columns, include_feature_count=include_feature_count_in_subfolder
        )
        result.folder_path = os.path.join(PROJECT_ROOT, "data", "models" + append_to_models_folder, config.dataset_name, subfolder)
        Path(result.folder_path).mkdir(parents=True, exist_ok=True)

        if config.dataset_name_ext is None:
            if config.dataset_name == "KOC v1 modeling" or config.dataset_name == "KOC v2 modeling":
                config.dataset_name_ext = "KOC v2 external"
            elif config.dataset_name == "ECOTOX_2024_12_12_96HR_Fish_LC50_v3a modeling":
                config.dataset_name_ext = "QSAR_Toolbox_96HR_Fish_LC50_v3 modeling"
            elif config.dataset_name == "ECOTOX_2024_12_12_96HR_Fish_LC50_v3b modeling":
                config.dataset_name_ext = "QSAR_Toolbox_96HR_Fish_LC50_v3b modeling"
            elif config.dataset_name == "exp_prop_BCF_v1_modeling":
                config.dataset_name_ext = "exp_prop_BCF_v1_external"

    def ensure_session(self, state: RunState) -> Any:
        if is_mongo_repository(state.session):
            return state.session
        try:
            state.session.execute(text("SELECT 1"))
            return state.session
        except OperationalError:
            try:
                state.session.close()
            except Exception:
                pass
            state.session = StaticHelpers.getSession(backend="postgres")
            return state.session

    def query_dataframes(self, config: RunConfig, state: RunState) -> None:
        if state.df_training is None or state.df_prediction is None:
            self.ensure_session(state)
            state.df_training, state.df_prediction = du.get_training_prediction_instances(
                state.session, config.dataset_name, config.descriptor_set_name, config.splitting_name
            )
        if state.df_external is None and config.dataset_name_ext is not None:
            self.ensure_session(state)
            state.df_external = du.get_instances_excluding(state.session, config.dataset_name_ext, config.dataset_name, config.descriptor_set_name)

    def apply_outlier_filtering(self, config: RunConfig, state: RunState) -> None:
        if config.outlier_filter_methods:
            state.df_training, _ = apply_outlier_filter(
                state.df_training,
                columns=config.outlier_filter_columns,
                methods=config.outlier_filter_methods,
                target_col="Property",
                trim_mode=config.outlier_filter_trim_mode,
                iqr_k=config.outlier_filter_iqr_k,
                hampel_k=config.outlier_filter_hampel_k,
                robust_z_thresh=config.outlier_filter_robust_z_thresh,
                esd_alpha=config.outlier_filter_esd_alpha,
                esd_max_outliers=config.outlier_filter_esd_max_outliers,
            )

    def setup_cross_validation(self, config: RunConfig, state: RunState) -> None:
        if state.df_cv_dict is None:
            self.ensure_session(state)
            state.df_cv_dict = du.get_training_cv_instances(state.session, config.dataset_name, config.descriptor_set_name)
        _, _, state.cv, _ = du.make_cv_for_base_training(state.df_training, state.df_cv_dict, "ID", "Property")

    def setup_logp_martin(self, config: RunConfig, state: RunState) -> None:
        if getattr(config, "add_LOGP_Martin", False):
            state.df_training, state.df_prediction, state.df_external = StaticHelpers.add_log_p_martin_columns(
                state.df_training,
                state.df_prediction,
                state.df_cv_dict is not None,
                state.df_cv_dict,
                df_external=state.df_external,
            )

    def run_feature_selection(self, config: RunConfig, state: RunState) -> Optional[List[str]]:
        return StaticHelpers.feature_selection(state.df_training, state.df_prediction, config, state.cv) if config.feature_selection else None

    def run_model_building(self, config: RunConfig, state: RunState, result: RunResult, model_obj: QSARModel, embedding) -> None:
        state.df_pred_training, state.df_pred_test, result.training_stats, result.test_stats, model_obj.model = ModelBuilder.build_and_test_model(
            state.df_training, state.df_prediction, state.cv, config, embedding, state.is_binary
        )
        logging.info("Done running model building")

    def run_cross_validation(self, config: RunConfig, state: RunState, result: RunResult, model_obj: QSARModel) -> None:
        if state.df_cv_dict is not None:
            state.df_pred_cv, result.cv_stats = ModelBuilder.crossvalidate(config, state, model_obj)

    def generate_external_stats(self, config: RunConfig, state: RunState, result: RunResult, model_obj: QSARModel) -> None:
        if state.df_external is not None:
            state.df_pred_ext, result.ext_stats = ModelBuilder.predict(
                model=model_obj.model,
                df=state.df_external,
                tag="_External",
                cutoff=config.binary_cutoff,
                mean_exp_training=state.df_training["Property"].mean(),
            )

    def run_applicability_domain(self, config: RunConfig, state: RunState, result: RunResult, model_obj: QSARModel) -> None:
        result.stats_dict = {}
        result.ext_stats_dict = {}
        if not config.ad_measure:
            return
        for ad_measure in config.ad_measure:
            state.df_pred_test = self.runAD(
                state.df_training,
                state.df_prediction,
                config,
                model_obj.model.embedding,
                state.df_pred_test,
                ad_measure,
                result.stats_dict,
                is_binary=state.is_binary,
                is_external=False,
            )
        if len(config.ad_measure) > 1:
            adu.generate_consensus_ad(state.df_pred_test, result.stats_dict, config.ad_measure, is_binary=state.is_binary, is_external=False)
        if state.df_external is not None:
            for ad_measure in config.ad_measure:
                state.df_pred_ext = self.runAD(
                    state.df_training,
                    state.df_external,
                    config,
                    model_obj.model.embedding,
                    state.df_pred_ext,
                    ad_measure,
                    result.ext_stats_dict,
                    is_binary=state.is_binary,
                    is_external=True,
                )
            if len(config.ad_measure) > 1:
                adu.generate_consensus_ad(state.df_pred_ext, result.ext_stats_dict, config.ad_measure, is_binary=state.is_binary, is_external=True)

    def extract_ad_stats(self, config: RunConfig, result: RunResult) -> None:
        ad_measure_final = " and ".join(config.ad_measure) if config.ad_measure else None
        ad_measure_final_external = ad_measure_final + " External" if ad_measure_final else None
        result.ad_stats = result.stats_dict.get(ad_measure_final) or {}
        external_ad_stats = result.ext_stats_dict.get(ad_measure_final_external) or {}
        mapping = {
            "ad_measure": "ad_measure_external",
            "MAE_External_inside_AD": "MAE_External_inside_AD",
            "MAE_External_outside_AD": "MAE_External_outside_AD",
            "mae_ratio": "mae_ratio_external",
            "Coverage_External": "Coverage_External",
            "BA_External_inside_AD": "BA_External_inside_AD",
            "BA_External_outside_AD": "BA_External_outside_AD",
            "ba_ratio": "ba_ratio_external",
        }
        result.external_ad_stats = {mapping.get(k, k): v for k, v in external_ad_stats.items()}

    def get_mapped_property_values_from_db(self, config: RunConfig, state: RunState) -> None:
        session = self.ensure_session(state)
        edg = ExpDataGetter()
        state.df_pv, _ = edg.get_mapped_property_values(session, config.dataset_name, SNAPSHOT_ID, duplicate_strategy=DUPLICATE_STRATEGY)
        state.df_dps = du.getMappedDatapoints(session, config.dataset_name)

        if state.df_external is not None and config.dataset_name_ext is not None:
            state.df_dps_ext = du.getMappedDatapoints(session, config.dataset_name_ext)
            state.df_pv_external, _ = edg.get_mapped_property_values(session, config.dataset_name_ext, 
                                                                     SNAPSHOT_ID, 
                                                                     duplicate_strategy=DUPLICATE_STRATEGY)
            

    def add_source_chemical_info_to_dfs(self, state: RunState) -> None:
        if state.df_dps is not None:
            state.df_pred_training = StaticHelpers.add_source_chemical_info(state.df_pred_training, state.df_dps)
            state.df_pred_test = StaticHelpers.add_source_chemical_info(state.df_pred_test, state.df_dps)
            if state.df_pred_cv is not None:
                state.df_pred_cv = StaticHelpers.add_source_chemical_info(state.df_pred_cv, state.df_dps)
        if state.df_external is not None and state.df_dps_ext is not None and state.df_pred_ext is not None:
            state.df_pred_ext = StaticHelpers.add_source_chemical_info(state.df_pred_ext, state.df_dps_ext)

    def create_dirs(self, config: RunConfig, state: RunState, result: RunResult) -> None:
        identifier = StaticHelpers.get_identifier(None, result.test_stats, result.ext_stats)
        result.json_path = os.path.join(result.folder_path, f"results_{identifier}.json") if identifier else os.path.join(result.folder_path, "results.json")
        result.detailed_summary_path = os.path.join(result.folder_path, f"detailed_summary_{identifier}.xlsx") if identifier else os.path.join(result.folder_path, "detailed_summary.xlsx")

    def append_info_to_model_object(self, config: RunConfig, state: RunState, result: RunResult, model_obj: QSARModel) -> None:
        session = self.ensure_session(state)

        dataset_info = du.get_dataset_details(session, config.dataset_name)
        dsstox_mapping_strategy = json.loads(dataset_info["dsstox_mapping_strategy"])
        model = model_obj.model
        model.propertyName = dataset_info["property_name"]
        model.qsarReadyRuleSet = dsstox_mapping_strategy.get("qsarReadyRuleSet", "qsar-ready")
        model.propertyDescription = dataset_info["property_description"]
        model.unitsModel = dataset_info["units_model"]
        model.unitsDisplay = dataset_info["units_display"]
        model.modelName = StaticHelpers.get_current_user_id() + "_" + str(time.time_ns() // 1_000_000)
        model.datasetName = config.dataset_name
        model.datasetDescription = dataset_info["dataset_description"]

        if config.dataset_name_ext:
            dataset_info_ext = du.get_dataset_details(state.session, config.dataset_name_ext)
            model.external_dataset_name = config.dataset_name_ext
            model.external_dataset_description = dataset_info_ext["dataset_description"]

        model.omitSalts = dsstox_mapping_strategy["omitSalts"]
        model.applicabilityDomainName = " and ".join(config.ad_measure) if config.ad_measure else None
        model.num_training = state.df_training.shape[0]
        model.num_prediction = state.df_prediction.shape[0]
        model.descriptorSetName = config.descriptor_set_name
        model.df_preds_training_cv = state.df_pred_cv
        model.df_preds_test = state.df_pred_test
        model.modelStatistics = (result.training_stats or {}) | (result.cv_stats or {}) | (result.test_stats or {}) | (result.ad_stats or {}) | (result.ext_stats or {}) | (result.external_ad_stats or {})
        model.df_training = state.df_training
        model.df_prediction = state.df_prediction
        model.modelMethod = getattr(model, "regressor_name", None) or getattr(model, "qsar_method", None)
        model.modelMethodDescription = getattr(model, "description", None)
        model.subfolder = os.path.basename(result.folder_path)

    def create_results_dict(self, config: RunConfig, state: RunState, result: RunResult, model_obj: QSARModel) -> Dict[str, object]:
        results_dict = {"params": config.to_dict()}
        md = model_obj.model.get_model_description_dict()
        results_dict["model_details"] = md
        embedding = getattr(model_obj.model, "embedding", None)
        md["embedding_len"] = len(embedding) if embedding is not None else 0
        md["qsar_method_description"] = md.pop("description")
        md["qsar_method_description_url"] = md.pop("description_url")
        md.pop("descriptorService", None)
        md.pop("training_descriptor_std_devs", None)
        md.pop("training_descriptor_means", None)
        md["splittingName"] = config.splitting_name
        md["descriptor_set_name"] = config.descriptor_set_name
        results_dict["model_statistics"] = {}
        if result.training_stats:
            results_dict["model_statistics"]["training_stats"] = dict(result.training_stats)
        if result.cv_stats:
            results_dict["model_statistics"]["cv_stats"] = dict(result.cv_stats)
        if result.test_stats:
            results_dict["model_statistics"]["test_stats"] = dict(result.test_stats)
        if result.ext_stats:
            results_dict["model_statistics"]["ext_stats"] = dict(result.ext_stats)
        if result.stats_dict:
            results_dict["model_statistics"]["test_stats_all_AD"] = result.stats_dict
        result.results_dict = results_dict
        return results_dict

    def write_object_json(self, obj: Any, file_path: Union[str, Path]) -> None:
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(_jsonable(obj), f, indent=2, ensure_ascii=False)

    def write_debug_jsons(self, config: RunConfig, state: RunState, result: RunResult, model_obj: QSARModel, folder_path: Optional[Union[str, Path]] = None) -> None:
        folder = Path(folder_path or result.folder_path)
        folder.mkdir(parents=True, exist_ok=True)
        self.write_object_json(config, folder / "run_config.json")
        self.write_object_json(state, folder / "run_state.json")
        self.write_object_json(result, folder / "run_result.json")
        self.write_object_json(model_obj, folder / "qsar_model.json")

    def runAD(
        self,
        df_training: pd.DataFrame,
        df_prediction: pd.DataFrame,
        params: RunConfig,
        embedding: Optional[List[str]],
        df_predictions: pd.DataFrame,
        ad_measure: str,
        stats_dict: Dict[str, Dict[str, object]],
        is_binary: bool = False,
        is_external: bool = False,
    ) -> pd.DataFrame:
        tag = pc.TAG_EXTERNAL if is_external else pc.TAG_TEST
        stat_insert = "External" if is_external else "Test"
        df_ad_output, _ = adu.generate_applicability_domain_with_preselected_descriptors_from_dfs(
            train_df=df_training.copy(),
            test_df=df_prediction.copy(),
            remove_log_p=params.remove_log_p_descriptors,
            embedding=embedding,
            applicability_domain=ad_measure,
            filterColumnsInBothSets=False,
            returnTrainingAD=False,
        )
        count = df_ad_output.shape[0]
        count_inside = df_ad_output["AD"].eq(True).sum()
        coverage_ad = count_inside / count if count else float("nan")
        col_ad = "AD_" + ad_measure.replace(" ", "_")
        df_predictions = df_predictions.merge(df_ad_output.rename(columns={"idTest": "id"})[["id", "AD"]], on="id", how="left").rename(columns={"AD": col_ad})
        inside_mask = df_predictions[col_ad].eq(True)
        outside_mask = df_predictions[col_ad].eq(False)
        df_inside = df_predictions.loc[inside_mask, ["exp", "pred"]].copy()
        df_outside = df_predictions.loc[outside_mask, ["exp", "pred"]].copy()
        cutoff = getattr(params, "cutoff", getattr(params, "classification_cutoff", 0.5))
        stats_inside = calculate_statistics_sklearn(is_categorical=is_binary, num_categories=None, df_predictions=df_inside, tag=tag, binary_cutoff=cutoff)
        stats_outside = calculate_statistics_sklearn(is_categorical=is_binary, num_categories=None, df_predictions=df_outside, tag=tag, binary_cutoff=cutoff)
        if is_binary:
            ba_inside = stats_inside.get(pc.BALANCED_ACCURACY + tag, float("nan"))
            ba_outside = stats_outside.get(pc.BALANCED_ACCURACY + tag, float("nan"))
            stats = {
                "ad_measure": ad_measure,
                f"BA_{stat_insert}_inside_AD": ba_inside,
                f"BA_{stat_insert}_outside_AD": ba_outside,
                "ba_ratio": StaticHelpers.safe_div(ba_inside, ba_outside),
                f"Coverage_{stat_insert}": coverage_ad,
            }
        else:
            mae_inside = stats_inside.get(pc.MAE + tag, float("nan"))
            mae_outside = stats_outside.get(pc.MAE + tag, float("nan"))
            stats = {
                "ad_measure": ad_measure,
                f"MAE_{stat_insert}_inside_AD": mae_inside,
                f"MAE_{stat_insert}_outside_AD": mae_outside,
                "mae_ratio": StaticHelpers.safe_div(mae_outside, mae_inside),
                f"Coverage_{stat_insert}": coverage_ad,
            }
        stats_dict[f"{ad_measure}{' External' if is_external else ''}"] = stats
        return df_predictions

    def _write_to_mongo(self, state: RunState, result: RunResult, model_obj: QSARModel) -> None:
        from db.mongo_model_data import allocate_model_id, publish_model

        repository = self.ensure_session(state)
        model = model_obj.model
        model.modelId = allocate_model_id(repository, model)
        result.results_dict["model_details"]["modelId"] = model.modelId
        model_bytes = serialize_model(model)
        files = {2: Path(result.detailed_summary_path)}
        files.update({type_id: file_path for type_id, file_path in {3: Path(result.folder_path) / "scatter_plot.png", 4: Path(result.folder_path) / "histogram.png"}.items() if file_path.is_file()})
        publish_model(repository, model, result.results_dict, files=files, model_bytes=model_bytes)


    def write_files(self, config: RunConfig, state: RunState, result: RunResult, model_obj: QSARModel) -> None:
        
        StaticHelpers.write_prediction_csvs(state.df_pred_test, state.df_pred_ext, result.folder_path)
        StaticHelpers.write_plots(state.df_pred_test, model_obj.model, state.df_pred_cv, result.folder_path, state.df_pred_training)
    
        if result.write_results_dict:
            with open(result.json_path, "w", encoding="utf-8") as json_file:
                json.dump(result.results_dict, json_file, indent=4)
    
        if result.write_excel_files:
            mdo = ModelDataObjects(
                model=model_obj.model,
                df_pv=state.df_pv,
                df_pv_external=state.df_pv_external,
                df_gmd=state.df_dps,
                df_gmd_external=state.df_dps_ext,
                training_cv_predictions_df=state.df_pred_cv,#TODO: does the code already pull it from the model object? i.e. dont need to pass?
                test_set_predictions_df=state.df_pred_test,
                external_predictions_df=state.df_pred_ext,
            )
            
            # logging.info("External predictions present: %s", state.df_pred_ext is not None)
            # if state.df_pred_ext is not None:
            #     logging.info("External predictions shape: %s", state.df_pred_ext.shape)
            #     logging.info("External predictions columns: %s", list(state.df_pred_ext.columns))
    
            # If you want the external predictions sheet when using a precomputed external prediction DF,
            # let ModelToExcel derive it from the model object / model data object state.
            ModelToExcel(mdo, result.detailed_summary_path).create_excel()
    
        if config.write_to_db:
            if _data_backend() == "mongo":
                self._write_to_mongo(state, result, model_obj)
            else:
                self.ensure_session(state)
                ml = ModelLoader(state.session)
                ml.load_model(
                    StaticHelpers.get_current_user_id(),
                    model_obj.model,
                    result.results_dict,
                    state.df_pred_training,
                    state.df_pred_test,
                    state.df_pred_cv,
                    result.folder_path,
                    df_pred_external=state.df_pred_ext,
                )
    def run(self, config: RunConfig, state: RunState, result: RunResult, model_obj: QSARModel) -> _QSARModel:
        logging.info("Start RunDataset")
        logging.info(f"\tdataset_name = {config.dataset_name}")
        logging.info(f"\tqsar_method = {config.qsar_method}")
        logging.info(f"\tdescriptor_set_name = {config.descriptor_set_name}")
        logging.info(f"\tfeature_selection = {config.feature_selection}")

        self.query_dataframes(config, state)
        logging.info("Done query_dataframes")

        state.set_is_binary()
        self.apply_outlier_filtering(config, state)
        self.setup_cross_validation(config, state)
        self.setup_logp_martin(config, state)

        embedding = self.run_feature_selection(config, state) or None

        if config.feature_selection and config.qsar_method == "huber":
            original_feature_count = state.df_training.shape[1] - 2
            selected_feature_count = len(embedding) if embedding is not None else 0
            if embedding is None or selected_feature_count >= original_feature_count:
                raise ValueError(
                    f"Huber feature selection did not reduce the feature set. "
                    f"Selected {selected_feature_count} features from {original_feature_count}."
                )

        self.run_model_building(config, state, result, model_obj, embedding)
        self.run_cross_validation(config, state, result, model_obj)
        self.generate_external_stats(config, state, result, model_obj)
        self.run_applicability_domain(config, state, result, model_obj)
        state.add_cv_info_to_df_training()
        self.extract_ad_stats(config, result)
        self.get_mapped_property_values_from_db(config, state)
        self.add_source_chemical_info_to_dfs(state)
        self.create_dirs(config, state, result)
        self.append_info_to_model_object(config, state, result, model_obj)
        self.create_results_dict(config, state, result, model_obj)
        self.write_files(config, state, result, model_obj)
        return model_obj.model


def test_run_dataset() -> None:
    """Run the database-backed KOC example configuration."""
    runner = RunDataset()
    write_to_db = False
    dataset_name = "KOC v2 modeling"
    descriptor_set_name = "WebTEST-default"
    qsar_method = "rf"

    feature_selection = False
    append_to_models_folder = "_RunDataset_test"
    ad_measure_model = [pc.Applicability_Domain_TEST_Embedding_Euclidean, pc.Applicability_Domain_TEST_Fragment_Counts]

    config, state, result = runner.generate_params(
        dataset_name=dataset_name,
        qsar_method=qsar_method,
        feature_selection=feature_selection,
        descriptor_set_name=descriptor_set_name,
        ad_measure=ad_measure_model,
        write_to_db=write_to_db,
        append_to_models_folder=append_to_models_folder,
    )

    model_obj = QSARModel()
    runner.run(config, state, result, model_obj)

    excel_path_dfs = os.path.join(result.folder_path, "dfs.xlsx")
    state.save_to_excel(excel_path_dfs) #for debugging dfs


def test_customized_run() -> None:
    """Run a test of RunDataset using a copied run configuration from run_case_studies1.py with customization options"""
    dataset_name = "exp_prop_BCF_v1_modeling"
    qsar_method = "knn"
    write_to_db = False
    append_to_models_folder = "_RunDataset_test"

    ad_measure = [
        pc.Applicability_Domain_TEST_Embedding_Euclidean,
        pc.Applicability_Domain_TEST_Fragment_Counts,
    ]
    hyperparameters = {
        "max_features": 25,
        "descriptor_coefficient": 0.006,
    }

    runner = RunDataset()
    config, state, result = runner.generate_params(
        dataset_name=dataset_name,
        qsar_method=qsar_method,
        write_to_db=write_to_db,
        append_to_models_folder=append_to_models_folder,
        ad_measure=ad_measure,
        hyperparameters=hyperparameters,
    )

    model_obj = QSARModel()
    runner.run(config, state, result, model_obj)
    print(json.dumps(result.to_dict(), indent=4))


def test_wrongly_customized_run() -> None:
    """Run a test of RunDataset using an intentionally misconfigured run configuration to test error handling."""
    dataset_name = "exp_prop_BCF_v1_modeling"
    qsar_method = "knn"
    write_to_db = False
    append_to_models_folder = "_RunDataset_test"

    ad_measure = [
        pc.Applicability_Domain_TEST_Embedding_Euclidean,
        pc.Applicability_Domain_TEST_Fragment_Counts,
    ]
    hyperparameters = {
        "max_features": 25,
        "descriptor_coefficient": 0.006,
        "non_existent_hyperparameter": 123,
    }

    runner = RunDataset()
    config, state, result = runner.generate_params(
        dataset_name=dataset_name,
        qsar_method=qsar_method,
        write_to_db=write_to_db,
        append_to_models_folder=append_to_models_folder,
        ad_measure=ad_measure,
        hyperparameters=hyperparameters,
    )

    model_obj = QSARModel()
    runner.run(config, state, result, model_obj)
    print(json.dumps(result.to_dict(), indent=4))


def test_binary_run() -> None:
    """Run a test of RunDataset using a binary classification dataset."""
    dataset_name = "exp_prop_RBIODEG_301F v1 modeling"
    qsar_method = "gcm"
    write_to_db = False
    append_to_models_folder = "_RunDataset_test"

    ad_measure = [
        pc.Applicability_Domain_TEST_Embedding_Euclidean,
        pc.Applicability_Domain_TEST_Fragment_Counts,
    ]

    runner = RunDataset()
    config, state, result = runner.generate_params(
        dataset_name=dataset_name,
        qsar_method=qsar_method,
        write_to_db=write_to_db,
        append_to_models_folder=append_to_models_folder,
        ad_measure=ad_measure,
    )

    model_obj = QSARModel()
    runner.run(config, state, result, model_obj)
    print(json.dumps(result.to_dict(), indent=4))


def test_ternary_run() -> None:
    """Run a test of RunDataset using a ternary classification dataset."""
    dataset_name = "exp_prop_RBIODEG_multiclass_301F v3 modeling"
    qsar_method = "rf"
    feature_selection = False
    write_to_db = False
    append_to_models_folder = "_RunDataset_test"

    ad_measure = [
        pc.Applicability_Domain_TEST_Embedding_Euclidean,
        pc.Applicability_Domain_TEST_Fragment_Counts,
    ]

    runner = RunDataset()
    config, state, result = runner.generate_params(
        dataset_name=dataset_name,
        qsar_method=qsar_method,
        write_to_db=write_to_db,
        feature_selection=feature_selection,
        append_to_models_folder=append_to_models_folder,
        ad_measure=ad_measure,
    )

    model_obj = QSARModel()
    runner.run(config, state, result, model_obj)
    print(json.dumps(result.to_dict(), indent=4))


def main() -> None:
    test_run_dataset()
    # test_customized_run()
    # test_wrongly_customized_run()
    # test_binary_run()
    # test_ternary_run()


if __name__ == "__main__":
    main()
