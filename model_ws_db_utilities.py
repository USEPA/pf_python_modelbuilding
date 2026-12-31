import concurrent.futures
import functools
import json
import math
import multiprocessing as mp
import os
import threading
import time
from copy import deepcopy
from types import SimpleNamespace
from io import BytesIO
import pathlib
import traceback
from indigo import Indigo
from indigo.renderer import IndigoRenderer
import base64
from pathlib import Path


from API_Utilities import QsarSmilesAPI, DescriptorsAPI, SearchAPI
from util.preprocessing_cache import standardization_cache, descriptor_cache

from db.mongo_cache import (
    cache_predictions,
    enrich_cached_predictions,
    get_cached_predictions,
)
from db import model_cache

from util import predict_constants as pc

from model_registry import models
from models import df_utilities as dfu
from models.ModelBuilder import Model
from util.missing_dsstox_records import _load_missing_dsstox_records_from_resources

import StatsCalculator as stats
import pandas as pd
# import pytz

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import numpy as np

from util.units_converter import UnitsConverter
from util.model_result_units import get_display_units, normalize_model_details

from util.indigo_utils import IndigoUtils
from util.serialization_compat import deserialize_model, refresh_legacy_serialized_model
from util.prediction_cache_key_utils import (
    build_prediction_cache_lookup_keys,
    build_prediction_cache_key,
    ensure_chemical_inchi_key,
    inchi_keys_match_connectivity,
    normalize_inchi_key,
    prediction_chemical_conflicts_with_cache_key,
    standardized_chemical_changes_identity,
)
from util.chemical_image_utils import build_render_image_url, get_render_smiles
from util.report_cache_enrichment import (
    REPORT_ENRICHMENT_VERSION,
    enrich_model_details,
    enrich_prediction_report,
    model_details_need_enrichment,
    prediction_report_missing_fields,
    prediction_report_model_details,
)
from util.prediction_input_eligibility import prediction_input_refusal

from utils import timer, print_first_row
from applicability_domain import applicability_domain_utilities as adu
from model_service_common.config import get_env as _get_env


from model_service_common.postgres import postgres_connect_args

# debug = False
import logging
from dis import dis


STDIZER_API = _get_env('stdizer.url', 'STDIZER_API', default='http://stdizer-api:8200/api/stdizer')
DESCRIPTORS_API = _get_env('descriptors.url', 'DESCRIPTORS_API', default='http://descriptors-api:8804/api/descriptors')
RESOLVER_API = _get_env('resolver.url', 'RESOLVER_API', default='http://resolver-api:8600/api/resolver')

logging.getLogger('sqlalchemy').setLevel(logging.ERROR)

fk_dsstox_snapshot_id = 1  # DSSTOX Snapshot 04/23 (Physchem models were created 2024-02-29), if use fk = 2 or 3 will have more missing records

# Following records are cids in the physchem models that didnt make it into the dsstox_records table for fk_dsstox_snapshot_id = 1 (dsstox changed slightly) 
# Following was created by models/db_utilities/dsstox_db_utilities.findMissingDsstoxRecordsInPhyschemModelDatasets()

# dict_missing_dsstox_records=_load_missing_dsstox_records_from_resources()
dict_missing_dsstox_records = None

USE_TEMPORARY_MODEL_PLOTS = False

_MISSING_NEIGHBOR_DSS_TOX_CACHE = {}
_MISSING_NEIGHBOR_DSS_TOX_LOCK = threading.Lock()
_INDIGO_UTILS_LOCAL = threading.local()
_POSTPROCESS_PREDICTOR = None
_REPORT_ENRICHMENT_LOCK = threading.RLock()
_REPORT_ENRICHMENT_BACKOFF = {}
_REPORT_ENRICHMENT_RETRY_SECONDS = 60.0
_REPORT_ENRICHMENT_BACKOFF_LIMIT = 128

"""
Not completed:
TODO: make a batch mode
TODO: Add experimental tab with raw data
TODO: Add ability to export report as excel
"""

lock = threading.Lock()
_engine_lock = threading.Lock()
_engine = None
_session_factory = None
_sqlalchemy_text = None
SQLAlchemyError = Exception


def _get_missing_dsstox_records():
    global dict_missing_dsstox_records
    if dict_missing_dsstox_records is None:
        try:
            dict_missing_dsstox_records = _load_missing_dsstox_records_from_resources()
        except Exception:
            logging.exception("Failed to load missing DSSTOX fallback records")
            dict_missing_dsstox_records = {}
    return dict_missing_dsstox_records

def _load_sqlalchemy_error_type():
    global SQLAlchemyError
    if SQLAlchemyError is Exception:
        from sqlalchemy.exc import SQLAlchemyError as sqlalchemy_error
        SQLAlchemyError = sqlalchemy_error
    return SQLAlchemyError


def text(*args, **kwargs):
    global _sqlalchemy_text
    if _sqlalchemy_text is None:
        from sqlalchemy import text as sqlalchemy_text
        _sqlalchemy_text = sqlalchemy_text
        _load_sqlalchemy_error_type()
    return _sqlalchemy_text(*args, **kwargs)


def _reset_runtime_state_after_fork():
    global lock, _engine_lock, _engine, _session_factory
    global _MISSING_NEIGHBOR_DSS_TOX_LOCK, _INDIGO_UTILS_LOCAL, _POSTPROCESS_PREDICTOR
    global _REPORT_ENRICHMENT_LOCK, _REPORT_ENRICHMENT_BACKOFF

    inherited_engine = _engine
    lock = threading.Lock()
    _engine_lock = threading.Lock()
    _MISSING_NEIGHBOR_DSS_TOX_LOCK = threading.Lock()
    _INDIGO_UTILS_LOCAL = threading.local()
    _POSTPROCESS_PREDICTOR = None
    _REPORT_ENRICHMENT_LOCK = threading.RLock()
    _REPORT_ENRICHMENT_BACKOFF = {}
    _engine = None
    _session_factory = None

    if inherited_engine is not None:
        try:
            inherited_engine.dispose()
        except Exception:
            logging.debug("Failed to dispose inherited SQLAlchemy engine after fork", exc_info=True)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_runtime_state_after_fork)


@functools.lru_cache(maxsize=4096)
def _render_smiles_to_base64_cached(smiles_string, width=400, height=400):
    indigo = Indigo()
    renderer = IndigoRenderer(indigo)

    try:
        mol = indigo.loadMolecule(smiles_string)
        indigo.setOption("render-output-format", "png")
        indigo.setOption("render-image-width", width)
        indigo.setOption("render-image-height", height)
        img_bytes = renderer.renderToBuffer(mol)
        return base64.b64encode(img_bytes).decode("utf-8")
    except Exception:
        return None


def _get_indigo_utils():
    indigo_utils = getattr(_INDIGO_UTILS_LOCAL, "indigo_utils", None)
    if indigo_utils is None:
        indigo_utils = IndigoUtils()
        _INDIGO_UTILS_LOCAL.indigo_utils = indigo_utils
    return indigo_utils


@functools.lru_cache(maxsize=50000)
def _inchi_key_from_smiles_cached(smiles_string):
    if smiles_string is None:
        return None

    smiles_text = str(smiles_string).strip()
    if not smiles_text:
        return None

    try:
        return normalize_inchi_key(_get_indigo_utils().inchi_key_from_smiles(smiles_text))
    except Exception:
        logging.exception("Failed to generate InChIKey for SMILES=%s", smiles_text)
        return None


def getEngine(backend=None):
    selected = (backend or os.getenv("PREDICTOR_DATA_BACKEND", "mongo")).lower()
    if selected == "mongo":
        return None
    if selected not in {"postgres", "postgresql", "sql"}:
        raise ValueError("PREDICTOR_DATA_BACKEND must be mongo or postgres")
    global _engine, _session_factory, SQLAlchemyError

    if _engine is None:
        with _engine_lock:
            if _engine is None:
                from sqlalchemy import create_engine
                from sqlalchemy.engine import URL
                from sqlalchemy.exc import SQLAlchemyError as sqlalchemy_error
                from sqlalchemy.orm import sessionmaker

                SQLAlchemyError = sqlalchemy_error
                connect_url = URL.create(
                    drivername='postgresql+psycopg2',
                    username=os.getenv('POSTGRES_USER'),
                    password=os.getenv('POSTGRES_PASSWORD'),
                    database=os.getenv('POSTGRES_DB')
                )

                _engine = create_engine(
                    connect_url,
                    connect_args=postgres_connect_args(),
                    echo=False,
                    pool_pre_ping=True,
                )
                _session_factory = sessionmaker(bind=_engine)

    return _engine


def getSession(backend=None, repository=None, version=None, split_revision="active"):
    from db.project_data_store import get_project_repository, is_mongo_repository
    selected = (backend or os.getenv("PREDICTOR_DATA_BACKEND", "mongo")).lower()
    if selected == "mongo":
        if repository is not None:
            if not is_mongo_repository(repository):
                raise TypeError("Expected a Mongo project repository")
            return repository
        options = {"backend": "mongo", "version": version}
        if split_revision != "active":
            options["split_revision"] = split_revision
        return get_project_repository(**options)
    if repository is not None:
        raise ValueError("A Mongo repository cannot use the postgres backend")
    global _session_factory
    getEngine(backend=selected)
    return _session_factory()


def _get_env_positive_int(name: str, default: int) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        return max(1, int(raw_value))
    except (TypeError, ValueError):
        logging.warning("Invalid integer value for %s=%r; using default=%s", name, raw_value, default)
        return default


def _chunk_sequence(items, chunk_size):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    for start in range(0, len(items), chunk_size):
        yield start, items[start:start + chunk_size]


def init_postprocess_predictor():
    global _POSTPROCESS_PREDICTOR
    _POSTPROCESS_PREDICTOR = ModelPredictor()


def _get_postprocess_predictor():
    global _POSTPROCESS_PREDICTOR
    if _POSTPROCESS_PREDICTOR is None:
        init_postprocess_predictor()
    return _POSTPROCESS_PREDICTOR



def _mongo_initializer_reader(function):
    """Route the public legacy readers using their supplied repository."""
    from inspect import signature
    parameters = signature(function)
    @functools.wraps(function)
    def reader(*args, **kwargs):
        from db.project_data_store import is_mongo_repository
        bound = parameters.bind(*args, **kwargs)
        bound.apply_defaults()
        session = bound.arguments.get("session")
        owned = session is None and os.getenv("PREDICTOR_DATA_BACKEND", "mongo").lower() == "mongo"
        if owned:
            model = bound.arguments.get("model", bound.arguments.get("m"))
            session = getSession(version=getattr(model, "_project_data_version", None),
                                 split_revision=getattr(model, "_project_split_revision", None) if model is not None else "active")
            bound.arguments["session"] = session
        if not is_mongo_repository(session):
            return function(*args, **kwargs)
        try:
            from db.mongo_initializer_data import read
            return read(function.__name__, bound.arguments)
        finally:
            if owned:
                session.close()
    return reader


class ModelInitializer:
    
    def init_model(self, model_id, repository=None):

        if repository is not None or (
            os.getenv("PREDICTOR_DATA_BACKEND", "mongo").lower() == "mongo"
            and os.getenv("PREDICTOR_DATA_VERSION")
        ):
            return self.initModel(model_id, repository=repository)

        with lock:
            if model_id in models:
                logging.debug('have model already initialized')
                model = models[model_id]
                if model is not None:
                    return model

                # Previous initialization failed and stored None; allow fresh retry.
                logging.warning(f"Cached model for {model_id} is None, reloading")
                models.pop(model_id, None)
            else:
                model = None

            model = self.initModel(model_id)
            if model is not None:
                models[model_id] = model
            else:
                logging.error(f"Model initialization failed for model_id={model_id}; not caching")

        return model

    @_mongo_initializer_reader
    def get_model_bytes(self, model_id, session):
        """
        This method allows for the fact that model bytes might be stored as separate rows for very large models
        :rtype: bytearray
        """
        # Database connection parameters
        try:
            # Get a connection from the session
            connection = session.connection()

            # SQL query to retrieve bytes
            sql = text("SELECT bytes FROM qsar_models.model_bytes WHERE fk_model_id = :model_id ORDER BY id")

            # Execute the query with the parameter
            result = connection.execute(sql, {"model_id": model_id})

            # Use BytesIO to collect the byte data
            output_stream = BytesIO()
            chunk_count = 0

            # Fetch and write byte data to the output stream
            for record in result:
                if record.bytes is None:
                    logging.error(f"Found NULL model bytes chunk for model_id={model_id}")
                    return None
                output_stream.write(record.bytes)  # Assuming the column name is 'bytes'
                chunk_count += 1

            if chunk_count == 0:
                logging.error(f"No model bytes found in DB for model_id={model_id}")
                return None

            # Return the combined byte array
            model_bytes = output_stream.getvalue()
            logging.debug(f"Loaded model bytes for model_id={model_id}: chunks={chunk_count}, total_bytes={len(model_bytes)}")
            return model_bytes

        except Exception:
            logging.exception(f"Failed to read model bytes for model_id={model_id}")
            return None

    @_mongo_initializer_reader
    def get_model_statistics(self, model: Model, session):

        sql = text("""
            select s.name, ms.statistic_value from qsar_models.models m
            join qsar_models.model_statistics ms on m.id = ms.fk_model_id
            join qsar_models.statistics s on ms.fk_statistic_id = s.id
            where m.id=:modelId
            """)

        try:
            results = session.execute(sql, {'modelId': model.modelId})

            stats = {}
            for row in results:
                stat_name, stat_value = row

                if stat_name != "Coverage_Training":  # dont have right value in database (have dummy value)
                    stats[stat_name] = stat_value

            model.modelStatistics = stats
            
            # print(stats)

        except SQLAlchemyError as ex:
            print("error getting stats for modelId=" + str(model.modelId))
    
    @_mongo_initializer_reader
    def get_predictions(self, session, model: Model, split_num, fk_splitting_id):
        
        logging.debug("Getting model training/prediction set TSVs")

        sql = text("""
            select dp.canon_qsar_smiles, dp.qsar_property_value,p.qsar_predicted_value
            from qsar_datasets.datasets d
            join qsar_datasets.data_points dp on d.id = dp.fk_dataset_id
            join qsar_datasets.data_points_in_splittings dpis on dp.id = dpis.fk_data_point_id
            join qsar_models.models m on m.dataset_name = d.name
            join qsar_models.predictions p on p.canon_qsar_smiles=dp.canon_qsar_smiles and p.fk_model_id=m.id
            where m.id = :model_id and split_num = :split_num  and dpis.fk_splitting_id=:fk_splitting_id and p.fk_splitting_id=:fk_splitting_id;
            """)
        # print(sql)
        try:
            results = session.execute(sql, {'model_id': model.modelId,
                                            'fk_splitting_id': fk_splitting_id,
                                            'split_num': split_num})
            df = pd.DataFrame(results, columns=["id", "exp", "pred"])
            return df

        except SQLAlchemyError as ex:
            print(f"An error occurred: {ex}")
        finally:
            session.close()

    @_mongo_initializer_reader
    def get_cv_predictions(self, session, model: Model):
        sql = text("""
            SELECT dp.canon_qsar_smiles, dp.qsar_property_value, p.qsar_predicted_value, s.id
            FROM qsar_datasets.datasets d
            JOIN qsar_datasets.data_points dp ON d.id = dp.fk_dataset_id
            JOIN qsar_datasets.data_points_in_splittings dpis ON dp.id = dpis.fk_data_point_id
            join qsar_datasets.splittings s on dpis.fk_splitting_id = s.id
            JOIN qsar_models.models m ON m.dataset_name = d.name
            JOIN qsar_models.predictions p ON p.canon_qsar_smiles = dp.canon_qsar_smiles AND p.fk_model_id = m.id
            WHERE m.id = :model_id  AND dpis.fk_splitting_id = p.fk_splitting_id  AND s.name like 'RND_REPRESENTATIVE_CV%'
        """)

        try:
            results = session.execute(sql, {'model_id': model.modelId})
            df = pd.DataFrame(results, columns=["id", "exp", "pred", "cv_fold"])
            df.cv_fold = df.cv_fold.apply(lambda x: x - 1)
            return df

        except SQLAlchemyError as ex:
            print(f"An error occurred: {ex}")
        finally:
            session.close()

    @_mongo_initializer_reader
    def get_external_dataset_name(self, session, model: Model):
        if hasattr(model, "external_dataset_name") and model.external_dataset_name:
            return model.external_dataset_name

        logging.debug("Getting external dataset name")

        sql = text("""
            select external_dataset_name
            from qsar_models.models
            where id = :model_id
            """)
        
        try:
            results = session.execute(sql, {"model_id": model.modelId})
            row = results.fetchone()
            if row:
                return row[0]
            else:
                return None
        except SQLAlchemyError as ex:
            print(f"An error occurred: {ex}")
            return None
        finally:
            session.close()

    @_mongo_initializer_reader
    def get_external_dataset_description(self, session, model: Model):
        if hasattr(model, "external_dataset_description") and model.external_dataset_description:
            return model.external_dataset_description

        logging.debug("Getting external dataset description")

        sql = text("""
            select d.description
            from qsar_models.models m
            join qsar_datasets.datasets d
                on m.external_dataset_name = d.name
            where m.id = :model_id
            """)
        
        try:
            results = session.execute(sql, {"model_id": model.modelId})
            row = results.fetchone()
            if row:
                return row[0]
            else:
                return None
        except SQLAlchemyError as ex:
            print(f"An error occurred: {ex}")
            return None
        finally:
            session.close()

    @_mongo_initializer_reader
    def get_external_predictions(self, session, model: Model, external_dataset_name: str=None):

        logging.debug("Getting model external set TSVs")

        sql = text("""
            select dp.canon_qsar_smiles, dp.qsar_property_value, p.qsar_predicted_value
            from qsar_models.predictions p
            join qsar_datasets.data_points dp
                on dp.canon_qsar_smiles = p.canon_qsar_smiles
            join qsar_datasets.datasets d
                on d.id = dp.fk_dataset_id
            where
                p.fk_model_id = :model_id and
                p.fk_splitting_id = :fk_splitting_id and
                d.name = :dataset_name;
            """)
        # print(sql)
        try:
            results = session.execute(sql, {'model_id': model.modelId,
                                            'fk_splitting_id': 43,
                                            'dataset_name': external_dataset_name})
            df = pd.DataFrame(results, columns=["id", "exp", "pred"])
            return df

        except SQLAlchemyError as ex:
            print(f"An error occurred: {ex}")
        finally:
            session.close()
        
    @_mongo_initializer_reader
    def get_dsstox_records_for_dataset_external(self, session, model: Model, external_dataset_name: str=None):
        try:
            # Get a connection from the session
            connection = session.connection()

            # SQL query to retrieve bytes
            
            # TODO: need to fix because the dtxcid may have changed so that the dsstox record will be retrieved

            # Note: in the data_points table, sometimes the qsar_dtxcid is pipe delimited pair of cids
            sql = """
                SELECT dp.canon_qsar_smiles as "canonicalSmiles", dr.dtxsid as sid, dr.dtxcid as cid, dr.casrn, dr.preferred_name as "name" , dr.smiles, dr.indigo_inchi_key as "inchiKey"
                    FROM qsar_datasets.datasets d
                    JOIN qsar_datasets.data_points dp ON dp.fk_dataset_id = d.id
                    LEFT JOIN qsar_models.dsstox_records dr ON dr.dtxcid = split_part(dp.qsar_dtxcid, '|', 1)
                """                

            sql = text(sql + "\nWHERE d.name = :datasetName and dr.fk_dsstox_snapshot_id = :fk_dsstox_snapshot_id;")

            # print(sql)

            # Execute the query with the parameter
            result = connection.execute(sql, {"datasetName": external_dataset_name, "fk_dsstox_snapshot_id": fk_dsstox_snapshot_id})

            # Convert result to DataFrame
            df = pd.DataFrame(result.fetchall(), columns=result.keys())

            model.df_dsstoxRecords_external = df;
            
            none_sid_smiles = df[df['sid'].isnull()]['canonicalSmiles']

            if len(none_sid_smiles) > 0:
                print(model.modelId, "Have canonicalSmiles in dataset that isn't in dsstox records:", none_sid_smiles)

            return df

        except Exception as e:
            print(f"Exception occurred: {e}")
            return None

    @_mongo_initializer_reader
    def get_model_details(self, m: Model, session):
        """
        Gets m meta data (except training and test set tsvs).
        TODO Should this info be stored directly in m object and then for new models we won't need to query the db since will be already in the pickled object?
        """
        try:
            # SQL query to retrieve m details
            sql = text(self.getModelMetaDataQuery() + "\nWHERE m.id = :model_id")

            # Use left joins so can still get a result if something is missing (like fk_ad_method was not set for m)

            # Execute the query
            row = session.execute(sql, {'model_id': m.modelId}).fetchone()

            # Process the result
            if row:
                self.row_to_model_details(m, row)

        except Exception as ex:
            print(f"Exception occurred: {ex}")
            raise

    def replace_id_with_dsstox_record(self, df_set, df_dsstoxRecords):

        # Create a dictionary for fast lookup by canonicalSmiles
        dsstox_dict = df_dsstoxRecords.set_index('canonicalSmiles').to_dict(orient='index')

        # Iterate over each row in df_set

        for index, row in df_set.iterrows():

            qsar_smiles = row['ID']
            # Find the matching row in df_dsstoxRecords

            if qsar_smiles in dsstox_dict:
                # Replace the ID with the matching row as a dictionary

                dictionary = dsstox_dict[qsar_smiles]
                dictionary["qsarSmiles"] = qsar_smiles  # also store qsar_smiles
                df_set.at[index, 'ID'] = dictionary

        return df_set

    def updateUnits(self, model):
        
        if model.propertyName in [
            pc.WATER_SOLUBILITY,
            pc.ACUTE_AQUATIC_TOXICITY,
            pc.NINETY_SIX_HOUR_FATHEAD_MINNOW_LC50,
            pc.NINETY_SIX_HOUR_SCUD_LC50,
            pc.NINETY_SIX_HOUR_RAINBOW_TROUT_LC50,
            pc.NINETY_SIX_HOUR_BLUEGILL_LC50,
            pc.FORTY_EIGHT_HR_TETRAHYMENA_PYRIFORMIS_IGC50,
            pc.FORTY_EIGHT_HR_DAPHNIA_MAGNA_LC50
        ]: 
            model.unitsDisplay = pc.MG_L  # units that program office wants (Dashboard uses mol/L)

    # @timer
    def initModel(self, model_id, repository=None):
        if repository is not None:
            from db.mongo_model_data import load_model
            return load_model(repository, model_id)

        mongo_source = os.getenv("PREDICTOR_DATA_BACKEND", "mongo").lower() == "mongo"
        pinned_version = os.getenv("PREDICTOR_DATA_VERSION")
        if mongo_source and pinned_version:
            from db.project_data_store import get_project_repository, ProjectDataUnavailableError
            from db.mongo_model_data import load_model
            pinned = None
            try:
                pinned = get_project_repository(version=pinned_version)
                return load_model(pinned, model_id)
            except ProjectDataUnavailableError as exc:
                raise model_cache.ModelArtifactCacheUnavailableError("Permanent Mongo model data is unavailable") from exc
            finally:
                if pinned is not None:
                    pinned.close()

        if model_cache.model_artifact_cache_enabled():
            try:
                cached_model = model_cache.read_model_snapshot(model_id)
            except model_cache.ModelArtifactCacheUnavailableError as exc:
                logging.warning("Predictor model artifact cache unavailable for model_id=%s: %s", model_id, exc)
                if not mongo_source and not model_cache.postgres_fallback_enabled():
                    raise
            else:
                if cached_model is not None:
                    cached_model.modelId = str(model_id)
                    try:
                        cached_model, compat_stats = refresh_legacy_serialized_model(
                            cached_model,
                            logger=logging.getLogger(__name__),
                        )
                        if compat_stats["xgboost_objects"]:
                            logging.info(
                                "Refreshed %s legacy XGBoost object(s) after loading model_id=%s from Mongo",
                                compat_stats["xgboost_objects"],
                                model_id,
                            )
                    except Exception:
                        logging.exception(
                            "Failed to refresh legacy serialized components for cached model_id=%s",
                            model_id,
                        )
                    logging.info("Loaded model_id=%s from Mongo model artifact cache", model_id)
                    return cached_model

        if mongo_source:
            from db.project_data_store import get_project_repository, ProjectDataUnavailableError
            from db.mongo_model_data import load_model
            repository = None
            try:
                repository = get_project_repository()
                model = load_model(repository, model_id)
                if model is not None and model_cache.model_artifact_cache_enabled():
                    try:
                        model_cache.write_model_snapshot(model_id, model)
                    except Exception:
                        logging.warning("Permanent Mongo model loaded; artifact cache warming deferred")
                return model
            except ProjectDataUnavailableError as exc:
                raise model_cache.ModelArtifactCacheUnavailableError("Permanent Mongo model data is unavailable") from exc
            finally:
                if repository is not None:
                    repository.close()

        if not model_cache.postgres_fallback_enabled():
            logging.error("Model_id=%s not found in Mongo artifact cache and Postgres fallback is disabled", model_id)
            return None

        model = self._init_model_from_postgres(model_id)
        if model is not None and model_cache.model_artifact_cache_enabled():
            try:
                model_cache.write_model_snapshot(model_id, model)
                logging.info("Stored model_id=%s in Mongo model artifact cache", model_id)
            except model_cache.ModelArtifactCacheUnavailableError as exc:
                logging.warning("Could not store model_id=%s in Mongo model artifact cache: %s", model_id, exc)
            except Exception:
                logging.exception("Could not store model_id=%s in Mongo model artifact cache", model_id)
        return model

    @timer
    def _init_model_from_postgres(self, model_id):

        session = getSession(backend="postgres")
        try:
            model_bytes = self.get_model_bytes(model_id, session)

            if not model_bytes:
                logging.error(f"Couldnt load model_id={model_id} from model bytes")
                return None

            try:
                model = deserialize_model(model_bytes)
            except Exception:
                logging.exception(f"Failed to deserialize model bytes for model_id={model_id}")
                return None

            try:
                model, compat_stats = refresh_legacy_serialized_model(model, logger=logging.getLogger(__name__))
                if compat_stats["xgboost_objects"]:
                    logging.info(
                        "Refreshed %s legacy XGBoost object(s) after loading model_id=%s",
                        compat_stats["xgboost_objects"],
                        model_id,
                    )
            except Exception:
                logging.exception(
                    f"Failed to refresh legacy serialized components for model_id={model_id}"
                )

            if not model:
                logging.error(f"Deserialized model is empty for model_id={model_id}")
                return None

            model.modelId = model_id

            if not hasattr(model, "is_binary"):
                logging.info('model.is_binary is none, setting to false')
                model.is_binary = False

            # Stores model under provided number
            self.get_model_details(model, session)
            self.updateUnits(model)
            self.get_model_statistics(model, session)
            self.get_training_prediction_instances(session, model)
            self.get_dsstox_records_for_dataset(model, session)

            # get following for pred values for neighbors:
            model.df_preds_test = self.get_predictions(session, model=model, split_num=1, fk_splitting_id=1)
            model.df_preds_training_cv = self.get_cv_predictions(session, model)

            logging.debug(f"model_description with added metadata:{model.get_model_description_pretty()}")
            logging.info(f"Successfully initialized model_id={model_id}")

            model.external_dataset_name = self.get_external_dataset_name(session, model)
            if model.external_dataset_name:
                self.get_dsstox_records_for_dataset_external(session, model=model, external_dataset_name=model.external_dataset_name)
                self.get_external_instances(session, model)
                model.external_dataset_description = self.get_external_dataset_description(session, model)
                model.df_preds_external = self.get_external_predictions(session, model=model, external_dataset_name=model.external_dataset_name)  # Get external set predictions
                # model.num_external = model.df_preds_external.shape[0]
    
            logging.debug(f"model_description with added metadata:{model.get_model_description_pretty()}")
            return model

        except Exception:
            logging.exception(f"Unexpected failure while initializing model_id={model_id}")
            return None
        finally:
            try:
                session.close()
            except Exception:
                logging.exception(f"Failed to close DB session after initModel(model_id={model_id})")
    
    @_mongo_initializer_reader
    def getQsarDtxcid(self, qsarSmiles, datasetName, session):
        
        sql = text("""
            select dp.qsar_dtxcid  from qsar_datasets.datasets d
            join qsar_datasets.data_points dp on dp.fk_dataset_id = d.id
            where d.name = :datasetName and dp.canon_qsar_smiles = :qsarSmiles;
            """)
        
        # print(sql)
        
        try:
            connection = session.connection()
            row = connection.execute(sql, {"datasetName": datasetName, "qsarSmiles": qsarSmiles}).fetchone()
            if row is not None:
                # Row supports positional access; use row[0] for the first column
                val = row[0]
                return str(val).split("|", 1)[0]            

        except Exception as e:
            print(e)
            return None
    
    @_mongo_initializer_reader
    def getDtxsid(self, dtxcid, session):
        """
        Some of the dsstox records are missing because in dsstox there is no longer a matching dtxsid for given dtxcid
        """
        
        if session is None:
            session = getSession(backend="postgres")
        
        sql = text("""
            select dr.dtxsid, dr.preferred_name from qsar_models.dsstox_records dr
            where dr.dtxcid = :dtxcid and dr.fk_dsstox_snapshot_id=:fk_dsstox_snapshot_id;
            """)
        
        try:
            connection = session.connection()
            row = connection.execute(sql, {"dtxcid": dtxcid, "fk_dsstox_snapshot_id": fk_dsstox_snapshot_id }).fetchone()
        
            if row is None:
                # no hit — handle appropriately
                # e.g., return None, or raise, or use defaults
                return None, None
            else:
                a, b = row  # or row[0], row[1]
                return a, b
            
        except Exception as e:
            traceback.print_exc()
            return None

    @_mongo_initializer_reader
    def get_dsstox_records_for_dataset(self, model: Model, session):
        """
        Gets the dsstox records for the dataset from res_qsar postgreSQL db (could also get from dsstox or a snapshot of dsstox)
        Some of the dp.qsar_dtxcid values may not have matching value in dsstox_records because dsstox has changed and the cid no longer has matching sid
        """
        try:
            # Get a connection from the session
            connection = session.connection()

            # SQL query to retrieve bytes
            
            # TODO: need to fix because the dtxcid may have changed so that the dsstox record will be retrieved

            # Note: in the data_points table, sometimes the qsar_dtxcid is pipe delimited pair of cids
            sql = """
                SELECT
                    dp.canon_qsar_smiles as "canonicalSmiles",
                    dr.dtxsid as sid,
                    coalesce(dr.dtxcid, split_part(dp.qsar_dtxcid, '|', 1)) as cid,
                    dr.casrn,
                    dr.preferred_name as "name",
                    dr.smiles,
                    dr.indigo_inchi_key as "inchiKey"
                FROM qsar_datasets.datasets d
                JOIN qsar_datasets.data_points dp
                  ON dp.fk_dataset_id = d.id
                LEFT JOIN qsar_models.dsstox_records dr
                  ON dr.dtxcid = split_part(dp.qsar_dtxcid, '|', 1)
                 AND dr.fk_dsstox_snapshot_id = :fk_dsstox_snapshot_id
                WHERE d.name = :datasetName;
                """

            sql = text(sql)

            # print("in get_dsstox_records_for_dataset(), sql=", sql)


            # Execute the query with the parameter
            result = connection.execute(sql, {"datasetName": model.datasetName, "fk_dsstox_snapshot_id": fk_dsstox_snapshot_id})

            # Convert result to DataFrame
            df = pd.DataFrame(result.fetchall(), columns=result.keys())
                        
            dict_missing_dsstox_records = _get_missing_dsstox_records()
            # print("dict_missing_dsstox_records\n",json.dumps(dict_missing_dsstox_records, indent=4))

            for row_index, row in df[df["sid"].isnull()].iterrows():
                identifier = row.get("cid")
                
                if identifier in dict_missing_dsstox_records:                
                    fallback_record = dict_missing_dsstox_records.get(identifier)
                    df.at[row_index, "sid"] = fallback_record.get("sid")
                    df.at[row_index, "casrn"] = fallback_record.get("casrn")
                    df.at[row_index, "name"] = fallback_record.get("name")
                    df.at[row_index, "smiles"] = fallback_record.get("smiles")
                    # logging.info(f"from dict_missing_dsstox_records, for cid={identifier}, sid={fallback_record.get('sid')}")
                
                else:
                    try:
                        # print(row.get("canonicalSmiles"), identifier)
                        chemicals, code = SearchAPI.call_resolver_get(RESOLVER_API, identifier)
                        
                        if code == 200 and len(chemicals)>0:
                            fallback_record = chemicals[0]["chemical"]
                            # logging.info(f"from resolver, for cid={identifier}, sid={fallback_record.get('sid')}")
                            df.at[row_index, "sid"] = fallback_record.get("sid")
                            df.at[row_index, "casrn"] = fallback_record.get("casrn")
                            df.at[row_index, "name"] = fallback_record.get("name")
                            df.at[row_index, "smiles"] = fallback_record.get("smiles")
                            
                            #TODO store in _MISSING_NEIGHBOR_DSS_TOX_CACHE so can look up without requerying
                            
                        else:
                            logging.warn("Couldnt find " + identifier + " using resolver")
                            df.at[row_index, "name"] = identifier
                            
                    except Exception as exc:
                        # traceback.print_exc()   
                        logging.exception("Resolver lookup failed for identifier=%s", identifier)
                

            model.df_dsstoxRecords = df
            # print("in get_dsstox_records_for_dataset(), model.df_dsstoxRecords", model.df_dsstoxRecords)
            
            none_sid_smiles = df[df['sid'].isnull()]['canonicalSmiles']

            if len(none_sid_smiles) > 0:
                print(model.modelId, "Have canonicalSmiles in dataset that isn't in dsstox records:\n", none_sid_smiles)
            
            # df.to_csv(Path(os.getenv("PROJECT_ROOT")) / "df_dsstoxRecords.csv")
            
            return df

        except Exception as e:
            # traceback.print_exc()   
            # print(f"Exception occurred: {e}")
            logging.exception("Failed to get dsstox record")
            return None

    @staticmethod
    @_mongo_initializer_reader
    def get_training_prediction_instances(session, model:Model):
        logging.debug("Getting model training/prediction set TSVs")

        instance_header = f"ID\tProperty\t{model.headersTsv}\r\n"
        sql = text("""
            SELECT dp.canon_qsar_smiles, dp.qsar_property_value, dv.values_tsv, dpis.split_num, s.id as fold_id
            FROM qsar_datasets.data_points dp
            JOIN qsar_descriptors.descriptor_values dv ON dp.canon_qsar_smiles = dv.canon_qsar_smiles
            JOIN qsar_datasets.data_points_in_splittings dpis ON dpis.fk_data_point_id = dp.id
            JOIN qsar_datasets.splittings s ON dpis.fk_splitting_id = s.id
            WHERE dp.fk_dataset_id = :datasetId
            AND dv.fk_descriptor_set_id = :descriptorSetId
            AND dpis.fk_splitting_id = :splittingId
            AND dv.values_tsv IS NOT NULL
            ORDER BY dp.canon_qsar_smiles;
            """)

        sb_training = [instance_header]
        sb_prediction = [instance_header]
        
        training_fold_data = []
        # prediction_fold_data = []

        counter_train = 0
        counter_prediction = 0

        try:
            results = session.execute(sql, {'datasetId': model.datasetId, 'descriptorSetId': model.descriptorSetId,
                                            'splittingId': model.splittingId})

            for row in results:
                chemical_id, qsar_property_value, descriptors, split_num, fold_id = row
                instance = ModelInitializer.generate_instance(chemical_id, qsar_property_value, descriptors)

                if instance is None:
                    logging.debug(f"{id}\tnull instance\tdatasetName={model.datasetName}\tdescriptorSetName={model.descriptorSetName}")
                    continue

                if split_num == 0:
                    sb_training.append(instance)
                    training_fold_data.append((chemical_id, fold_id - 1))
                    counter_train += 1

                elif split_num == 1:
                    sb_prediction.append(instance)
                    # prediction_fold_data.append((chemical_id, fold_id))
                    counter_prediction += 1

            model.df_training = dfu.load_df(''.join(sb_training))
            model.df_prediction = dfu.load_df(''.join(sb_prediction))
            
            # Add fold information as separate columns (won't break TSV format since it's added post-load)
            if training_fold_data:
                df_training_folds = pd.DataFrame(training_fold_data, columns=['ID', 'cv_fold'])
                model.df_training = model.df_training.merge(df_training_folds, on='ID', how='left')
            
            # if prediction_fold_data:
            #     df_prediction_folds = pd.DataFrame(prediction_fold_data, columns=['ID', 'cv_fold_id'])
            #     model.df_prediction = model.df_prediction.merge(df_prediction_folds, on='ID', how='left')

            model.num_training = model.df_training.shape[0]
            model.num_prediction = model.df_prediction.shape[0]

                    # Replace IDs in df_set
            
            logging.debug(f"trainingSet shape:{model.df_training.shape}")
            logging.debug(f"predictionSet shape:{model.df_prediction.shape}")

        except SQLAlchemyError as ex:
            print(f"An error occurred: {ex}")
        finally:
            pass
    
    @staticmethod
    @_mongo_initializer_reader
    def get_external_instances(session, model:Model):
        # TODO: Finish implementation
        logging.debug("Getting model external set TSVs")

        if model.headersTsv is None:
            sql = text("""
            select headers_tsv from qsar_descriptors.descriptor_sets ds
            where ds.name=:descriptorSetName
            """)
            try:
                results = session.execute(sql, {'descriptorSetName': model.descriptorSetName}).fetchone()
                instance_header = "ID\tProperty\t" + results[0] + "\r\n"
            except Exception as e:
                logging.error(f"Error occurred while fetching external instance header: {e}")
                pass
        else:
            instance_header = f"ID\tProperty\t{model.headersTsv}\r\n"
        
        sql = text("""
            select dp.canon_qsar_smiles, dp.qsar_property_value, dv.values_tsv
            from qsar_datasets.data_points dp
            join qsar_datasets.datasets d
                on dp.fk_dataset_id = d.id
            join qsar_descriptors.descriptor_values dv
                on dp.canon_qsar_smiles = dv.canon_qsar_smiles
            join qsar_descriptors.descriptor_sets ds
                on dv.fk_descriptor_set_id = ds.id
            where d.name = :datasetName
            and ds.name = :descriptorSetName
            AND dv.values_tsv IS NOT NULL
            order by dp.canon_qsar_smiles;
            """)

        sb_external = [instance_header]

        counter_external = 0

        try:
            results = session.execute(sql, {'datasetName': model.external_dataset_name, 'descriptorSetName': model.descriptorSetName})

            for row in results:
                chemical_id, qsar_property_value, descriptors = row
                instance = ModelInitializer.generate_instance(chemical_id, qsar_property_value, descriptors)

                if instance is None:
                    logging.debug(f"{id}\tnull instance\tdatasetName={model.external_dataset_name}\tdescriptorSetName={model.descriptorSetName}")
                    continue

                sb_external.append(instance)
                counter_external += 1

            model.df_external = dfu.load_df("".join(sb_external))

            model.num_external = model.df_external.shape[0]
            
            logging.debug(f"external_set shape:{model.df_external.shape}")

        except SQLAlchemyError as ex:
            print(f"An error occurred: {ex}")
        finally:
            pass
    
    @staticmethod
    def generate_instance(chemical_id, qsar_property_value, descriptors):
        return f"{chemical_id}\t{qsar_property_value}\t{descriptors}\n"
    
    def getModelMetaDataQuery(self):
        """
        returns the query to get the model metadata
         left joins so can still get a result if something is missing (like fk_ad_method was not set for model)
        """
        return """
        SELECT 
                m.id,
                m.name_ccd,
                m.details,
                d.id,
                d.name,
                d.description, 
                u.abbreviation_ccd,
                u2.abbreviation_ccd,
                d.dsstox_mapping_strategy,
                p.name_ccd,
                p.description,
                ds.id,
                ds.name,
                ds.descriptor_service,
                ds.headers_tsv,
                s.id,
                s.name,
                adm.name,
                adm.description,
                s2.name,
                m2.name,
                m2.description,
                m2.description_url
            FROM qsar_models.models m
            LEFT JOIN qsar_datasets.datasets d ON d.name = m.dataset_name
            LEFT JOIN qsar_datasets.units u ON d.fk_unit_id = u.id
            LEFT JOIN qsar_datasets.units u2 ON d.fk_unit_id_contributor = u2.id
            LEFT JOIN qsar_datasets.properties p ON d.fk_property_id = p.id
            LEFT JOIN qsar_descriptors.descriptor_sets ds ON m.descriptor_set_name = ds.name
            LEFT JOIN qsar_datasets.splittings s ON m.splitting_name = s.name
            LEFT JOIN qsar_models.ad_methods adm ON m.fk_ad_method = adm.id
            LEFT JOIN qsar_models.sources s2 ON m.fk_source_id = s2.id
            LEFT JOIN qsar_models.methods m2 ON m.fk_method_id = m2.id
        """

    def get_available_models(self):
        """
        Gets  list of available models with meta data
        """
        if os.getenv("PREDICTOR_DATA_BACKEND", "mongo").lower() == "mongo":
            from db.project_data_store import get_project_repository
            from db.mongo_model_data import available_models
            repository = get_project_repository()
            try:
                return available_models(repository)
            finally:
                repository.close()
        try:
            session = getSession()

            # SQL query to retrieve model details
            sql = text(self.getModelMetaDataQuery() + "\nWHERE m.fk_source_id = 3 and m.is_public=true;")

            # print(sql)

            # Execute the query
            results = session.execute(sql).fetchall()

            models = []
            # Process the result
            for row in results:
                model = Model()
                self.row_to_model_details(model, row)
                models.append(model.get_model_description_dict())

            return models

        except Exception as ex:
            print(f"Exception occurred: {ex}")
        finally:
            # Close the session - close it later after get training/test sets
            session.close()

        return None

    def row_to_model_details(self, m: Model, row):
    
        (m.modelId,
         m.modelName,
        m.detailsFile,
        m.datasetId,
        m.datasetName,
        m.datasetDescription,
        m.unitsModel,
        m.unitsDisplay,
        m.dsstox_mapping_strategy,
        m.propertyName,
        m.propertyDescription,
        m.descriptorSetId,
        m.descriptorSetName,
        m.descriptorService,
        m.headersTsv,
        m.splittingId,
        m.splittingName,
        m.applicabilityDomainName,
        m.applicabilityDomainDescription,
        m.modelSource,
        m.modelMethod,
        m.modelMethodDescription,
        m.modelMethodDescriptionURL
        ) = row

        m.modelId = str(m.modelId)
        details = json.loads(m.detailsFile.tobytes().decode('utf-8'))  # it's stored as a file object in database for now
        m.is_binary = details['is_binary']
        
        if 'num_categories' in details and details['num_categories'] is not None:
            m.num_categories = int(details['num_categories'])
            
        m.remove_log_p_descriptors = details['remove_log_p_descriptors']
        m.embedding = details['embedding']
        m.description = details['description']
        m.description_url = details['description_url']

        m.qsar_method = details['qsar_method']

        m.hyperparameters = details['hyperparameters']
        m.hyperparameter_grid = details['hyperparameter_grid']
        m.qsar_method = details['qsar_method']
        m.use_pmml = details['use_pmml']        
        
        m.detailsFile = None

        if "version" in details:  # misnomer it's the method version not the m version
            m.qsar_method_version = details['version']

        if "qsar_method_version" in details:
            m.qsar_method_version = details['qsar_method_version']

        m.scale_features = details.get("include_standardization_in_pmml", False) or details.get("scale_features", False)

        # Parse JSON for dsstox_mapping_strategy
        dsstox_mapping = json.loads(m.dsstox_mapping_strategy)
        if 'omitSalts' in dsstox_mapping:
            m.omitSalts = dsstox_mapping.get('omitSalts', False)
        if 'qsarReadyRuleSet' in dsstox_mapping:
            m.qsarReadyRuleSet = dsstox_mapping.get('qsarReadyRuleSet', "qsar-ready")
        else:
            m.qsarReadyRuleSet = "qsar-ready"


class ModelDetails:

    def __init__(self, model: Model):
        self.modelId = model.modelId
        self.modelName = model.modelName
        self.modelSourceName = model.modelSource
        self.modelStatistics = model.modelStatistics
        
        self.modelMethod = model.modelMethod
        self.modelMethodDescription = model.modelMethodDescription
        self.modelMethodDescriptionURL = model.modelMethodDescriptionURL
        
        if hasattr(model, 'modelSource'):  # TODO: add to model object
            self.modelSource = model.modelSource
        else:
            self.modelSource = None

        self.propertyName = model.propertyName
        self.propertyDescription = model.propertyDescription

        if hasattr(model, 'propertyDescription'):  # TODO add to model object
            self.propertyDescription = model.propertyDescription
        else:
            self.propertyDescription = None
            
        self.propertyIsBinary = model.is_binary                
        
        if hasattr(model, 'num_categories'):
            self.numCategories = model.num_categories

        self.datasetName = model.datasetName
        
        self.unitsModel = model.unitsModel
        self.unitsDisplay = get_display_units(model.propertyName, model.unitsModel, model.unitsDisplay)

        self.urlQMRF = None
        self.urlExcelSummary = None
        self.imgSrcPlotScatter = None
        self.imgSrcPlotHistogram = None

        self.descriptorService = model.descriptorService
        self.applicabilityDomainName = model.applicabilityDomainName
        self.applicabilityDomainDescription = model.applicabilityDomainDescription
        self.qsarReadyRuleSet = model.qsarReadyRuleSet
        self.embedding = model.embedding
        self.modelCoefficients = None
        
    
class ModelResults:

    def __init__(self, adResults=None):
        
        self.experimentalValueUnitsModel = None
        self.experimentalValueUnitsDisplay = None
        self.experimentalValueSet = None
        self.predictionValueUnitsModel = None
        self.unitsModel = None
        self.predictionValueUnitsDisplay = None
        self.unitsDisplay = None
        self.predictionError = None
        self.adEstimates = []

    def to_dict(self):
        # Convert the object to a dictionary, including nested objects
        return {
            "experimentalValueUnitsModel": self.experimentalValueUnitsModel,
            "experimentalValueUnitsDisplay": self.experimentalValueUnitsDisplay,
            "experimentalValueSet": self.experimentalValueSet,
            "predictionValueUnitsModel": self.predictionValueUnitsModel,
            "unitsModel": self.unitsModel,
            "predictionValueUnitsDisplay": self.predictionValueUnitsDisplay,
            "unitsDisplay": self.unitsDisplay,
            "predictionError": self.predictionError,
            "adEstimates": self.adEstimates
        }


def _sanitize_api_chemical_identifiers(chemical):
    if not isinstance(chemical, dict):
        return chemical
    sanitized = {}
    for key, value in chemical.items():
        if key == "imageSrc":
            continue
        sanitized[key] = None if value == "N/A" else value
    return sanitized


def _standardized_chemical_changes_identity(input_smiles, standardized_chemical):
    return standardized_chemical_changes_identity(
        input_smiles,
        standardized_chemical,
        _inchi_key_from_smiles_cached,
    )


def _build_input_chemical(smiles):
    return {
        "chemId": smiles,
        "cid": None,
        "sid": None,
        "casrn": None,
        "name": None,
        "smiles": smiles,
        "canonicalSmiles": smiles,
        "inchi": None,
        "additionalProps": {},
    }


class Report:

    def __init__(self, chemical, modelDetails:ModelDetails, modelResults:ModelResults):
        
        self.chemicalIdentifiers = chemical
        self.modelDetails = modelDetails
        self.modelResults = modelResults
        self.neighborResultsPrediction = None
        self.neighborResultsTraining = None 
    
    def to_dict(self):
        # Convert the object to a dictionary, including nested objects
        return {
            "chemicalIdentifiers": _sanitize_api_chemical_identifiers(self.chemicalIdentifiers),
            "modelDetails": self.modelDetails.__dict__ if self.modelDetails else None,
            "modelResults": self.modelResults.__dict__ if self.modelResults else None,
            "neighborResultsTraining": self.neighborResultsTraining,
            "neighborResultsPrediction": self.neighborResultsPrediction,
        }

    def to_json(self):
        return json.dumps(self.to_dict(), indent=4)


class NeighborGetter:

    def get_neighbors(self, col_name_id, test_indices, n_neighbors, df_set, return_all=False):
        """Get AD dataframe for k neighbors. TODO can be done in clearer way?
        """

        # Recoding so that can have arbitrary number of neighbors (i.e. store as list), TODO check Java AD code for places this breaks things
        # Extract neighbors
        neighbors = [test_indices[:, i] for i in range(n_neighbors)]

        # Retrieve IDs for each neighbor and combine them into a list
        ids_combined = [df_set[col_name_id].loc[neighbor].tolist() for neighbor in neighbors]

        # print(json.dumps(ids_combined,indent=4))

        # Transpose ids_combined to align with test_indices rows
        ids_combined_transposed = np.array(ids_combined).T.tolist()

        if return_all:
            return ids_combined_transposed

        neighbors = ids_combined_transposed[0]
        return neighbors

    def find_neighbors_in_set(self, model, df_set, df_test_chemicals, precomputed=None, return_all=False):

        if precomputed is not None:
            test_set = df_test_chemicals[model.embedding]
            test_x = precomputed["scaler"].transform(test_set)
            test_distances, test_indices = precomputed["nbrs"].kneighbors(test_x)

            ids = precomputed["ids"]
            if return_all:
                neighbors = [[ids[idx] for idx in row_indices] for row_indices in test_indices]
                distances = [list(distance_row) for distance_row in test_distances]
            else:
                neighbors = [ids[idx] for idx in test_indices[0]]
                distances = list(test_distances[0])
            return neighbors, distances

        n_neighbors = 10
        nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='brute', metric='euclidean')
        
        useEmbedding = True  # probably should be consistent with what is use to find the Applicability domain analogs
        
        if useEmbedding:  # Using embedding descriptors picks weird neighbors sometimes:
            TrainSet = df_set[model.embedding]
            TestSet = df_test_chemicals[model.embedding]
            scaler = StandardScaler().fit(TrainSet)
            train_x, test_x = scaler.transform(TrainSet), scaler.transform(TestSet)
        
        else:  # Following just uses all TEST descriptors (removes constant ones)
            TrainSet = df_set
            TestSet = df_test_chemicals
            ids_train, labels_train, features_train, column_names_train, is_binary = dfu.prepare_instances(df=TrainSet,
                                                                                                           which_set="Training",
                                                                                                           remove_logp=model.remove_log_p_descriptors,
                                                                                                           remove_corr=False, remove_constant=True)        
            features_test = TestSet[features_train.columns]
            scaler = StandardScaler().fit(features_train)
            train_x, test_x = scaler.transform(features_train), scaler.transform(features_test)

        nbrs.fit(train_x)
        # train_distances, train_indices = nbrs.kneighbors(train_x)
        test_distances, test_indices = nbrs.kneighbors(test_x)

        col_name_id = df_set.columns[0]
        neighbors = self.get_neighbors(
            col_name_id,
            test_indices,
            n_neighbors,
            df_set,
            return_all=return_all,
        )

        # print(len(test_distances))
        # print(len(neighbors))

        if return_all:
            distances = [list(distance_row) for distance_row in test_distances]
        else:
            distances = list(test_distances[0])

        return neighbors, distances

# cache = {}


class ModelPredictor:

    def __init__(self):
        self._descriptor_api = DescriptorsAPI()
        self._units_converter = UnitsConverter()

    @staticmethod
    def _get_inchi_key_from_smiles(smiles):
        return _inchi_key_from_smiles_cached(smiles)

    @staticmethod
    def _normalize_inchi_key(inchi_key):
        return normalize_inchi_key(inchi_key)

    @classmethod
    def _ensure_chemical_inchi_key(cls, chemical, fallback_smiles=None):
        return ensure_chemical_inchi_key(
            chemical,
            cls._get_inchi_key_from_smiles,
            fallback_smiles=fallback_smiles,
        )

    @classmethod
    def _build_prediction_cache_key(cls, model_id, smiles=None, chemical=None):
        return build_prediction_cache_key(
            model_id,
            cls._get_inchi_key_from_smiles,
            smiles=smiles,
            chemical=chemical,
        )

    @classmethod
    def _build_prediction_cache_lookup_keys(cls, model_id, smiles=None, chemical=None):
        return build_prediction_cache_lookup_keys(
            model_id,
            cls._get_inchi_key_from_smiles,
            smiles=smiles,
            chemical=chemical,
        )

    @staticmethod
    def _to_lookup(df, key_col, value_cols=None):
        if df is None or df.empty or key_col not in df.columns:
            return {}

        lookup_df = df.drop_duplicates(subset=[key_col], keep='first')

        if value_cols is None:
            return lookup_df.set_index(key_col).to_dict(orient='index')

        existing_value_cols = [col for col in value_cols if col in df.columns]
        if not existing_value_cols:
            return {}

        return lookup_df.set_index(key_col)[existing_value_cols].to_dict(orient='index')

    @staticmethod
    def _prediction_to_obj(prediction):

        def _sanitize_prediction_payload(value):
            if isinstance(value, list):
                return [_sanitize_prediction_payload(item) for item in value]

            if isinstance(value, dict):
                sanitized = {}
                for key, item in value.items():
                    if key in {"chemicalIdentifiers", "standardizedChemical"}:
                        sanitized[key] = _sanitize_api_chemical_identifiers(
                            ModelPredictor._ensure_chemical_inchi_key(item)
                        )
                    else:
                        sanitized[key] = _sanitize_prediction_payload(item)
                return sanitized

            return value

        if isinstance(prediction, (dict, list)):
            return _sanitize_prediction_payload(prediction)

        if isinstance(prediction, (bytes, bytearray)):
            prediction = prediction.decode("utf-8")

        if isinstance(prediction, str):
            try:
                return _sanitize_prediction_payload(json.loads(prediction))
            except json.JSONDecodeError:
                return {"error": prediction}

        return {"error": str(prediction)}

    @staticmethod
    def _prediction_to_json_str(prediction):
        if isinstance(prediction, (dict, list)):
            return json.dumps(prediction)

        if isinstance(prediction, (bytes, bytearray)):
            return prediction.decode("utf-8")

        if isinstance(prediction, str):
            return prediction

        return json.dumps({"error": str(prediction)})

    @staticmethod
    def _preview_log_value(value, max_len: int=500) -> str:
        if isinstance(value, pd.DataFrame):
            return f"DataFrame rows={len(value.index)} cols={list(value.columns[:10])}"
        if isinstance(value, dict):
            return f"dict keys={list(value.keys())[:10]}"
        if isinstance(value, list):
            return f"list len={len(value)}"

        text = str(value).replace("\n", " ").strip()
        if len(text) > max_len:
            return text[:max_len] + "..."
        return text

    @staticmethod
    def _preview_smiles_batch(smiles_values, max_items: int=10, max_len: int=160) -> str:
        if smiles_values is None:
            return "[]"

        preview_items = []
        smiles_list = list(smiles_values)
        for smiles in smiles_list[:max_items]:
            text = str(smiles).replace("\n", " ").strip()
            if len(text) > max_len:
                text = text[:max_len] + "..."
            preview_items.append(text)

        if len(smiles_list) > max_items:
            preview_items.append(f"...(+{len(smiles_list) - max_items} more)")

        return "[" + ", ".join(repr(item) for item in preview_items) + "]"

    @staticmethod
    def _run_threaded_chunked(items, chunk_size, worker_count, chunk_handler):
        if not items:
            return []

        chunks = [chunk for _, chunk in _chunk_sequence(items, chunk_size)]
        if len(chunks) <= 1 or worker_count <= 1:
            return chunk_handler(items)

        max_workers = min(worker_count, len(chunks))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            chunk_results = list(pool.map(chunk_handler, chunks))

        flattened_results = []
        for chunk_result in chunk_results:
            flattened_results.extend(chunk_result)
        return flattened_results

    @staticmethod
    def _calculate_dynamic_chunk_size(item_count, worker_count):
        if item_count <= 0:
            raise ValueError("item_count must be positive")

        effective_workers = max(1, min(worker_count, item_count))
        return math.ceil(item_count / effective_workers)

    @staticmethod
    def _get_standardize_thread_count():
        return _get_env_positive_int("PREDICT_STANDARDIZE_THREADS", 10)

    @staticmethod
    def _get_descriptor_thread_count():
        return _get_env_positive_int("PREDICT_DESCRIPTOR_THREADS", 10)

    @staticmethod
    def _get_postprocess_process_count():
        return _get_env_positive_int("PREDICT_REPORT_PROCESSES", 4)

    @staticmethod
    def _get_postprocess_executor_kind():
        raw_value = os.getenv("PREDICT_REPORT_EXECUTOR", "thread")
        value = str(raw_value).strip().lower()

        if value in {"thread", "threads"}:
            return "thread"
        if value in {"process", "processes"}:
            return "process"

        logging.warning(
            "Invalid post-process executor %r; using default=%s",
            raw_value,
            "thread",
        )
        return "thread"

    @staticmethod
    def _strip_model_details_from_prediction(prediction):
        if isinstance(prediction, list):
            return [ModelPredictor._strip_model_details_from_prediction(item) for item in prediction]

        if isinstance(prediction, dict):
            stripped = dict(prediction)
            stripped.pop("modelDetails", None)
            return stripped

        return prediction

    @staticmethod
    def _attach_model_details_to_prediction(prediction, model_details_dict):
        if not model_details_dict or not isinstance(prediction, dict):
            return prediction

        prediction_with_details = dict(prediction)
        prediction_with_details["modelDetails"] = normalize_model_details(model_details_dict)
        return prediction_with_details

    @staticmethod
    def _prediction_from_cached_value(prediction):
        return ModelPredictor._strip_model_details_from_prediction(
            ModelPredictor._prediction_to_obj(prediction)
        )

    def _prediction_from_cached_value_for_smiles(self, prediction, fallback_smiles=None):
        prediction_obj = self._prediction_from_cached_value(prediction)
        return self._ensure_cached_prediction_uses_input_chemical(prediction_obj, fallback_smiles)

    @classmethod
    def _cached_prediction_conflicts_with_cache_key(cls, cache_key, prediction):
        return prediction_chemical_conflicts_with_cache_key(
            cache_key,
            prediction,
            cls._get_inchi_key_from_smiles,
        )

    def _ensure_cached_prediction_uses_input_chemical(self, prediction, fallback_smiles):
        if not isinstance(prediction, dict) or not fallback_smiles:
            return prediction

        if isinstance(prediction.get("standardizedChemical"), dict):
            return prediction

        chemical = prediction.get("chemicalIdentifiers")
        if not isinstance(chemical, dict):
            return prediction

        if not _standardized_chemical_changes_identity(fallback_smiles, chemical):
            return prediction

        updated_prediction = dict(prediction)
        updated_prediction["chemicalIdentifiers"] = self._build_minimal_chemical(fallback_smiles)
        updated_prediction["standardizedChemical"] = chemical
        return updated_prediction

    @staticmethod
    def _standardization_match_key(value):
        if value is None:
            return None

        value_text = str(value).strip()
        if not value_text:
            return None

        return value_text

    def _get_standardization_response_match_keys(self, chemical):
        if not isinstance(chemical, dict):
            return []

        match_keys = []

        for field_name, value in (
            ("id", chemical.get("id")),
            ("recordId", chemical.get("recordId")),
        ):
            match_key = self._standardization_match_key(value)
            if match_key:
                match_keys.append((field_name, match_key))

        deduplicated_keys = []
        seen_keys = set()
        for field_name, match_key in match_keys:
            if match_key in seen_keys:
                continue
            seen_keys.add(match_key)
            deduplicated_keys.append((field_name, match_key))

        return deduplicated_keys

    def _get_standardization_response_fallback_match_keys(self, chemical):
        if not isinstance(chemical, dict):
            return []

        match_keys = []
        chemical_with_inchi = self._ensure_chemical_inchi_key(
            chemical,
            fallback_smiles=chemical.get("chemId"),
        )
        normalized_inchi_key = self._normalize_inchi_key(chemical_with_inchi.get("inchiKey"))
        if normalized_inchi_key:
            match_keys.append(("inchiKey", normalized_inchi_key))

        for field_name, value in (
            ("chemId", chemical.get("chemId")),
            ("smiles", chemical.get("smiles")),
            ("canonicalSmiles", chemical.get("canonicalSmiles")),
        ):
            match_key = self._standardization_match_key(value)
            if match_key:
                match_keys.append((field_name, match_key))

        deduplicated_keys = []
        seen_pairs = set()
        for field_name, match_key in match_keys:
            pair = (field_name, match_key)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            deduplicated_keys.append(pair)

        return deduplicated_keys

    def _build_standardization_expected_id_map(self, smiles_list):
        expected_id_map = {}

        for index, _ in enumerate(smiles_list):
            expected_id = str(index)
            expected_id_map.setdefault(expected_id, []).append(index)

        return expected_id_map

    def _build_standardization_expected_fallback_maps(self, smiles_list):
        expected_maps = {
            "inchiKey": {},
            "chemId": {},
            "smiles": {},
            "canonicalSmiles": {},
        }

        for index, smiles in enumerate(smiles_list):
            expected_id = str(index)
            smiles_key = self._standardization_match_key(smiles)
            if smiles_key:
                for field_name in ("chemId", "smiles", "canonicalSmiles"):
                    expected_maps[field_name].setdefault(smiles_key, []).append(expected_id)

            inchi_key = self._get_inchi_key_from_smiles(smiles)
            if inchi_key:
                expected_maps["inchiKey"].setdefault(inchi_key, []).append(expected_id)

        return expected_maps

    @staticmethod
    def _select_standardization_expected_id(expected_candidates, grouped_by_id):
        if not expected_candidates:
            return None

        for expected_id in expected_candidates:
            if expected_id not in grouped_by_id:
                return expected_id

        return expected_candidates[0]

    def _build_standardization_results_by_index(self, grouped_by_id, expected_ids, smiles_list, model):
        results_by_index = {}
        mixture_count = 0
        missing_canonical_count = 0

        for index, smiles in enumerate(smiles_list):
            grouped_chemicals = grouped_by_id.get(expected_ids[index], [])
            if not grouped_chemicals:
                continue

            canonical_chemicals = [
                chemical for chemical in grouped_chemicals
                if isinstance(chemical, dict) and chemical.get("canonicalSmiles")
            ]

            if not canonical_chemicals:
                missing_canonical_count += 1
                results_by_index[index] = (f"{smiles} failed standardization", 400)
                continue

            if model.omitSalts and len(canonical_chemicals) > 1:
                mixture_count += 1
                results_by_index[index] = (f"{smiles}: model can't run mixtures", 400)
                continue

            results_by_index[index] = (canonical_chemicals[0], 200)

        return results_by_index, mixture_count, missing_canonical_count

    def _normalize_standardization_batch_results(self, chemicals, smiles_list, model):
        if not isinstance(chemicals, list):
            diagnostic = f"type={type(chemicals).__name__} preview={self._preview_log_value(chemicals)}"
            return None, diagnostic, {}, list(range(len(smiles_list)))

        if (
            len(chemicals) == len(smiles_list)
            and all(isinstance(chemical, dict) and "canonicalSmiles" in chemical for chemical in chemicals)
        ):
            positional_mismatch_reasons = []
            for index, (smiles, chemical) in enumerate(zip(smiles_list, chemicals)):
                response_match_keys = self._get_standardization_response_match_keys(chemical)
                expected_id = str(index)
                if response_match_keys:
                    if not any(response_key == expected_id for _, response_key in response_match_keys):
                        positional_mismatch_reasons.append(
                            f"index={index} expected_id={expected_id} response_keys={response_match_keys}"
                        )
                    continue

                input_inchi_key = self._get_inchi_key_from_smiles(smiles)
                chemical_with_inchi = self._ensure_chemical_inchi_key(
                    chemical,
                    fallback_smiles=chemical.get("chemId"),
                )
                chemical_inchi_key = self._normalize_inchi_key(chemical_with_inchi.get("inchiKey"))
                if (
                    input_inchi_key
                    and chemical_inchi_key
                    and not inchi_keys_match_connectivity(input_inchi_key, chemical_inchi_key)
                ):
                    positional_mismatch_reasons.append(
                        f"index={index} input_inchi={input_inchi_key} response_inchi={chemical_inchi_key}"
                    )

            if positional_mismatch_reasons:
                logging.warning(
                    "Standardization response length matched request but positional mapping was unsafe; "
                    "retrying id/fallback matching; workflow=%s batch_size=%s reasons=%s",
                    model.qsarReadyRuleSet,
                    len(smiles_list),
                    positional_mismatch_reasons[:10],
                )
            else:
                normalized_results = []
                missing_canonical_count = 0
                mixture_count = 0

                for smiles, chemical in zip(smiles_list, chemicals):
                    canonical_smiles = chemical.get("canonicalSmiles")
                    if not canonical_smiles:
                        missing_canonical_count += 1
                        normalized_results.append((f"{smiles} failed standardization", 400))
                        continue

                    if model.omitSalts and "." in canonical_smiles:
                        mixture_count += 1
                        normalized_results.append((f"{smiles}: model can't run mixtures", 400))
                        continue

                    normalized_results.append((chemical, 200))

                if missing_canonical_count or mixture_count:
                    diagnostic_parts = [
                        f"direct_response_len={len(chemicals)} expected_len={len(smiles_list)}",
                    ]
                    if missing_canonical_count:
                        diagnostic_parts.append(f"missing_canonicalSmiles={missing_canonical_count}")
                    if mixture_count:
                        diagnostic_parts.append(f"mixture_groups={mixture_count}")
                    diagnostic_parts.append(f"preview={self._preview_log_value(chemicals)}")
                    return normalized_results, " ".join(diagnostic_parts), None, []

                return normalized_results, None, None, []

        expected_id_map = self._build_standardization_expected_id_map(smiles_list)
        expected_ids = [str(index) for index, _ in enumerate(smiles_list)]
        grouped_by_id = {}
        unidentified_count = 0
        matched_by = {}
        response_key_presence = {}
        unmatched_chemicals = []

        for chemical in chemicals:
            response_match_keys = self._get_standardization_response_match_keys(chemical)

            for field_name, _ in response_match_keys:
                response_key_presence[field_name] = response_key_presence.get(field_name, 0) + 1

            matched_id = None
            matched_key_name = None
            for field_name, response_key in response_match_keys:
                if response_key not in expected_id_map:
                    continue
                matched_id = response_key
                matched_key_name = field_name
                break

            if matched_id is None:
                unmatched_chemicals.append(chemical)
                continue
            grouped_by_id.setdefault(matched_id, []).append(chemical)
            if matched_key_name:
                matched_by[matched_key_name] = matched_by.get(matched_key_name, 0) + 1

        missing_ids = [
            expected_id
            for expected_id in expected_ids
            if expected_id not in grouped_by_id
        ]

        if missing_ids and unmatched_chemicals:
            expected_fallback_maps = self._build_standardization_expected_fallback_maps(smiles_list)
            fallback_unidentified_count = 0

            for chemical in unmatched_chemicals:
                response_match_keys = self._get_standardization_response_fallback_match_keys(chemical)

                for field_name, _ in response_match_keys:
                    response_key_presence[field_name] = response_key_presence.get(field_name, 0) + 1

                matched_id = None
                matched_key_name = None
                for field_name, response_key in response_match_keys:
                    expected_map = expected_fallback_maps.get(field_name, {})
                    expected_candidates = expected_map.get(response_key)
                    if not expected_candidates:
                        continue
                    matched_id = self._select_standardization_expected_id(
                        expected_candidates,
                        grouped_by_id,
                    )
                    matched_key_name = field_name
                    break

                if matched_id is None:
                    fallback_unidentified_count += 1
                    continue

                grouped_by_id.setdefault(matched_id, []).append(chemical)
                if matched_key_name:
                    matched_by[matched_key_name] = matched_by.get(matched_key_name, 0) + 1

            unidentified_count = fallback_unidentified_count
        else:
            unidentified_count = len(unmatched_chemicals)

        missing_ids = [
            expected_id
            for expected_id in expected_ids
            if expected_id not in grouped_by_id
        ]
        missing_indices = [
            index
            for index, expected_id in enumerate(expected_ids)
            if expected_id not in grouped_by_id
        ]
        results_by_index, mixture_count, missing_canonical_count = self._build_standardization_results_by_index(
            grouped_by_id,
            expected_ids,
            smiles_list,
            model,
        )

        if grouped_by_id and not missing_ids:
            normalized_results = [
                results_by_index.get(index, (f"{smiles} failed standardization", 400))
                for index, smiles in enumerate(smiles_list)
            ]

            diagnostic_parts = [
                f"expanded_response_grouped result_len={len(chemicals)} expected_len={len(smiles_list)}",
                f"grouped_ids={len(grouped_by_id)}",
            ]

            if unidentified_count:
                diagnostic_parts.append(f"unidentified_items={unidentified_count}")
            if matched_by:
                diagnostic_parts.append(f"matched_by={matched_by}")
            if response_key_presence:
                diagnostic_parts.append(f"response_key_presence={response_key_presence}")
            if mixture_count:
                diagnostic_parts.append(f"mixture_groups={mixture_count}")
            if missing_canonical_count:
                diagnostic_parts.append(f"missing_canonical_groups={missing_canonical_count}")

            return normalized_results, " ".join(diagnostic_parts), None, []

        standardization_reason_parts = [f"result_len={len(chemicals)} expected_len={len(smiles_list)}"]
        if missing_canonical_count:
            standardization_reason_parts.append(
                f"missing_canonicalSmiles={missing_canonical_count}"
            )

        if grouped_by_id:
            standardization_reason_parts.append(f"grouped_ids={len(grouped_by_id)}")
        if missing_ids:
            standardization_reason_parts.append(f"missing_ids={missing_ids[:10]}")
        if unidentified_count:
            standardization_reason_parts.append(f"unidentified_items={unidentified_count}")
        if matched_by:
            standardization_reason_parts.append(f"matched_by={matched_by}")
        if response_key_presence:
            standardization_reason_parts.append(f"response_key_presence={response_key_presence}")

        if model.omitSalts:
            mixture_count = sum(
                1 for chemical in chemicals
                if isinstance(chemical, dict) and "." in chemical.get("canonicalSmiles", "")
            )
            if mixture_count:
                standardization_reason_parts.append(
                    f"mixtures_with_omitSalts={mixture_count}"
                )

        standardization_reason_parts.append(
            f"preview={self._preview_log_value(chemicals)}"
        )
        return None, " ".join(standardization_reason_parts), results_by_index, missing_indices

    def _standardize_smiles_individually(self, stdizer_api, smiles_list, model):
        results = []

        for smiles in smiles_list:
            try:
                results.append(self.standardizeStructure(stdizer_api, smiles, model))
            except Exception as exc:
                logging.exception(
                    "Single-smiles standardization failed; workflow=%s smiles=%s",
                    model.qsarReadyRuleSet,
                    smiles,
                )
                results.append((f"{smiles}: standardization request failed: {exc}", 500))

        return results

    def _retry_missing_standardization_subset(self, stdizer_api, smiles_list, model, split_depth=0):
        if not smiles_list:
            return []

        try:
            chemicals, code = QsarSmilesAPI.call_qsar_ready_standardize_post(
                stdizer_api,
                smiles=smiles_list,
                full=False,
                workflow=model.qsarReadyRuleSet,
            )
        except Exception as exc:
            logging.warning(
                "Retry batch standardization for missing items raised %s; falling back to single requests; "
                "workflow=%s batch_size=%s split_depth=%s error=%s",
                type(exc).__name__,
                model.qsarReadyRuleSet,
                len(smiles_list),
                split_depth,
                self._preview_log_value(exc),
            )
            return self._standardize_smiles_individually(stdizer_api, smiles_list, model)

        if code != 200:
            logging.warning(
                "Retry batch standardization for missing items failed; falling back to single requests; "
                "code=%s workflow=%s batch_size=%s split_depth=%s response=%s",
                code,
                model.qsarReadyRuleSet,
                len(smiles_list),
                split_depth,
                self._preview_log_value(chemicals),
            )
            return self._standardize_smiles_individually(stdizer_api, smiles_list, model)

        normalized_results, normalization_diagnostic, partial_results_by_index, missing_indices = (
            self._normalize_standardization_batch_results(
                chemicals,
                smiles_list,
                model,
            )
        )

        if normalized_results is not None:
            if normalization_diagnostic:
                logging.info(
                    "Standardization retry batch response normalized; workflow=%s batch_size=%s detail=%s",
                    model.qsarReadyRuleSet,
                    len(smiles_list),
                    normalization_diagnostic,
                )
            return normalized_results

        merged_results = [None] * len(smiles_list)
        partial_results_by_index = partial_results_by_index or {}
        for index, result in partial_results_by_index.items():
            merged_results[index] = result

        if missing_indices:
            logging.warning(
                "Retry batch standardization still missing items; falling back to single requests; "
                "workflow=%s batch_size=%s missing_count=%s split_depth=%s reason=%s",
                model.qsarReadyRuleSet,
                len(smiles_list),
                len(missing_indices),
                split_depth,
                normalization_diagnostic,
            )
            single_results = self._standardize_smiles_individually(
                stdizer_api,
                [smiles_list[index] for index in missing_indices],
                model,
            )
            for index, result in zip(missing_indices, single_results):
                merged_results[index] = result

        return [
            result if result is not None else (f"{smiles_list[index]} failed standardization", 400)
            for index, result in enumerate(merged_results)
        ]

    def _build_neighbor_cache(self, model, df_set):
        if df_set is None or df_set.empty or not model.embedding:
            return None

        if not set(model.embedding).issubset(df_set.columns):
            return None

        n_neighbors = min(10, len(df_set))
        if n_neighbors < 1:
            return None

        train_set = df_set[model.embedding]
        scaler = StandardScaler().fit(train_set)
        train_x = scaler.transform(train_set)
        nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='brute', metric='euclidean')
        nbrs.fit(train_x)

        return {
            "scaler": scaler,
            "nbrs": nbrs,
            "ids": df_set.iloc[:, 0].tolist(),
        }

    def _ensure_model_runtime_cache(self, model: Model):
        if getattr(model, "_runtime_cache_ready", False):
            return

        with lock:
            if getattr(model, "_runtime_cache_ready", False):
                return

            model._training_property_by_id = {}
            model._prediction_property_by_id = {}

            if model.df_training is not None and not model.df_training.empty:
                if {'ID', 'Property'}.issubset(model.df_training.columns):
                    model._training_property_by_id = model.df_training.set_index('ID')['Property'].to_dict()

            if model.df_prediction is not None and not model.df_prediction.empty:
                if {'ID', 'Property'}.issubset(model.df_prediction.columns):
                    model._prediction_property_by_id = model.df_prediction.set_index('ID')['Property'].to_dict()

            model._dsstox_by_smiles = self._to_lookup(model.df_dsstoxRecords, 'canonicalSmiles')
                    
            model._preds_test_by_id = self._to_lookup(model.df_preds_test, 'id', ['exp', 'pred'])
            model._preds_training_cv_by_id = self._to_lookup(model.df_preds_training_cv, 'id', ['exp', 'pred'])

            model._neighbors_prediction_cache = self._build_neighbor_cache(model, model.df_prediction)
            model._neighbors_training_cache = self._build_neighbor_cache(model, model.df_training)
            model._ad_runtime_cache = {}

            model._runtime_cache_ready = True

    @staticmethod
    def _iter_applicability_domains(model: Model):
        return [name for name in (model.applicabilityDomainName or "").split(" and ") if name]

    def _get_test_embedding_ad_runtime(self, model: Model):
        self._ensure_model_runtime_cache(model)

        runtime_cache = getattr(model, "_ad_runtime_cache", None)
        if runtime_cache is None:
            runtime_cache = {}
            model._ad_runtime_cache = runtime_cache

        cache_key = pc.Applicability_Domain_TEST_Embedding_Euclidean
        if cache_key in runtime_cache:
            return runtime_cache[cache_key]

        precomputed = getattr(model, "_neighbors_training_cache", None)
        if precomputed is None:
            return None

        train_set = model.df_training[model.embedding]
        if train_set is None or train_set.empty:
            return None

        cutoff = None
        if len(train_set.index) >= 4:
            train_x = precomputed["scaler"].transform(train_set)
            train_distances, _ = precomputed["nbrs"].kneighbors(train_x, n_neighbors=4)
            train_mean_distances = list(np.mean(train_distances[:, 1:], axis=1))
            cutoff = float(adu.adm.helpers.find_split_value(train_mean_distances, 0.95))

        runtime = {
            "scaler": precomputed["scaler"],
            "nbrs": precomputed["nbrs"],
            "ids": precomputed["ids"],
            "cutoff": cutoff,
            "neighbor_count": min(3, len(precomputed["ids"])),
        }
        runtime_cache[cache_key] = runtime
        return runtime

    def _resolve_model_context(self, model_id, fileAPI):
        mi = ModelInitializer()
        model = mi.init_model(model_id)

        if model is None or hasattr(model, 'modelId') is False:
            logging.error("Returning Invalid model_id for model_id=%s: model failed to initialize", model_id)
            return None, None, f"Invalid model_id: {model_id}"

        self._ensure_model_runtime_cache(model)

        # TODO: inject stdizer workflow
        model.qsarReadyRuleSet = 'qsar-ready_04242025' #TODO newer models will already have this set from the ruleset in the dataset metadata

        model_details_dict = self._get_model_details_dict(model, fileAPI)
        
        # print("model_details_dict",json.dumps(model_details_dict,indent=4))
        
        return model, model_details_dict, None

    def get_model_details_dict_for_model_id(self, model_id, fileAPI=None):
        fileAPI = fileAPI or os.getenv("FILE_API_SERVER", pc.URL_LOCAL_FILE_API)

        cached_model_details = self._read_model_details_cache(model_id, fileAPI)
        if cached_model_details is not None:
            return cached_model_details, None

        _, model_details_dict, model_error = self._resolve_model_context(model_id, fileAPI)
        return model_details_dict, model_error

    @staticmethod
    def _load_cached_report_model(model_id):
        """Read report sources without prediction, descriptors, standardization or SQL."""
        mongo_source = os.getenv("PREDICTOR_DATA_BACKEND", "mongo").lower() == "mongo"
        pinned_version = os.getenv("PREDICTOR_DATA_VERSION") if mongo_source else None
        if not pinned_version:
            for key in (model_id, str(model_id), int(model_id)):
                model = models.get(key)
                if model is not None:
                    return model
            if model_cache.model_artifact_cache_enabled():
                try:
                    model = model_cache.read_model_snapshot(model_id)
                except model_cache.ModelArtifactCacheUnavailableError:
                    if not mongo_source:
                        raise
                    model = None
                if model is not None:
                    if str(getattr(model, "modelId", "")) == str(model_id):
                        return model
                    logging.warning("Ignoring mismatched report enrichment model for model_id=%s", model_id)
        if not mongo_source:
            return None
        from db.project_data_store import get_project_repository, ProjectDataUnavailableError
        from db.mongo_model_data import load_model
        repository = None
        try:
            repository = get_project_repository(version=pinned_version)
            return load_model(repository, model_id)
        except ProjectDataUnavailableError as exc:
            raise model_cache.ModelArtifactCacheUnavailableError("Permanent Mongo report data is unavailable") from exc
        finally:
            if repository is not None:
                repository.close()

    @staticmethod
    def _remember_report_enrichment_retry(key, original, enriched):
        if key not in _REPORT_ENRICHMENT_BACKOFF and len(_REPORT_ENRICHMENT_BACKOFF) >= _REPORT_ENRICHMENT_BACKOFF_LIMIT:
            _REPORT_ENRICHMENT_BACKOFF.pop(next(iter(_REPORT_ENRICHMENT_BACKOFF)))
        _REPORT_ENRICHMENT_BACKOFF[key] = (
            time.monotonic() + _REPORT_ENRICHMENT_RETRY_SECONDS,
            deepcopy(original),
            deepcopy(enriched),
        )

    def _enrich_cached_model_details(self, model_id, fileAPI, payload, report_version, model=None):
        if (report_version >= REPORT_ENRICHMENT_VERSION
                and normalize_model_details(payload) is payload
                and not model_details_need_enrichment(payload)):
            return payload

        key = (str(model_id), fileAPI)
        with _REPORT_ENRICHMENT_LOCK:
            retry = _REPORT_ENRICHMENT_BACKOFF.get(key)
            if (
                model is None and retry is not None and time.monotonic() < retry[0]
                and (payload == retry[1] or payload == retry[2])
            ):
                return deepcopy(retry[2])

            enriched, changed = enrich_model_details(payload)
            source_available = not model_details_need_enrichment(enriched)
            if not source_available:
                try:
                    model = model if model is not None else self._load_cached_report_model(model_id)
                    if model is not None:
                        enriched, model_changed = enrich_model_details(enriched, model)
                        changed = changed or model_changed
                        source_available = not model_details_need_enrichment(enriched)
                except model_cache.ModelArtifactCacheUnavailableError:
                    logging.warning("Report enrichment source unavailable for model_id=%s; retaining cached data", model_id)

            target_version = REPORT_ENRICHMENT_VERSION if source_available else 0
            persisted = False
            if changed or target_version != report_version:
                try:
                    persisted = model_cache.update_model_details_if_unchanged(
                        model_id, fileAPI, payload, enriched, report_version=target_version,
                    )
                except model_cache.ModelArtifactCacheUnavailableError:
                    logging.warning("Could not persist report enrichment for model_id=%s; retaining cached response", model_id)

            # A concurrent reader may already hold the old document even after
            # this write succeeds. Reuse the result for that exact source too.
            self._remember_report_enrichment_retry(
                key, enriched if persisted and not source_available else payload, enriched,
            )
            return enriched

    def _rebuild_missing_model_details_cache(self, model_id, fileAPI):
        """Reconstruct missing report metadata using only the cached model."""
        key = (str(model_id), fileAPI)
        with _REPORT_ENRICHMENT_LOCK:
            retry = _REPORT_ENRICHMENT_BACKOFF.get(key)
            if retry is not None and retry[1] is None and time.monotonic() < retry[0]:
                return deepcopy(retry[2])
            try:
                model = self._load_cached_report_model(model_id)
                if model is None:
                    self._remember_report_enrichment_retry(key, None, None)
                    return None
                wrapper = getattr(model, "_model_details_cache", None)
                source = wrapper.get("payload") if isinstance(wrapper, dict) else None
                payload, _ = enrich_model_details(source if isinstance(source, dict) else {}, model)
                # Link generation only formats cached identifiers and the API URL.
                details = SimpleNamespace(**payload)
                self.addLinks(details, fileAPI)
                payload = vars(details)
                version = REPORT_ENRICHMENT_VERSION if not model_details_need_enrichment(payload) else 0
                if model_cache.model_artifact_cache_enabled():
                    try:
                        created = model_cache.write_model_details_if_absent(
                            model_id, fileAPI, payload, report_version=version,
                        )
                        if not created:
                            current, current_version = model_cache.read_model_details(
                                model_id, fileAPI, include_report_version=True,
                            )
                            if current is not None:
                                payload = self._enrich_cached_model_details(
                                    model_id, fileAPI, current, current_version, model=model,
                                )
                    except model_cache.ModelArtifactCacheUnavailableError:
                        logging.warning("Could not persist rebuilt modelDetails for model_id=%s; retaining cached response", model_id)
                self._remember_report_enrichment_retry(key, None, payload)
                return payload
            except Exception:
                logging.exception("Could not rebuild cached modelDetails for model_id=%s; retaining cached response", model_id)
                self._remember_report_enrichment_retry(key, None, None)
                return None

    def _read_model_details_cache(self, model_id, fileAPI):
        if os.getenv("PREDICTOR_DATA_BACKEND", "mongo").lower() == "mongo" and os.getenv("PREDICTOR_DATA_VERSION"):
            return None
        if not model_cache.model_artifact_cache_enabled():
            return self._rebuild_missing_model_details_cache(model_id, fileAPI)

        try:
            cached_model_details, report_version = model_cache.read_model_details(
                model_id, fileAPI, include_report_version=True,
            )
        except model_cache.ModelArtifactCacheUnavailableError as exc:
            logging.warning(
                "Predictor model details cache unavailable for model_id=%s: %s",
                model_id,
                exc,
            )
            return self._rebuild_missing_model_details_cache(model_id, fileAPI)

        if cached_model_details is None:
            return self._rebuild_missing_model_details_cache(model_id, fileAPI)
        else:
            logging.info("Loaded modelDetails model_id=%s from Mongo model details cache", model_id)
            try:
                cached_model_details = self._enrich_cached_model_details(
                    model_id, fileAPI, cached_model_details, report_version,
                )
            except Exception:
                logging.exception("Could not enrich cached modelDetails for model_id=%s; retaining cached response", model_id)
                with _REPORT_ENRICHMENT_LOCK:
                    self._remember_report_enrichment_retry(
                        (str(model_id), fileAPI), cached_model_details, cached_model_details,
                    )
        return self._refresh_model_file_links(normalize_model_details(cached_model_details), model_id, fileAPI)

    @staticmethod
    def _write_model_details_cache(model_id, fileAPI, model_details_dict, report_version=REPORT_ENRICHMENT_VERSION):
        if os.getenv("PREDICTOR_DATA_BACKEND", "mongo").lower() == "mongo" and os.getenv("PREDICTOR_DATA_VERSION"):
            return
        if not model_cache.model_artifact_cache_enabled() or not model_details_dict:
            return

        try:
            model_cache.write_model_details(
                model_id, fileAPI, model_details_dict, report_version=report_version,
            )
            logging.info("Stored modelDetails model_id=%s in Mongo model details cache", model_id)
        except model_cache.ModelArtifactCacheUnavailableError as exc:
            logging.warning(
                "Could not store modelDetails model_id=%s in Mongo model details cache: %s",
                model_id,
                exc,
            )
        except Exception:
            logging.exception("Could not store modelDetails model_id=%s in Mongo model details cache", model_id)

    def _get_model_details_dict(self, model, fileAPI):
        cache = getattr(model, "_model_details_cache", None)
        if isinstance(cache, dict) and cache.get("file_api") == fileAPI:
            payload = cache["payload"]
            if cache.get("enrichment_retry_after", 0) > time.monotonic():
                return self._refresh_model_file_links(normalize_model_details(payload), model.modelId, fileAPI)
            if (cache.get("report_version", 0) < REPORT_ENRICHMENT_VERSION
                    or normalize_model_details(payload) is not payload
                    or model_details_need_enrichment(payload)):
                persisted_payload = None
                pinned_source = os.getenv("PREDICTOR_DATA_BACKEND", "mongo").lower() == "mongo" and bool(os.getenv("PREDICTOR_DATA_VERSION"))
                if model_cache.model_artifact_cache_enabled() and not pinned_source:
                    try:
                        persisted_payload, persisted_version = model_cache.read_model_details(
                            model.modelId, fileAPI, include_report_version=True,
                        )
                    except model_cache.ModelArtifactCacheUnavailableError:
                        logging.warning("Model details storage unavailable for model_id=%s; enriching local metadata", model.modelId)
                if persisted_payload is not None:
                    payload = self._enrich_cached_model_details(
                        model.modelId, fileAPI, persisted_payload, persisted_version, model=model,
                    )
                else:
                    payload, _ = enrich_model_details(payload, model)
                    self._write_model_details_cache(
                        model.modelId, fileAPI, payload,
                        report_version=REPORT_ENRICHMENT_VERSION if not model_details_need_enrichment(payload) else 0,
                    )
                complete = not model_details_need_enrichment(payload)
                model._model_details_cache = {
                    "file_api": fileAPI, "payload": payload,
                    "report_version": REPORT_ENRICHMENT_VERSION if complete else 0,
                    "enrichment_retry_after": 0 if complete else time.monotonic() + _REPORT_ENRICHMENT_RETRY_SECONDS,
                }
            return self._refresh_model_file_links(normalize_model_details(payload), model.modelId, fileAPI)

        modelDetails = ModelDetails(model)

        if 'reg_' in model.modelMethod or 'las_' in model.modelMethod or 'gcm_' in model.modelMethod:
            if not hasattr(model, "_regression_coefficients"):
                y = model.df_training[model.df_training.columns[1]]
                X = model.df_training[model.embedding]
                model._regression_coefficients = json.loads(model.getOriginalRegressionCoefficients2(X, y))
            modelDetails.modelCoefficients = model._regression_coefficients

        self.addLinks(modelDetails, fileAPI)
        self.addPerformance(modelDetails)
        
        modelDetails.performance["train"]["N"] = getattr(model, "num_training", None)
        modelDetails.performance["fiveFoldICV"]["N"] = getattr(model, "num_training", None)
        modelDetails.performance["external"]["N"] = getattr(model, "num_prediction", None)  # TODO: rename to prediction

        # TODO later will have separate external set which is separate from prediction set 
        # if model.num_external is not None:
        #     modelDetails.performance["external"]["n"] = model.num_external

        payload = dict(modelDetails.__dict__)
        payload, _ = enrich_model_details(payload, model)
        complete = not model_details_need_enrichment(payload)
        model._model_details_cache = {
            "file_api": fileAPI, "payload": payload,
            "report_version": REPORT_ENRICHMENT_VERSION if complete else 0,
            "enrichment_retry_after": 0 if complete else time.monotonic() + _REPORT_ENRICHMENT_RETRY_SECONDS,
        }
        self._write_model_details_cache(
            model.modelId, fileAPI, payload, report_version=model._model_details_cache["report_version"],
        )
        return payload

    @staticmethod
    def _concrete_prediction_cache_key(matched_key, cached_predictions):
        if "*" not in matched_key:
            return matched_key
        prefix, suffix = matched_key.split("*", 1)
        original = cached_predictions[matched_key]
        for key, value in cached_predictions.items():
            if (
                "*" not in key and key.startswith(prefix) and key.endswith(suffix)
                and value is original
            ):
                return key
        return None

    def _enrich_cached_prediction_results(self, cached_rows, cached_predictions, results, model_details, smiles_list):
        updates = {}
        for index, matched_key, original in cached_rows:
            source = self._prediction_to_obj(original)
            enriched, changed = enrich_prediction_report(
                source, model_details,
            )
            if not changed:
                continue
            results[index] = self._prediction_from_cached_value_for_smiles(
                enriched, smiles_list[index],
            )
            concrete_key = self._concrete_prediction_cache_key(matched_key, cached_predictions)
            if concrete_key is not None:
                updates.setdefault(concrete_key, (concrete_key, original, enriched))
        if updates:
            enrich_cached_predictions(list(updates.values()))

    @staticmethod
    def _build_report_dict(
        chemical,
        model_details_dict,
        model_results,
        neighbor_results_training=None,
        neighbor_results_prediction=None,
        standardized_chemical=None,
    ):
        report = {
            "chemicalIdentifiers": _sanitize_api_chemical_identifiers(chemical),
        }
        if standardized_chemical is not None:
            report["standardizedChemical"] = _sanitize_api_chemical_identifiers(standardized_chemical)
        report.update({
            "modelDetails": model_details_dict,
            "modelResults": model_results.to_dict() if hasattr(model_results, "to_dict") else model_results,
            "neighborResultsTraining": neighbor_results_training,
            "neighborResultsPrediction": neighbor_results_prediction,
        })
        return report

    def _build_minimal_chemical(self, smiles):
        chemical = _build_input_chemical(smiles)
        return self._ensure_chemical_inchi_key(chemical, fallback_smiles=smiles)

    def _prepare_chemical_for_report(self, chemical):
        chemical = dict(chemical)

        cid_value = chemical.get("cid")
        if "smiles" in chemical and (not cid_value or cid_value == "N/A"):
            img_base64 = self.smiles_to_base64(chemical["smiles"])
            chemical["imageSrc"] = f'data:image/png;base64,{img_base64}' if img_base64 else "N/A"
        else:
            chemical["imageSrc"] = (
                build_render_image_url(
                    get_render_smiles(chemical),
                    width=400,
                    height=400,
                )
                or "N/A"
            )

        if "sid" not in chemical:
            chemical["sid"] = "N/A"
            chemical["cid"] = "N/A"
            chemical["name"] = "N/A"

        return self._ensure_chemical_inchi_key(chemical)

    def _build_prediction_error_report(self, chemical, model_details_dict, error, standardized_chemical=None):
        if isinstance(chemical, dict):
            prepared_chemical = self._prepare_chemical_for_report(chemical)
        else:
            prepared_chemical = self._build_minimal_chemical(chemical)
        prepared_standardized_chemical = (
            self._prepare_chemical_for_report(standardized_chemical)
            if isinstance(standardized_chemical, dict)
            else None
        )
        model_results = ModelResults()
        model_results.predictionError = error
        return self._build_report_dict(
            prepared_chemical,
            model_details_dict,
            model_results,
            standardized_chemical=prepared_standardized_chemical,
        )

    def _fast_test_embedding_euclidean_ad_batch(self, model, applicability_domain_name, df_prediction):
        runtime = self._get_test_embedding_ad_runtime(model)
        if runtime is None or runtime["neighbor_count"] < 1 or runtime["cutoff"] is None:
            return None

        test_set = df_prediction[model.embedding]
        test_x = runtime["scaler"].transform(test_set)
        test_distances, test_indices = runtime["nbrs"].kneighbors(
            test_x,
            n_neighbors=runtime["neighbor_count"],
        )

        results = []
        ids = runtime["ids"]
        ad_cutoff = runtime["cutoff"]

        for distance_row, index_row in zip(test_distances, test_indices):
            distances = list(distance_row)
            analog_ids = [ids[idx] for idx in index_row]
            analogs = self.setExpPredValuesForADAnalogs(model, analog_ids)
            self.addDistances(analogs, distances)

            value = float(np.mean(distance_row)) if len(distance_row) else None
            is_inside = bool(value is not None and value <= ad_cutoff)
            comparison = "<" if is_inside else ">"

            results.append(
                {
                    "AD": is_inside,
                    "analogs": analogs,
                    "AD_Cutoff": ad_cutoff,
                    "adMethod": {
                        "name": applicability_domain_name,
                        "description": "Whether or not the average Euclidean distance of the three closest training set neighbors exceeds a cutoff defined so that 95% of the training set is within the AD",
                    },
                    "value": value,
                    "conclusion": "Inside" if is_inside else "Outside",
                    "reasoning": f"Avg. distance ({value:.2f}) {comparison} {ad_cutoff:.2f}",
                }
            )

        return results

    @staticmethod
    def _unknown_applicability_domain_result(applicability_domain_name, reasoning):
        result = {
            "AD": None, "adMethod": {"name": applicability_domain_name},
            "conclusion": "Unknown", "reasoning": reasoning,
        }
        if applicability_domain_name == pc.Applicability_Domain_TEST_Fragment_Counts:
            result["fragment_table"] = []
        else:
            result["analogs"] = []
        return result

    def _build_applicability_domain_result_from_row(self, model, applicability_domain_name, row, ad_cutoff):
        ad_value = row.get("AD")
        if isinstance(ad_value, np.generic):
            ad_value = ad_value.item()
        if not isinstance(ad_value, bool):
            ad_value = None

        results = {
            "AD": ad_value,
            "adMethod": {"name": applicability_domain_name},
        }
        if ad_value is None and applicability_domain_name != pc.Applicability_Domain_TEST_Fragment_Counts:
            reason = row.get("reasoning")
            if isinstance(reason, str) and reason:
                return self._unknown_applicability_domain_result(applicability_domain_name, reason)

        if applicability_domain_name == pc.Applicability_Domain_TEST_Embedding_Euclidean \
         or applicability_domain_name == pc.Applicability_Domain_TEST_All_Descriptors_Euclidean:
            sequence_types = (list, tuple, np.ndarray, pd.Series)
            if not isinstance(row.get("ids"), sequence_types) or not isinstance(row.get("distances"), sequence_types):
                return self._unknown_applicability_domain_result(applicability_domain_name, "Neighbor IDs or distances are unavailable")
            analogs_ad, distances = list(row["ids"]), list(row["distances"])
            if len(analogs_ad) != len(distances) or not distances or any(
                not isinstance(value, (int, float, np.number)) or not np.isfinite(value) or value < 0
                for value in distances
            ):
                return self._unknown_applicability_domain_result(applicability_domain_name, "Neighbor distances are missing or invalid")
            results.update({"analogs": analogs_ad, "distances": distances, "AD_Cutoff": ad_cutoff})
            distances = results.get("distances", [])
            results["adMethod"]["description"] = 'Whether or not the average Euclidean distance of the three closest training set neighbors exceeds a cutoff defined so that 95% of the training set is within the AD'

            if distances and isinstance(ad_cutoff, (int, float, np.number)) and np.isfinite(ad_cutoff) and ad_value is not None:
                results["value"] = sum(distances) / len(distances)
                if ad_value is True:
                    results["conclusion"] = "Inside"
                    results["reasoning"] = f"Avg. distance ({results['value']:.2f}) < {ad_cutoff:.2f}"
                else:
                    results["conclusion"] = "Outside"
                    results["reasoning"] = f"Avg. distance ({results['value']:.2f}) > {ad_cutoff:.2f}"
            else:
                results["AD"] = None
                results["value"] = None
                results["conclusion"] = "Unknown"
                results["reasoning"] = "No neighbor distances available"

            if "analogs" in results:
                results["analogs"] = self.setExpPredValuesForADAnalogs(model, results["analogs"])
                self.addDistances(results["analogs"], results.get("distances", []))
                del results["distances"]

        elif applicability_domain_name == pc.Applicability_Domain_TEST_Fragment_Counts:
            results["adMethod"]["description"] = 'Whether the TEST fragments are within the training set range'
            table = row.get("fragment_table")
            reason = row.get("reasoning")
            reason = reason if isinstance(reason, str) and reason else "TEST fragment values are unavailable"
            if not isinstance(table, (list, tuple)):
                return self._unknown_applicability_domain_result(applicability_domain_name, reason)
            # Report decoration must not mutate the strategy output or a cached
            # fragment table reused for another chemical/model.
            table = [dict(fragment) for fragment in table if isinstance(fragment, dict)]
            if len(table) != len(row.get("fragment_table")):
                return self._unknown_applicability_domain_result(applicability_domain_name, "Malformed TEST fragment entries")
            results["fragment_table"] = table
            embedding = getattr(model, "embedding", None)
            embedded = {adu.adm.TESTFragmentCounts._column_key(name) for name in (embedding if embedding is not None else [])}
            gcm = 'gcm' in str(getattr(model, "modelMethod", "")).lower()
            outside, missing_model_fragment, unavailable = False, False, not table
            for fragment in table:
                name, value = fragment.get("fragment"), fragment.get("test_value")
                if not isinstance(name, str) or not isinstance(value, (int, float, np.number)) or not np.isfinite(value) or value <= 0:
                    unavailable = True
                    continue
                if gcm and adu.adm.TESTFragmentCounts._column_key(name) not in embedded:
                    missing_model_fragment = outside = True
                    fragment["fragment"] = name + "**"
                minimum, maximum = fragment.get("training_min"), fragment.get("training_max")
                if not all(isinstance(bound, (int, float, np.number)) and np.isfinite(bound) for bound in (minimum, maximum)):
                    unavailable = True
                elif value < minimum or value > maximum:
                    outside = True
                    if "*" not in fragment["fragment"]:
                        fragment["fragment"] += "*"
            if outside or (ad_value is False and table and not unavailable):
                results.update(AD=False, conclusion="Outside", reasoning=(
                    "Have fragment in test chemical that is NOT included in the model" if missing_model_fragment
                    else "Fragments in test chemical are NOT within the training set ranges"))
            elif ad_value is None or unavailable:
                results.update(AD=None, conclusion="Unknown", reasoning=reason)
            else:
                results.update(AD=True, conclusion="Inside", reasoning="Fragments in test chemical are within the training set ranges")

        else:
            results.update(conclusion="Inside" if ad_value is True else "Outside" if ad_value is False else "Unknown",
                           reasoning="Applicability-domain criterion evaluated" if ad_value is not None else "Applicability-domain result unavailable")

        return results


    def _determine_applicability_domain_batch(self, model, applicability_domain_name, df_prediction):
        if df_prediction is None or df_prediction.empty:
            return []
    
        row_count = len(df_prediction.index)
        unknown = lambda reason: self._unknown_applicability_domain_result(applicability_domain_name, reason)
        try:
            if applicability_domain_name == pc.Applicability_Domain_TEST_Embedding_Euclidean:
                try:
                    fast_results = self._fast_test_embedding_euclidean_ad_batch(model, applicability_domain_name, df_prediction)
                except Exception:
                    logging.warning("Fast AD calculation failed; retrying validated input rows. ad=%s", applicability_domain_name, exc_info=True)
                    fast_results = None
                if fast_results is not None:
                    if not isinstance(fast_results, list) or len(fast_results) != row_count:
                        return [unknown("AD output does not match input positions") for _ in range(row_count)]
                    return [value if isinstance(value, dict) else unknown("Malformed AD result") for value in fast_results]
            output, ad_cutoff = adu.generate_applicability_domain_with_preselected_descriptors_from_dfs(
                train_df=model.df_training,
                test_df=df_prediction,
                remove_log_p=model.remove_log_p_descriptors,
                embedding=model.embedding,
                applicability_domain=applicability_domain_name,
                filterColumnsInBothSets=True,
            )
        except Exception as exc:
            logging.exception("Applicability-domain calculation failed; preserving predictions. ad=%s", applicability_domain_name)
            return [unknown(f"Applicability domain could not be calculated ({type(exc).__name__})") for _ in range(row_count)]
    
        if not isinstance(output, pd.DataFrame) or output.empty:
            return [unknown("No applicability-domain result is available") for _ in range(row_count)]
        if not output.columns.is_unique:
            return [unknown("AD output contains ambiguous duplicate fields") for _ in range(row_count)]

        # Row positions are authoritative. Chemical IDs are not unique and a
        # sparse legacy result cannot safely be reindexed onto duplicate IDs.
        aligned = {}
        if '_row_pos' in output.columns:
            positions = pd.to_numeric(output['_row_pos'], errors='coerce')
            duplicates = positions.duplicated(keep=False)
            for ordinal, position in enumerate(positions):
                if pd.notna(position) and np.isfinite(position) and float(position).is_integer() and 0 <= position < row_count and not duplicates.iloc[ordinal]:
                    aligned[int(position)] = output.iloc[ordinal]
        elif len(output.index) == row_count and (
            'idTest' not in output.columns or output['idTest'].reset_index(drop=True).equals(df_prediction.iloc[:, 0].reset_index(drop=True))
        ):
            aligned = {position: output.iloc[position] for position in range(row_count)}
        elif 'idTest' in output.columns:
            input_ids = df_prediction.iloc[:, 0]
            unique_input = ~input_ids.duplicated(keep=False)
            unique_output = ~output['idTest'].duplicated(keep=False)
            try:
                by_id = {row['idTest']: row for _, row in output.loc[unique_output].iterrows()}
                aligned = {position: by_id[identifier] for position, identifier in enumerate(input_ids)
                           if unique_input.iloc[position] and identifier in by_id}
            except (TypeError, ValueError):
                aligned = {}

        results = []
        for position in range(row_count):
            row = aligned.get(position)
            if row is None:
                results.append(unknown("AD result is missing or cannot be aligned to this input position"))
                continue
            try:
                results.append(self._build_applicability_domain_result_from_row(model, applicability_domain_name, row, ad_cutoff))
            except Exception as exc:
                logging.exception("Malformed AD row; preserving this prediction. ad=%s row=%s", applicability_domain_name, position)
                results.append(unknown(f"AD result could not be read ({type(exc).__name__})"))
        return results
    def _determine_applicability_domains_batch(self, model, df_prediction):
        row_count = 0 if df_prediction is None else len(df_prediction.index)
        results_by_row = [[] for _ in range(row_count)]

        for applicability_domain in self._iter_applicability_domains(model):
            ad_results = self._determine_applicability_domain_batch(model, applicability_domain, df_prediction)
            for row_pos, row_result in enumerate(ad_results):
                results_by_row[row_pos].append(row_result)

        return results_by_row

    def _build_reports_for_precomputed_predictions(
        self,
        model,
        batch_prediction_df,
        prediction_chemicals,
        pred_array,
        report_model_details,
        generate_report,
        response_chemicals=None,
        standardized_chemicals_for_response=None,
    ):
        response_chemicals = response_chemicals if response_chemicals is not None else prediction_chemicals
        standardized_chemicals_for_response = (
            standardized_chemicals_for_response
            if standardized_chemicals_for_response is not None
            else [None] * len(prediction_chemicals)
        )
        ad_results_by_row = self._determine_applicability_domains_batch(model, batch_prediction_df)
        neighbor_results_training = None
        neighbor_results_prediction = None

        if generate_report:
            neighbor_results_training, neighbor_results_prediction = self.addNeighborsFromSets_batch(
                model,
                batch_prediction_df,
                model.unitsModel,
            )

        prepared_chemicals = [
            self._prepare_chemical_for_report(chemical)
            for chemical in prediction_chemicals
        ]
        prepared_response_chemicals = [
            self._prepare_chemical_for_report(chemical)
            for chemical in response_chemicals
        ]
        prepared_standardized_chemicals_for_response = [
            self._prepare_chemical_for_report(chemical) if isinstance(chemical, dict) else None
            for chemical in standardized_chemicals_for_response
        ]

        reports = []
        for row_pos, chemical in enumerate(prediction_chemicals):
            reports.append(
                self._finalize_prediction_report(
                    model,
                    report_model_details,
                    chemical,
                    None,
                    pred_array[row_pos],
                    generate_report=generate_report,
                    ad_results=ad_results_by_row[row_pos],
                    neighbor_results_training=None if neighbor_results_training is None else neighbor_results_training[row_pos],
                    neighbor_results_prediction=None if neighbor_results_prediction is None else neighbor_results_prediction[row_pos],
                    prepared_chemical=prepared_chemicals[row_pos],
                    prepared_response_chemical=prepared_response_chemicals[row_pos],
                    prepared_standardized_chemical=prepared_standardized_chemicals_for_response[row_pos],
                )
            )

        return reports

    def _build_reports_for_precomputed_predictions_parallel(
        self,
        model,
        batch_prediction_df,
        prediction_chemicals,
        pred_array,
        report_model_details,
        generate_report,
        response_chemicals=None,
        standardized_chemicals_for_response=None,
    ):
        row_count = len(prediction_chemicals)
        if row_count == 0:
            return []

        response_chemicals = response_chemicals if response_chemicals is not None else prediction_chemicals
        standardized_chemicals_for_response = (
            standardized_chemicals_for_response
            if standardized_chemicals_for_response is not None
            else [None] * len(prediction_chemicals)
        )

        worker_count = self._get_postprocess_process_count()
        if row_count <= 1 or worker_count <= 1:
            return self._build_reports_for_precomputed_predictions(
                model,
                batch_prediction_df,
                prediction_chemicals,
                pred_array,
                report_model_details,
                generate_report,
                response_chemicals=response_chemicals,
                standardized_chemicals_for_response=standardized_chemicals_for_response,
            )

        chunk_size = self._calculate_dynamic_chunk_size(row_count, worker_count)
        chunk_tasks = []
        executor_kind = self._get_postprocess_executor_kind()

        if executor_kind == "thread":
            self._ensure_model_runtime_cache(model)
            for start, chemicals_chunk in _chunk_sequence(prediction_chemicals, chunk_size):
                stop = start + len(chemicals_chunk)
                chunk_tasks.append(
                    (
                        batch_prediction_df.iloc[start:stop].copy(),
                        list(chemicals_chunk),
                        np.asarray(pred_array[start:stop]).reshape(-1),
                        list(response_chemicals[start:stop]),
                        list(standardized_chemicals_for_response[start:stop]),
                    )
                )

            max_workers = min(worker_count, len(chunk_tasks))
            logging.info(
                "Running prediction post-processing with threads; rows=%s chunk_size=%s threads=%s",
                row_count,
                chunk_size,
                max_workers,
            )

            def _process_chunk_thread(task):
                (
                    chunk_prediction_df,
                    chunk_prediction_chemicals,
                    chunk_pred_array,
                    chunk_response_chemicals,
                    chunk_standardized_chemicals_for_response,
                ) = task
                return self._build_reports_for_precomputed_predictions(
                    model,
                    chunk_prediction_df,
                    chunk_prediction_chemicals,
                    chunk_pred_array,
                    report_model_details,
                    generate_report,
                    response_chemicals=chunk_response_chemicals,
                    standardized_chemicals_for_response=chunk_standardized_chemicals_for_response,
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                chunk_results = list(executor.map(_process_chunk_thread, chunk_tasks))

            finalized_reports = []
            for chunk_result in chunk_results:
                finalized_reports.extend(chunk_result)
            return finalized_reports

        chunk_tasks = []
        for start, chemicals_chunk in _chunk_sequence(prediction_chemicals, chunk_size):
            stop = start + len(chemicals_chunk)
            chunk_tasks.append(
                (
                    str(model.modelId),
                    batch_prediction_df.iloc[start:stop].copy(),
                    list(chemicals_chunk),
                    np.asarray(pred_array[start:stop]).reshape(-1).tolist(),
                    report_model_details,
                    generate_report,
                    list(response_chemicals[start:stop]),
                    list(standardized_chemicals_for_response[start:stop]),
                )
            )

        max_workers = min(worker_count, len(chunk_tasks))
        logging.info(
            "Running prediction post-processing with processes; rows=%s chunk_size=%s processes=%s",
            row_count,
            chunk_size,
            max_workers,
        )
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=init_postprocess_predictor,
            mp_context=mp.get_context("spawn"),
        ) as executor:
            chunk_results = list(executor.map(_postprocess_prediction_chunk, chunk_tasks))

        finalized_reports = []
        for chunk_result in chunk_results:
            finalized_reports.extend(chunk_result)
        return finalized_reports

    def _finalize_prediction_report(
        self,
        model,
        model_details_dict,
        chemical,
        df_prediction,
        pred_value,
        generate_report=True,
        ad_results=None,
        neighbor_results_training=None,
        neighbor_results_prediction=None,
        prepared_chemical=None,
        prepared_response_chemical=None,
        prepared_standardized_chemical=None,
    ):
        chemical = prepared_chemical if prepared_chemical is not None else self._prepare_chemical_for_report(chemical)
        model_results = ModelResults()

        if ad_results is not None:
            model_results.adEstimates.extend(ad_results)
        elif model.applicabilityDomainName:
            for applicability_domain in self._iter_applicability_domains(model):
                ad_result = self.determineApplicabilityDomain(model, applicability_domain, df_prediction)
                model_results.adEstimates.append(ad_result)
        else:
            print('AD method for model was not set:', model.modelId)

        if isinstance(pred_value, np.generic):
            pred_value = pred_value.item()

        model_results.predictionValueUnitsModel = pred_value
        model_results.unitsModel = model.unitsModel

        if generate_report and (neighbor_results_training is None or neighbor_results_prediction is None):
            neighbor_results_training, neighbor_results_prediction = self.addNeighborsFromSets(model, model_results, df_prediction)

        self.setExpValue(chemical, model, model_results, neighbor_results_training, neighbor_results_prediction)

        uc = self._units_converter
        average_mass = chemical.get("averageMass")
        display_units = get_display_units(model.propertyName, model.unitsModel, model.unitsDisplay)

        if model_results.experimentalValueUnitsModel is not None:
            model_results.experimentalValueUnitsDisplay = uc.convert_units(
                model.propertyName,
                model_results.experimentalValueUnitsModel,
                model.unitsModel,
                display_units,
                chemical["sid"],
                average_mass,
            )

        model_results.predictionValueUnitsDisplay = uc.convert_units(
            model.propertyName,
            pred_value,
            model.unitsModel,
            display_units,
            chemical["sid"],
            average_mass,
        )
        model_results.unitsDisplay = display_units

        if generate_report and (neighbor_results_training is None or neighbor_results_prediction is None):
            neighbor_results_training, neighbor_results_prediction = self.addNeighborsFromSets(model, model_results, df_prediction)

        return self._build_report_dict(
            prepared_response_chemical if prepared_response_chemical is not None else chemical,
            model_details_dict,
            model_results,
            neighbor_results_training=neighbor_results_training,
            neighbor_results_prediction=neighbor_results_prediction,
            standardized_chemical=prepared_standardized_chemical,
        )

    def _standardize_smiles_batch_subset(self, stdizer_api, smiles_list, model, split_depth=0):
        if len(smiles_list) == 1:
            return self._standardize_smiles_individually(stdizer_api, smiles_list, model)

        try:
            chemicals, code = QsarSmilesAPI.call_qsar_ready_standardize_post(
                stdizer_api,
                smiles=smiles_list,
                full=False,
                workflow=model.qsarReadyRuleSet,
            )
            if code == 200:
                normalized_results, normalization_diagnostic, partial_results_by_index, missing_indices = (
                    self._normalize_standardization_batch_results(
                        chemicals,
                        smiles_list,
                        model,
                    )
                )
                if normalized_results is not None:
                    if normalization_diagnostic:
                        logging.info(
                            "Standardization batch response normalized; workflow=%s batch_size=%s detail=%s",
                            model.qsarReadyRuleSet,
                            len(smiles_list),
                            normalization_diagnostic,
                        )
                    return normalized_results

                merged_results = [None] * len(smiles_list)
                partial_results_by_index = partial_results_by_index or {}
                for index, result in partial_results_by_index.items():
                    merged_results[index] = result

                if missing_indices:
                    missing_smiles = [smiles_list[index] for index in missing_indices]
                    logging.warning(
                        "Standardization batch returned partial matches, retrying only missing items; "
                        "workflow=%s batch_size=%s missing_count=%s split_depth=%s reason=%s",
                        model.qsarReadyRuleSet,
                        len(smiles_list),
                        len(missing_indices),
                        split_depth,
                        normalization_diagnostic,
                    )
                    retried_results = self._retry_missing_standardization_subset(
                        stdizer_api,
                        missing_smiles,
                        model,
                        split_depth + 1,
                    )
                    for index, result in zip(missing_indices, retried_results):
                        merged_results[index] = result

                    return [
                        result if result is not None else (f"{smiles_list[index]} failed standardization", 400)
                        for index, result in enumerate(merged_results)
                    ]

                standardization_reason = normalization_diagnostic
            else:
                standardization_reason = (
                    f"type={type(chemicals).__name__} "
                    f"preview={self._preview_log_value(chemicals)}"
                )

            logging.warning(
                "Standardization batch call failed or returned unexpected shape, falling back to single requests; "
                "code=%s workflow=%s batch_size=%s split_depth=%s reason=%s",
                code,
                model.qsarReadyRuleSet,
                len(smiles_list),
                split_depth,
                standardization_reason,
            )
            return self._standardize_smiles_individually(stdizer_api, smiles_list, model)
        except Exception as exc:
            logging.warning(
                "Batch standardization request raised %s, falling back to single requests; "
                "workflow=%s batch_size=%s split_depth=%s error=%s",
                type(exc).__name__,
                model.qsarReadyRuleSet,
                len(smiles_list),
                split_depth,
                self._preview_log_value(exc),
            )
            return self._standardize_smiles_individually(stdizer_api, smiles_list, model)

    def _standardize_smiles_batch(self, stdizer_api, smiles_list, model):
        return self._reuse_preprocessing(
            standardization_cache,
            (stdizer_api, model.qsarReadyRuleSet, bool(model.omitSalts)),
            smiles_list,
            lambda missing: self._standardize_smiles_batch_uncached(stdizer_api, missing, model),
        )

    @staticmethod
    def _reuse_preprocessing(cache, context, structures, calculate):
        results = [cache.get((context, structure)) for structure in structures]
        missing_indices = [index for index, value in enumerate(results) if value is None]
        if missing_indices:
            calculated = calculate([structures[index] for index in missing_indices])
            if len(calculated) != len(missing_indices):
                raise ValueError("Preprocessing result count does not match input count")
            for index, value in zip(missing_indices, calculated):
                results[index] = value
                if value[1] == 200:
                    # Batch-local IDs must never leak into a later request.
                    if isinstance(value[0], dict):
                        value = (dict(value[0]), value[1])
                        value[0].pop("id", None)
                        value[0].pop("recordId", None)
                    cache.put((context, structures[index]), value)
        logging.info("Preprocessing reuse: inputs=%s hits=%s misses=%s", len(structures),
                     len(structures) - len(missing_indices), len(missing_indices))
        return results

    def _standardize_smiles_batch_uncached(self, stdizer_api, smiles_list, model):
        if not smiles_list:
            return []

        worker_count = self._get_standardize_thread_count()
        if len(smiles_list) <= 1 or worker_count <= 1:
            return self._standardize_smiles_batch_subset(stdizer_api, smiles_list, model)

        chunk_size = self._calculate_dynamic_chunk_size(len(smiles_list), worker_count)
        active_workers = min(worker_count, math.ceil(len(smiles_list) / chunk_size))
        logging.info(
            "Running batch standardization with threads; batch_size=%s chunk_size=%s threads=%s",
            len(smiles_list),
            chunk_size,
            active_workers,
        )
        return self._run_threaded_chunked(
            list(smiles_list),
            chunk_size,
            worker_count,
            lambda chunk: self._standardize_smiles_batch_subset(stdizer_api, chunk, model),
        )

    def _calculate_descriptors_batch_subset(self, descriptors_api, qsar_smiles_subset, descriptor_service, split_depth=0):
        if not qsar_smiles_subset:
            return []

        if len(qsar_smiles_subset) == 1:
            return [self._descriptor_api.calculate_descriptors(descriptors_api, qsar_smiles_subset[0], descriptor_service)]

        df_batch, code = self._descriptor_api.calculate_descriptors_batch(descriptors_api, qsar_smiles_subset, descriptor_service)
        if code == 200 and isinstance(df_batch, pd.DataFrame) and len(df_batch.index) == len(qsar_smiles_subset):
            return [(df_batch.iloc[[row_pos]].copy(), 200) for row_pos in range(len(qsar_smiles_subset))]

        if code == 400 and len(qsar_smiles_subset) > 1:
            mid = len(qsar_smiles_subset) // 2
            left_subset = qsar_smiles_subset[:mid]
            right_subset = qsar_smiles_subset[mid:]
            logging.warning(
                "Descriptor batch returned HTTP 400; splitting batch and retrying; "
                "descriptor_service=%s batch_size=%s split_depth=%s left_size=%s right_size=%s smiles=%s",
                descriptor_service,
                len(qsar_smiles_subset),
                split_depth,
                len(left_subset),
                len(right_subset),
                self._preview_smiles_batch(qsar_smiles_subset),
            )
            return (
                self._calculate_descriptors_batch_subset(descriptors_api, left_subset, descriptor_service, split_depth + 1)
                +self._calculate_descriptors_batch_subset(descriptors_api, right_subset, descriptor_service, split_depth + 1)
            )

        if isinstance(df_batch, pd.DataFrame):
            batch_reason = (
                f"rows={len(df_batch.index)} expected_rows={len(qsar_smiles_subset)} "
                f"columns={list(df_batch.columns[:10])}"
            )
        else:
            batch_reason = (
                f"type={type(df_batch).__name__} "
                f"preview={self._preview_log_value(df_batch)}"
            )

        logging.warning(
            "Descriptor batch call failed or returned unexpected shape for subset, "
            "falling back to per-smiles calls; code=%s descriptor_service=%s batch_size=%s split_depth=%s smiles=%s reason=%s",
            code,
            descriptor_service,
            len(qsar_smiles_subset),
            split_depth,
            self._preview_smiles_batch(qsar_smiles_subset),
            batch_reason,
        )

        max_workers = int(os.getenv("PREDICT_DESCRIPTOR_FALLBACK_WORKERS", min(32, (os.cpu_count() or 1) * 5)))
        max_workers = max(1, min(max_workers, len(qsar_smiles_subset)))

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(
                lambda smiles: self._descriptor_api.calculate_descriptors(descriptors_api, smiles, descriptor_service),
                qsar_smiles_subset,
            ))

    def _calculate_descriptors_batch(self, descriptors_api, qsar_smiles_list, descriptor_service):
        return self._reuse_preprocessing(
            descriptor_cache,
            (descriptors_api, descriptor_service),
            qsar_smiles_list,
            lambda missing: self._calculate_descriptors_batch_uncached(descriptors_api, missing, descriptor_service),
        )

    def _calculate_descriptors_batch_uncached(self, descriptors_api, qsar_smiles_list, descriptor_service):
        if not qsar_smiles_list:
            return []

        worker_count = self._get_descriptor_thread_count()
        if len(qsar_smiles_list) <= 1 or worker_count <= 1:
            return self._calculate_descriptors_batch_subset(descriptors_api, list(qsar_smiles_list), descriptor_service)

        chunk_size = self._calculate_dynamic_chunk_size(len(qsar_smiles_list), worker_count)
        active_workers = min(worker_count, math.ceil(len(qsar_smiles_list) / chunk_size))
        logging.info(
            "Running descriptor batches with threads; batch_size=%s chunk_size=%s threads=%s descriptor_service=%s",
            len(qsar_smiles_list),
            chunk_size,
            active_workers,
            descriptor_service,
        )
        return self._run_threaded_chunked(
            list(qsar_smiles_list),
            chunk_size,
            worker_count,
            lambda chunk: self._calculate_descriptors_batch_subset(descriptors_api, chunk, descriptor_service),
        )

    def _predict_model_smiles_batch_from_standardized_results(
        self,
        model,
        descriptors_api,
        smiles_list,
        standardized_results,
        report_model_details=None,
        generate_report=True,
    ):
        results = [None] * len(smiles_list)
        standardized_indices = []
        standardized_smiles = []
        standardized_chemicals = []
        response_chemicals = []
        standardized_chemicals_for_response = []

        for idx, (chemical, code) in enumerate(standardized_results):
            if code != 200:
                error_chemical = self._build_minimal_chemical(smiles_list[idx])
                results[idx] = self._build_prediction_error_report(error_chemical, report_model_details, chemical)
                continue

            canonical_smiles = chemical.get("canonicalSmiles") if isinstance(chemical, dict) else None
            if not canonical_smiles:
                error_chemical = self._build_minimal_chemical(smiles_list[idx])
                results[idx] = self._build_prediction_error_report(
                    error_chemical,
                    report_model_details,
                    "Standardization returned empty canonicalSmiles",
                )
                continue

            standardized_indices.append(idx)
            standardized_smiles.append(canonical_smiles)
            standardized_chemical = dict(chemical)
            standardized_chemicals.append(standardized_chemical)

            if _standardized_chemical_changes_identity(smiles_list[idx], standardized_chemical):
                response_chemicals.append(_build_input_chemical(smiles_list[idx]))
                standardized_chemicals_for_response.append(standardized_chemical)
            else:
                response_chemicals.append(standardized_chemical)
                standardized_chemicals_for_response.append(None)

        descriptor_results = self._calculate_descriptors_batch(descriptors_api, standardized_smiles, model.descriptorService)

        prediction_frames = []
        prediction_indices = []
        prediction_chemicals = []
        prediction_response_chemicals = []
        prediction_standardized_chemicals_for_response = []

        for offset, descriptor_result in enumerate(descriptor_results):
            original_idx = standardized_indices[offset]
            chemical = standardized_chemicals[offset]
            response_chemical = response_chemicals[offset]
            standardized_chemical_for_response = standardized_chemicals_for_response[offset]

            if descriptor_result is None:
                results[original_idx] = self._build_prediction_error_report(
                    response_chemical,
                    report_model_details,
                    "Descriptor calculation did not return a result",
                    standardized_chemical=standardized_chemical_for_response,
                )
                continue

            df_prediction, code = descriptor_result
            if code != 200:
                results[original_idx] = self._build_prediction_error_report(
                    response_chemical,
                    report_model_details,
                    df_prediction,
                    standardized_chemical=standardized_chemical_for_response,
                )
                continue

            descriptor_error = self._descriptor_input_error(df_prediction, model.embedding)
            if descriptor_error:
                results[original_idx] = self._build_prediction_error_report(
                    response_chemical, report_model_details, descriptor_error,
                    standardized_chemical=standardized_chemical_for_response,
                )
                continue

            prediction_frames.append(df_prediction)
            prediction_indices.append(original_idx)
            prediction_chemicals.append(chemical)
            prediction_response_chemicals.append(response_chemical)
            prediction_standardized_chemicals_for_response.append(standardized_chemical_for_response)

        if prediction_frames:
            batch_prediction_df = pd.concat(prediction_frames, ignore_index=True)
            predictions = model.do_predictions(batch_prediction_df)

            if predictions is None:
                for idx, response_chemical, standardized_chemical_for_response in zip(
                    prediction_indices,
                    prediction_response_chemicals,
                    prediction_standardized_chemicals_for_response,
                ):
                    results[idx] = self._build_prediction_error_report(
                        response_chemical,
                        report_model_details,
                        "Model could not generate predictions",
                        standardized_chemical=standardized_chemical_for_response,
                    )
            else:
                pred_array = np.asarray(predictions).reshape(-1)
                if pred_array.size != len(prediction_indices):
                    for idx, response_chemical, standardized_chemical_for_response in zip(
                        prediction_indices,
                        prediction_response_chemicals,
                        prediction_standardized_chemicals_for_response,
                    ):
                        results[idx] = self._build_prediction_error_report(
                            response_chemical,
                            report_model_details,
                            "Model returned an unexpected number of predictions",
                            standardized_chemical=standardized_chemical_for_response,
                        )
                else:
                    finalized_reports = self._build_reports_for_precomputed_predictions_parallel(
                        model,
                        batch_prediction_df,
                        prediction_chemicals,
                        pred_array,
                        report_model_details,
                        generate_report,
                        response_chemicals=prediction_response_chemicals,
                        standardized_chemicals_for_response=prediction_standardized_chemicals_for_response,
                    )

                    for row_pos, idx in enumerate(prediction_indices):
                        results[idx] = finalized_reports[row_pos]

        for idx, prediction in enumerate(results):
            if prediction is None:
                results[idx] = {"smiles": smiles_list[idx], "error": "Prediction failed unexpectedly"}

        return results

    @staticmethod
    def _descriptor_input_error(frame, embedding):
        missing = [name for name in embedding if name not in frame.columns]
        if missing:
            return "Required model descriptors are unavailable: " + ", ".join(map(str, missing[:10]))
        try:
            values = frame[embedding].to_numpy(dtype=float)
        except (ValueError, TypeError):
            return "Missing model descriptors: required values are non-numeric"
        if not np.isfinite(values).all():
            return "Missing model descriptors: required values are missing or non-finite"
        return None

    @timer
    def predict_model_smiles_batch(self, model_id, smiles_list, generate_report=True, include_model_details=True):
        print(f"Predicting with model {model_id} and {STDIZER_API}, {DESCRIPTORS_API} for {len(smiles_list)} SMILES")

        fileAPI = os.getenv("FILE_API_SERVER", pc.URL_LOCAL_FILE_API)

        model, model_details_dict, model_error = self._resolve_model_context(model_id, fileAPI)
        if model is None:
            return [{"smiles": smiles, "error": model_error} for smiles in smiles_list]

        report_model_details = model_details_dict if include_model_details else None
        standardized_results = self._standardize_smiles_batch(STDIZER_API, smiles_list, model)
        
        return self._predict_model_smiles_batch_from_standardized_results(
            model,
            DESCRIPTORS_API,
            smiles_list,
            standardized_results,
            report_model_details=report_model_details,
            generate_report=generate_report,
        )

    def _predict_from_db_batch(self, model_id, smiles_list, include_model_details=True):

        # print(f"_predict_from_db_batch: {model_id} and {STDIZER_API}, {DESCRIPTORS_API} for {len(smiles_list)} SMILES")

        if not smiles_list:
            return []

        fileAPI = os.getenv("FILE_API_SERVER", pc.URL_LOCAL_FILE_API)
        model_details_dict = self._read_model_details_cache(model_id, fileAPI)
        descriptor_service = (model_details_dict or {}).get("descriptorService")
        refusals = {index: refusal for index, smiles in enumerate(smiles_list)
                    if (refusal := self._prediction_input_refusal(smiles, descriptor_service)) is not None}
        cache_keys = [None if index in refusals else self._build_prediction_cache_key(model_id, smiles=smiles)
                      for index, smiles in enumerate(smiles_list)]
        lookup_keys_by_index = [
            [] if index in refusals else self._build_prediction_cache_lookup_keys(model_id, smiles=smiles)
            for index, smiles in enumerate(smiles_list)
        ]
        lookup_keys = []
        for candidate_keys in lookup_keys_by_index:
            lookup_keys.extend(key for key in candidate_keys if key and key not in lookup_keys)
        pinned_source = os.getenv("PREDICTOR_DATA_BACKEND", "mongo").lower() == "mongo" and bool(os.getenv("PREDICTOR_DATA_VERSION"))
        cached_predictions = {} if pinned_source or not lookup_keys else get_cached_predictions(lookup_keys)

        results = [None] * len(smiles_list)
        missing_indices = []
        missing_smiles = []
        missing_cache_keys = []
        cached_rows = []
        replacements = {}

        for idx, cache_key in enumerate(cache_keys):
            if idx in refusals:
                results[idx] = self._build_prediction_error_report(smiles_list[idx], None, refusals[idx]["message"])
                continue
            matched_cache_key = None
            prediction = None
            for lookup_key in lookup_keys_by_index[idx]:
                prediction = cached_predictions.get(lookup_key)
                if prediction is not None:
                    matched_cache_key = lookup_key
                    break
            if prediction is not None and "." in smiles_list[idx].split("|", 1)[0]:
                # Historical caches may contain a desalted parent even when the
                # current model/workflow refuses that disconnected input. Reuse
                # the normal standardization path instead of granting a hit a
                # different input policy. CX coordinate decimals are not dots
                # between molecular components. Preserve the stored value for CAS.
                replacements[idx] = (matched_cache_key, prediction)
                prediction = None
            if prediction is not None:
                full_report = self._prediction_to_obj(prediction)
                embedded = full_report.get("modelDetails") if isinstance(full_report, dict) else None
                details = model_details_dict or (embedded if isinstance(embedded, dict) else None)
                service = (details or {}).get("descriptorService")
                if not service:
                    atomic = self._prediction_input_refusal(smiles_list[idx], "WebTEST")
                    if atomic and atomic.get("details", {}).get("reason") == "single_heavy_atom_webtest":
                        service = self._descriptor_service_for_cached_input(model_id)
                        if not service:
                            results[idx] = self._build_prediction_error_report(
                                smiles_list[idx], None,
                                "Model descriptor metadata is unavailable; this single-atom cached prediction cannot be validated.",
                            )
                            continue
                refusal = self._prediction_input_refusal(smiles_list[idx], service)
                if refusal:
                    results[idx] = self._build_prediction_error_report(smiles_list[idx], None, refusal["message"])
                    continue
                prediction_obj = self._prediction_from_cached_value(prediction)
                if matched_cache_key is not None and self._cached_prediction_conflicts_with_cache_key(matched_cache_key, prediction_obj):
                    logging.warning(
                        "Ignoring cached prediction whose chemicalIdentifiers conflict with cache key; "
                        "key=%s smiles=%s",
                        matched_cache_key,
                        smiles_list[idx],
                    )
                    replacements[idx] = (matched_cache_key, prediction)
                elif self._cached_source_eligible(full_report, service):
                    enriched, _ = enrich_prediction_report(full_report, details)
                    if prediction_report_missing_fields(enriched, details):
                        replacements[idx] = (matched_cache_key, prediction)
                    else:
                        results[idx] = self._ensure_cached_prediction_uses_input_chemical(
                            self._prediction_from_cached_value(enriched),
                            smiles_list[idx],
                        )
                        cached_rows.append((idx, matched_cache_key, prediction))
                        continue
                else:
                    # A finite-graph cache key can alias a generalized source.
                    # Regenerate the valid request rather than inherit it.
                    replacements[idx] = (matched_cache_key, prediction)

            missing_indices.append(idx)
            missing_smiles.append(smiles_list[idx])
            missing_cache_keys.append(cache_key)

        model = None
        if model_details_dict is None or not all(model_details_dict.get(name) for name in ("propertyName", "unitsModel", "unitsDisplay")):
            for _, _, original in cached_rows:
                cached_report = self._prediction_to_obj(original)
                embedded = cached_report.get("modelDetails") if isinstance(cached_report, dict) else None
                if isinstance(embedded, dict) and str(embedded.get("modelId", model_id)) == str(model_id):
                    if model_details_dict is None:
                        model_details_dict, _ = enrich_model_details(embedded)
                    else:
                        model_details_dict = prediction_report_model_details(cached_report, model_details_dict)
                    break

        if missing_indices:
            model, resolved_model_details_dict, model_error = self._resolve_model_context(model_id, fileAPI)
            if model_details_dict is None:
                model_details_dict = resolved_model_details_dict
            if model is None:
                for idx, smiles in zip(missing_indices, missing_smiles):
                    results[idx] = self._build_prediction_error_report(smiles, None, model_error)

                if cached_rows:
                    try:
                        self._enrich_cached_prediction_results(
                            cached_rows, cached_predictions, results, model_details_dict, smiles_list,
                        )
                    except Exception:
                        logging.exception("Could not enrich cached predictions for model_id=%s; retaining cached response", model_id)

                if include_model_details and model_details_dict:
                    results = [
                        self._attach_model_details_to_prediction(prediction, model_details_dict)
                        if prediction is not None else prediction
                        for prediction in results
                    ]
                return results

        if missing_indices:
            retained = []
            for index, smiles, cache_key in zip(missing_indices, missing_smiles, missing_cache_keys):
                refusal = self._prediction_input_refusal(smiles, getattr(model, "descriptorService", None))
                if refusal is not None:
                    results[index] = self._build_prediction_error_report(smiles, None, refusal["message"])
                else:
                    retained.append((index, smiles, cache_key))
            missing_indices = [row[0] for row in retained]
            missing_smiles = [row[1] for row in retained]
            missing_cache_keys = [row[2] for row in retained]

        if missing_indices:
            standardized_results = self._standardize_smiles_batch(STDIZER_API, missing_smiles, model)
            generated_results = self._predict_model_smiles_batch_from_standardized_results(
                model,
                DESCRIPTORS_API,
                missing_smiles,
                standardized_results,
                report_model_details=None,
                generate_report=True,
            )
            cache_entries = []
            repaired_entries = []
            
            for idx, cache_key, prediction in zip(missing_indices, missing_cache_keys, generated_results):
                prediction_obj = self._prediction_from_cached_value(prediction)
                prediction_obj, _ = enrich_prediction_report(prediction_obj, model_details_dict)
                missing = prediction_report_missing_fields(prediction_obj, model_details_dict)
                if missing:
                    prediction_obj = self._build_prediction_error_report(
                        smiles_list[idx], None, "Prediction report could not be completed: " + ", ".join(missing),
                    )
                results[idx] = prediction_obj
                if idx in replacements:
                    matched_key, original = replacements[idx]
                    concrete_key = self._concrete_prediction_cache_key(matched_key, cached_predictions)
                    if concrete_key is not None:
                        repaired_entries.append((concrete_key, original, prediction_obj))
                elif cache_key is not None:
                    cache_entries.append((cache_key, prediction_obj))

            if not pinned_source:
                cache_predictions(cache_entries)
                if repaired_entries:
                    enrich_cached_predictions(repaired_entries)

        if cached_rows:
            try:
                self._enrich_cached_prediction_results(
                    cached_rows, cached_predictions, results, model_details_dict, smiles_list,
                )
            except Exception:
                logging.exception("Could not enrich cached predictions for model_id=%s; retaining cached response", model_id)

        if include_model_details and model_details_dict:
            results = [
                self._attach_model_details_to_prediction(prediction, model_details_dict)
                if prediction is not None else prediction
                for prediction in results
            ]

        return results

    @staticmethod
    def _prediction_input_refusal(smiles, descriptor_service=None):
        engine = getattr(_INDIGO_UTILS_LOCAL, "eligibility_engine", None)
        if engine is None:
            engine = _INDIGO_UTILS_LOCAL.eligibility_engine = Indigo()
        return prediction_input_refusal(smiles, descriptor_service, load_molecule=engine.loadMolecule)

    @staticmethod
    def _descriptor_service_for_cached_input(model_id):
        if os.getenv("PREDICTOR_DATA_BACKEND", "mongo").lower() != "mongo":
            return None
        from db.project_data_store import get_project_repository, ProjectDataUnavailableError
        from db.mongo_model_data import get_model_descriptor_service
        repository = None
        try:
            repository = get_project_repository()
            return get_model_descriptor_service(repository, model_id)
        except ProjectDataUnavailableError:
            return None
        finally:
            if repository is not None:
                repository.close()

    @classmethod
    def _cached_source_eligible(cls, report, descriptor_service=None):
        if not isinstance(report, dict):
            return False
        found_source = False
        for name in ("chemicalIdentifiers", "chemical", "standardizedChemical"):
            chemical = report.get(name)
            if isinstance(chemical, dict):
                for field in ("smiles", "canonicalSmiles"):
                    smiles = chemical.get(field)
                    if isinstance(smiles, str) and smiles.strip():
                        found_source = True
                        if cls._prediction_input_refusal(smiles, descriptor_service):
                            return False
        return found_source

    @timer
    def predictFromDB(self, model_id, smiles, include_model_details=True):
        """
        Runs whole workflow: standardize, descriptors, prediction, applicability domain
        :param model_id:
        :param smiles:
        :param mwu:
        :return:
        """

        # print(f"predictFromDB: {model_id} and {STDIZER_API}, {DESCRIPTORS_API} for {len(smiles)} SMILES")

        if isinstance(smiles, str):
            predictions = self._predict_from_db_batch(
                model_id,
                [smiles],
                include_model_details=include_model_details,
            )
            return predictions[0] if predictions else {"smiles": smiles, "error": "Prediction failed unexpectedly"}

        smiles_list = list(smiles)
        return self._predict_from_db_batch(
            model_id,
            smiles_list,
            include_model_details=include_model_details,
        )

    def addPerformance(self, md: ModelDetails):
        ms = md.modelStatistics or {}
    
        def set_metric(block: dict, out_key: str, *candidates: str):
            """Put first existing metric from candidates into block[out_key]."""
            for k in candidates:
                if k in ms and ms[k] is not None:
                    block[out_key] = ms[k]
                    return
            block[out_key] = None
    
        md.performance = {}
    
        md.performance["train"] = {}
        md.performance["fiveFoldICV"] = {}
        md.performance["external"] = {}   # TODO rename to "prediction"
        md.performance["externalAD"] = {}
    
        num_categories = getattr(md, "num_categories", None)
        if num_categories is None:
            num_categories = getattr(md, "numCategories", None)
    
        is_multiclass_3 = bool(md.propertyIsBinary and num_categories == 3)
    
        if md.propertyIsBinary and not is_multiclass_3:
            # Standard binary classification
            set_metric(md.performance["train"], "A", "Concordance_Training")
            set_metric(md.performance["train"], "BA", "BA_Training")
            set_metric(md.performance["train"], "SN", "SN_Training")
            set_metric(md.performance["train"], "SP", "SP_Training")
    
            set_metric(md.performance["fiveFoldICV"], "BA", "BA_CV_Training")
            set_metric(md.performance["fiveFoldICV"], "SN", "SN_CV_Training")
            set_metric(md.performance["fiveFoldICV"], "SP", "SP_CV_Training")
    
            set_metric(md.performance["external"], "A", "Concordance_Test")
            set_metric(md.performance["external"], "BA", "BA_Test")
            set_metric(md.performance["external"], "SN", "SN_Test")
            set_metric(md.performance["external"], "SP", "SP_Test")
    
            set_metric(md.performance["externalAD"], "BA_inside_AD", "BA_Test_inside_AD")
            set_metric(md.performance["externalAD"], "BA_outside_AD", "BA_Test_outside_AD")
            set_metric(md.performance["externalAD"], "Fraction_inside_AD", "Coverage_Test")
    
        elif is_multiclass_3:
            # 3-class classification: use recalls instead of SN/SP
            set_metric(md.performance["train"], "A", "Concordance_Training")
            set_metric(md.performance["train"], "BA", "BA_Training")
            set_metric(md.performance["train"], "RECALL_CLASS_0", "RECALL_CLASS_0_Training")
            set_metric(md.performance["train"], "RECALL_CLASS_1", "RECALL_CLASS_1_Training")
            set_metric(md.performance["train"], "RECALL_CLASS_2", "RECALL_CLASS_2_Training")
    
            set_metric(md.performance["fiveFoldICV"], "BA", "BA_CV_Training")
            set_metric(md.performance["fiveFoldICV"], "RECALL_CLASS_0", "RECALL_CLASS_0_CV_Training")
            set_metric(md.performance["fiveFoldICV"], "RECALL_CLASS_1", "RECALL_CLASS_1_CV_Training")
            set_metric(md.performance["fiveFoldICV"], "RECALL_CLASS_2", "RECALL_CLASS_2_CV_Training")
    
            set_metric(md.performance["external"], "A", "Concordance_Test")
            set_metric(md.performance["external"], "BA", "BA_Test")
            set_metric(md.performance["external"], "RECALL_CLASS_0", "RECALL_CLASS_0_Test")
            set_metric(md.performance["external"], "RECALL_CLASS_1", "RECALL_CLASS_1_Test")
            set_metric(md.performance["external"], "RECALL_CLASS_2", "RECALL_CLASS_2_Test")
    
            set_metric(md.performance["externalAD"], "BA_inside_AD", "BA_Test_inside_AD")
            set_metric(md.performance["externalAD"], "BA_outside_AD", "BA_Test_outside_AD")
            set_metric(md.performance["externalAD"], "Fraction_inside_AD", "Coverage_Test")
    
        else:
            # Regression
            set_metric(md.performance["train"], "R2", "PearsonRSQ_Training", "R2_Training")
            set_metric(md.performance["train"], "RMSE", "RMSE_Training")
            set_metric(md.performance["train"], "MAE", "MAE_Training")
    
            set_metric(md.performance["fiveFoldICV"], "R2", "PearsonRSQ_CV_Training", "PearsonRSQ_CV")
            set_metric(md.performance["fiveFoldICV"], "RMSE", "RMSE_CV_Training", "RMSE_CV", "RMSE_CV_Train")
            set_metric(md.performance["fiveFoldICV"], "MAE", "MAE_CV_Training", "MAE_CV")
    
            set_metric(md.performance["external"], "R2", "PearsonRSQ_Test", "R2_Test")
            set_metric(md.performance["external"], "RMSE", "RMSE_Test")
            set_metric(md.performance["external"], "MAE", "MAE_Test")
    
            set_metric(md.performance["externalAD"], "MAE_inside_AD", "MAE_Test_inside_AD")
            set_metric(md.performance["externalAD"], "MAE_outside_AD", "MAE_Test_outside_AD")
            set_metric(md.performance["externalAD"], "Fraction_inside_AD", "Coverage_Test")
    
        md.modelStatistics = None
    
    
    
    def smiles_to_base64(self, smiles_string, width=400, height=400):
        '''
        TODO: move to utility class
        :param smiles_string:
        '''
        return _render_smiles_to_base64_cached(smiles_string, width=width, height=height)
    
    def setExpValue(self, chemical, model, modelResults:ModelResults, neighborResultsTraining, neighborResultsPrediction):

        qsarSmiles = chemical["canonicalSmiles"]
                
        # it is possible that qsarSmiles will be same structure but have different string (i.e. not 100% canonical)
        # there are multiple instances where it didnt detect an experimental value because the smiles was written differently 
        #  TODO look up by inchiKey as well?
        
        training_lookup = getattr(model, "_training_property_by_id", None)
        if training_lookup and qsarSmiles in training_lookup:  # TMM why do we need both training_lookup and df_training?
            modelResults.experimentalValueUnitsModel = training_lookup[qsarSmiles]
            modelResults.experimentalValueSet = "Training"
        else:
            matching_row_training = model.df_training[model.df_training['ID'] == qsarSmiles]
            if not matching_row_training.empty:
                modelResults.experimentalValueUnitsModel = matching_row_training['Property'].values[0]
                modelResults.experimentalValueSet = "Training"

        prediction_lookup = getattr(model, "_prediction_property_by_id", None)
        if prediction_lookup and qsarSmiles in prediction_lookup:
            modelResults.experimentalValueUnitsModel = prediction_lookup[qsarSmiles]
            modelResults.experimentalValueSet = "Test"
        else:
            matching_row_test = model.df_prediction[model.df_prediction['ID'] == qsarSmiles]
            if not matching_row_test.empty:
                modelResults.experimentalValueUnitsModel = matching_row_test['Property'].values[0]
                modelResults.experimentalValueSet = "Test"
                
        if modelResults.experimentalValueSet is None:
            cid = chemical.get("cid")
            if isinstance(cid, str) and cid.strip() and cid != "N/A":
                for set_name, report in (("Training", neighborResultsTraining), ("Test", neighborResultsPrediction)):
                    neighbors = (report or {}).get("neighbors") or []
                    if neighbors and neighbors[0].get("cid") == cid and neighbors[0].get("exp") is not None:
                        modelResults.experimentalValueSet = set_name
                        modelResults.experimentalValueUnitsModel = neighbors[0]["exp"]
                        break
        
        # logging.info(f"experimentalValueSet={modelResults.experimentalValueSet}")        
        # logging.info(f"experimentalValueUnitsModel={ modelResults.experimentalValueUnitsModel}")

    def setExpPredValuesForADAnalogs(self, model, analogs):
        self._ensure_model_runtime_cache(model)
        return self.setExpPredValuesForNeighbors(
            model,
            getattr(model, "_preds_training_cv_by_id", None),
            analogs,
            getattr(model, "_dsstox_by_smiles", None),
        )

    def addDistances(self, analogs, distances):
        # print(len(analogs), len(distances))
        for index, analog in enumerate(analogs):  # these are just the qsarSmiles
            analog["distance"] = distances[index] 

    # def fixMissingNeighborDsstoxRecord(self, datasetName, qsarSmiles):
    #     cache_key = (datasetName, qsarSmiles)
    #
    #     with _MISSING_NEIGHBOR_DSS_TOX_LOCK:
    #         cached_record = _MISSING_NEIGHBOR_DSS_TOX_CACHE.get(cache_key)
    #     if cached_record is not None:
    #         return dict(cached_record)
    #
    #     row_as_dict = {"canonicalSmiles": qsarSmiles}
    #     mi = ModelInitializer()
    #
    #     if not model_cache.postgres_fallback_enabled():
    #         row_as_dict["name"] = qsarSmiles
    #         with _MISSING_NEIGHBOR_DSS_TOX_LOCK:
    #             _MISSING_NEIGHBOR_DSS_TOX_CACHE[cache_key] = dict(row_as_dict)
    #         return dict(row_as_dict)
    #
    #     try:
    #         session = getSession()
    #
    #         dtxcid = mi.getQsarDtxcid(qsarSmiles, datasetName, session)
    #
    #         if dtxcid:
    #             row_as_dict["cid"] = dtxcid
    #
    #             # TMM: already fixed the ones we could using RESOLVER_API
    #
    #             # if dtxcid in dict_missing_dsstox_records:
    #             #     rec = dict_missing_dsstox_records[dtxcid]
    #             #     row_as_dict["sid"] = rec["sid"]
    #             #     row_as_dict["name"] = rec["name"]
    #             #     row_as_dict["smiles"] = rec["smiles"]
    #             #     row_as_dict["casrn"] = rec["casrn"]
    #             # else:
    #             #     row_as_dict["name"] = dtxcid
    #
    #             row_as_dict["name"] = dtxcid
    #
    #         else:
    #             row_as_dict["name"] = qsarSmiles
    #
    #         session.close()
    #     except Exception as e:
    #         print(e)
    #
    #     with _MISSING_NEIGHBOR_DSS_TOX_LOCK:
    #         _MISSING_NEIGHBOR_DSS_TOX_CACHE[cache_key] = dict(row_as_dict)
    #
    #     return dict(row_as_dict)

    def setExpPredValuesForNeighbors(self, model:Model, pred_lookup, neighbors, dsstox_lookup):

        neighbors2 = []
                
        for neighbor in neighbors:  # these are just the qsarSmiles

            dsstox_row = dsstox_lookup.get(neighbor) if dsstox_lookup else None
            if dsstox_row is not None:
                row_as_dict = dict(dsstox_row)
            else:
                # logging.debug("Finding missing dsstox info for " + neighbor)  # only happens for 8 dtxcids
                # row_as_dict = self.fixMissingNeighborDsstoxRecord(model.datasetName, neighbor)
                # logging.debug(row_as_dict)
                print("Missing dsstox info for " + neighbor)  # only happens for 8 dtxcids
                row_as_dict={}

            prediction_row = pred_lookup.get(neighbor) if pred_lookup else None
            if prediction_row is not None:
                row_as_dict['exp'] = prediction_row.get('exp')
                row_as_dict['pred'] = prediction_row.get('pred')

            neighbors2.append(row_as_dict)

        return neighbors2

    def _build_neighbor_report(self, model: Model, neighbors, distances, pred_lookup, dsstox_lookup, units_model, set_name, title):
        enriched_neighbors = self.setExpPredValuesForNeighbors(model, pred_lookup, neighbors, dsstox_lookup)
        self.addDistances(enriched_neighbors, distances)

        df_neighbors = pd.DataFrame(enriched_neighbors)
                
        if set_name == "Training":
            tag = pc.TAG_TRAINING
        else:
            tag = pc.TAG_TEST
        
        
        
        if model.is_binary and getattr(model, "num_categories", None):
            # Multiclass-as-binary path (e.g., 3 classes)
            if model.num_categories == 3:
                stats_test = stats.calculate_ternary_statistics_sklearn(df_neighbors, tag)
        
                BA = stats_test[pc.BALANCED_ACCURACY + tag]
                REC0 = stats_test[pc.RECALL_CLASS_0 + tag]
                REC1 = stats_test[pc.RECALL_CLASS_1 + tag]
                REC2 = stats_test[pc.RECALL_CLASS_2 + tag]
        
                return {
                    "set": set_name,
                    "neighbors": enriched_neighbors,
                    "BA": BA,
                    "RECALL_CLASS_0": REC0,
                    "RECALL_CLASS_1": REC1,
                    "RECALL_CLASS_2": REC2,
                    "unitNeighbor": units_model,
                    "title": title
                }
        
        
        if model.is_binary:
            binary_cutoff = 0.5
            stats_test = stats.calculate_binary_statistics_sklearn(df_neighbors, binary_cutoff, tag)
            BA = stats_test[pc.BALANCED_ACCURACY + tag]
            SN = stats_test[pc.SENSITIVITY + tag]
            SP = stats_test[pc.SPECIFICITY + tag]

            return {"set": set_name, 
                    "neighbors":enriched_neighbors, 
                    "BA":BA, 
                    "SN":SN, 
                    "SP":SP, 
                    "unitNeighbor":units_model,
                    "title": title}

        else:
            mae_value = None

            try:
                stats_result = stats.calculate_continuous_statistics(df_neighbors, 0, tag)
                mae_value = stats_result.get(pc.MAE + tag)
            
            except Exception:
                mae_value = None
        
            return {
                "set": set_name,
                "neighbors": enriched_neighbors,
                "MAE": mae_value,
                "unitNeighbor": units_model,
                "title": title,
            }

    def addNeighborsFromSets_batch(self, model, df_test_chemicals, units_model):
        self._ensure_model_runtime_cache(model)

        ng = NeighborGetter()
        neighbors_test_all, distances_test_all = ng.find_neighbors_in_set(
            model=model,
            df_set=model.df_prediction,
            df_test_chemicals=df_test_chemicals,
            precomputed=getattr(model, "_neighbors_prediction_cache", None),
            return_all=True,
        )
        neighbors_training_all, distances_training_all = ng.find_neighbors_in_set(
            model=model,
            df_set=model.df_training,
            df_test_chemicals=df_test_chemicals,
            precomputed=getattr(model, "_neighbors_training_cache", None),
            return_all=True,
        )

        dsstox_lookup = getattr(model, "_dsstox_by_smiles", None)
        pred_training_lookup = getattr(model, "_preds_training_cv_by_id", None)
        pred_test_lookup = getattr(model, "_preds_test_by_id", None)

        neighbor_results_training = []
        neighbor_results_prediction = []

        for row_pos in range(len(df_test_chemicals.index)):
            neighbor_results_training.append(
                self._build_neighbor_report(
                    model,
                    neighbors_training_all[row_pos],
                    distances_training_all[row_pos],
                    pred_training_lookup,
                    dsstox_lookup,
                    units_model,
                    "Training",
                    "Nearest Neighbors from Training Set (Cross Validation Predictions)",
                )
            )
            neighbor_results_prediction.append(
                self._build_neighbor_report(
                    model,
                    neighbors_test_all[row_pos],
                    distances_test_all[row_pos],
                    pred_test_lookup,
                    dsstox_lookup,
                    units_model,
                    "Test",
                    "Nearest Neighbors from Test Set (External Predictions)",
                )
            )

        return neighbor_results_training, neighbor_results_prediction

    @timer
    def addNeighborsFromSets(self, model:Model, modelResults: ModelResults, df_test_chemicals):
        neighbor_results_training, neighbor_results_prediction = self.addNeighborsFromSets_batch(
            model,
            df_test_chemicals,
            modelResults.unitsModel,
        )
        return neighbor_results_training[0], neighbor_results_prediction[0]
        
    @timer
    def getFragmentAD(self, df_prediction, df_training, modelResults:ModelResults):

        start_column = "As [+5 valence, one double bond]"
        stop_column = "-N=S=O"
        df_new = df_prediction.loc[:, start_column:stop_column]
        columns_greater_than_one = df_new.iloc[0] > 0
        df_new = df_new.loc[:, columns_greater_than_one]
        common_columns = df_new.columns.intersection(df_training.columns)
        
        # # Calculate min and max for each common column in df_training
        min_values = (df_training[common_columns].apply(lambda col: col[col > 0].min()).fillna(0))        

        max_values = df_training[common_columns].max()
        
        results = {
            "test_chemical": df_new.loc[0, common_columns].to_dict(),
            "training_min": min_values.to_dict(),
            "training_max": max_values.to_dict()
        }
        
        outside_ad = False
        
        for col_name in results["test_chemical"].keys():
            test_value = int(results["test_chemical"][col_name])
            training_min = int(results["training_min"][col_name])    
            training_max = int(results["training_max"][col_name])

                    # Determine if the row should be highlighted
            if test_value < training_min or test_value > training_max:
                outside_ad = True
                        
        adResultsFrag = {}
        adResultsFrag["adMethod"] = {}
        adResultsFrag["adMethod"]["name"] = pc.TEST_FRAGMENTS
        adResultsFrag["adMethod"]["description"] = "Whether or not the fragment counts are within the range for chemicals in the training set"

        adResultsFrag["AD"] = not outside_ad
        adResultsFrag["fragmentTable"] = results     
        
        if outside_ad: 
            adResultsFrag["reasoning"] = "fragment counts were not within the training set range"
            adResultsFrag["conclusion"] = "Outside"
        else:
            adResultsFrag["reasoning"] = "fragment counts were within the training set range"
            adResultsFrag["conclusion"] = "Inside"
                
        modelResults.adEstimates.append(adResultsFrag)
    
    @timer
    def predict_model_smiles(self, model_id, smiles, generate_report=True, include_model_details=True):
        """
        Runs whole workflow: standardize, descriptors, prediction, applicability domain
        :param model_id:
        :param smiles:
        :param mwu:
        :return:
        """
        batch_result = self.predict_model_smiles_batch(
            model_id,
            [smiles],
            generate_report=generate_report,
            include_model_details=include_model_details,
        )
        if not batch_result:
            return f"Prediction failed for {smiles}", 500

        prediction = batch_result[0]
        if isinstance(prediction, dict) and "error" in prediction and prediction.get("modelResults") is None:
            error = prediction.get("error")
            if isinstance(error, str):
                return error, 400
            return str(error), 400

        return prediction, 200
    
    def addLinks(self, modelDetails, file_api=pc.URL_CTX_API, available_types=None):
        modelId = str(modelDetails.modelId)
    
        from util.web_utils import append_query
    
        if USE_TEMPORARY_MODEL_PLOTS:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            file_path_scatter = os.path.join(script_dir, "data/plots", f"scatter_plot_{modelId}.png")
            modelDetails.imgSrcPlotScatter = pathlib.Path(file_path_scatter).as_uri()
    
            file_path_histogram = os.path.join(script_dir, "data/plots", f"histogram_{modelId}.png")
            modelDetails.imgSrcPlotHistogram = pathlib.Path(file_path_histogram).as_uri()
    
        elif file_api:
            base = str(file_api)
    
            # ctx search endpoint (must be .../search/ before '?')
            if "chemical/property/model/file/search" in base:
                force_slash = True
                modelDetails.imgSrcPlotScatter = append_query(base, {"typeId": 3, "modelId": modelId}, force_trailing_slash=force_slash)
                modelDetails.imgSrcPlotHistogram = append_query(base, {"typeId": 4, "modelId": modelId}, force_trailing_slash=force_slash)
                modelDetails.urlQMRF = append_query(base, {"typeId": 1, "modelId": modelId}, force_trailing_slash=force_slash)
                modelDetails.urlExcelSummary = append_query(base, {"typeId": 2, "modelId": modelId}, force_trailing_slash=force_slash)
    
            # predictor models endpoint
            elif "api/predictor_models/model/file" in base:
                # This endpoint typically doesn’t require the trailing slash, but you can enforce if needed
                modelDetails.imgSrcPlotScatter = append_query(base, {"type_id": 3, "model_id": modelId})
                modelDetails.imgSrcPlotHistogram = append_query(base, {"type_id": 4, "model_id": modelId})
                modelDetails.urlQMRF = append_query(base, {"type_id": 1, "model_id": modelId})
                modelDetails.urlExcelSummary = append_query(base, {"type_id": 2, "model_id": modelId})
                from util.get_model_file import available_model_file_types
                available = available_types if available_types is not None else available_model_file_types(modelId)
                if available is not None:
                    for type_id, field in ((1, "urlQMRF"), (2, "urlExcelSummary"),
                                           (3, "imgSrcPlotScatter"), (4, "imgSrcPlotHistogram")):
                        if type_id not in available:
                            setattr(modelDetails, field, None)
    
            else:
                logging.error(f"Invalid file_api: {file_api}")
    
        else:
            # TODO: generate plots inline and embed as data URLs if no API is available
            pass

    def _refresh_model_file_links(self, payload, model_id, file_api):
        if not isinstance(payload, dict) or "api/predictor_models/model/file" not in str(file_api):
            return payload
        from util.get_model_file import available_model_file_types
        available = available_model_file_types(model_id)
        if available is None:
            return payload
        links = SimpleNamespace(modelId=model_id)
        self.addLinks(links, file_api, available_types=available)
        fields = ("urlQMRF", "urlExcelSummary", "imgSrcPlotScatter", "imgSrcPlotHistogram")
        return {**payload, **{field: getattr(links, field, payload.get(field)) for field in fields}}

    @timer
    def standardizeStructure(self, stdizer_api, smiles, model: Model):
                
        if model.omitSalts and "." in smiles:
            return f"{smiles}: model can't run mixtures", 400

        useFullStandardize = False
        try:
            chemicals, code = QsarSmilesAPI.call_qsar_ready_standardize_post(stdizer_api=stdizer_api, smiles=smiles, full=useFullStandardize,
                                                               workflow=model.qsarReadyRuleSet)
        except Exception as exc:
            logging.exception("Standardization request failed for %s", smiles)
            return f"{smiles}: standardization request failed: {exc}", 500
        logging.debug(chemicals)
        
        if code >= 400:
            return chemicals, code
                
        # logging.info(f"len(chemicals){len(chemicals)}")
                
        if len(chemicals) == 0:
            # logging.debug('Standardization failed')
            return f"{smiles} failed standardization" if smiles else 'No Structure', 400

        elif len(chemicals) > 1: # even if omitSalts = False it still shouldnt make prediction because the qsar ready smiles isnt a single component
            # e.g. CccCCCCO.COCOCOCOC can't run model predictions but Cl.CCC(=O)OC1(CCN(CC#CC2=CC=CC=C2)CC1)C1=CC=CC=C1 will give single component
            return f"{smiles}: chemical cannot be standardized to a single component", 400
        else:
            chemical = chemicals[0]
            qsarSmiles = chemical["canonicalSmiles"]
            if not qsarSmiles:
                logging.warning("Standardization returned empty canonicalSmiles for %s", smiles)
                return f"{smiles} failed standardization", 400
            logging.debug(f"qsarSmiles: {qsarSmiles}")
            return chemical, 200
        
    def standardizeStructure2(self, stdizer_api, smiles, qsarReadyRuleSet, omitSalts):
        useFullStandardize = False
        try:
            chemicals, code = QsarSmilesAPI.call_qsar_ready_standardize_post(stdizer_api=stdizer_api, smiles=smiles, full=useFullStandardize,
                                                               workflow=qsarReadyRuleSet)
        except Exception as exc:
            logging.exception("Standardization request failed for %s", smiles)
            return f"{smiles}: standardization request failed: {exc}", 500
        logging.debug(chemicals)

        if code >= 500:
            return smiles + ": could not generate QSAR Ready SMILES", code 
        if code == 400:
            return chemicals, code
                
        if len(chemicals) == 0:
            # logging.debug('Standardization failed')
            return f"{smiles} failed standardization" if smiles else 'No Structure', 400

        if len(chemicals) > 1 and omitSalts:
            # print('qsar smiles indicates mixture')
            return f"{smiles}: model can't run mixtures", 400

        chemical = chemicals[0]
        qsarSmiles = chemical["canonicalSmiles"]
        if not qsarSmiles:
            logging.warning("Standardization returned empty canonicalSmiles for %s", smiles)
            return f"{smiles} failed standardization", 400
        logging.debug(f"qsarSmiles: {qsarSmiles}")
        return chemical, 200

    def predictSetFromDB_SmilesFromExcel(self, model_id, excel_file_path, sheetName,smiles_column='Smiles'):
        """
        Runs whole workflow: standardize, descriptors, prediction, applicability domain using smiles in an excel file
        Stores results in tsv file in same folder as excel file
        Runs one at a time since standardizer and descriptors are slow if not cached in mongo (qsar predictions are fast- could aggregate dataframe to run at the end though)
        :param model_id:
        :param smiles:
        :param mwu:
        :return:
        """

        descriptorAPI = DescriptorsAPI()

        mi = ModelInitializer()

        # initialize model bytes and all details from db:
        model = mi.init_model(model_id)

        df = pd.read_excel(excel_file_path, sheet_name=sheetName)
        smiles_list = df[smiles_column].tolist()  # Extract the 'Smiles' column into a list

        directory = os.path.dirname(excel_file_path)

        # Create a text file path in the same directory
        text_file_path = os.path.join(directory, "output.txt")
        print(text_file_path)

        with open(text_file_path, 'w') as file:
            file.write("smiles\tqsarSmiles\tpred_value\tpred_AD\n")

            # for smiles, predOld in zip(smiles_list, pred_list):
            for smiles in smiles_list:
                chemical, code = self.standardizeStructure(STDIZER_API, smiles, model)

                qsarSmiles = chemical["canonicalSmiles"]

                if code != 200:
                    print(smiles, qsarSmiles)
                    file.write(smiles + "\terror smiles")
                    continue

                df_prediction, code = descriptorAPI.calculate_descriptors(DESCRIPTORS_API, qsarSmiles, model.descriptorService)
                if code != 200:
                    print(smiles, 'error descriptors')
                    file.write(smiles + "\terror descriptors")

                    continue

                import model_ws_utilities as mwu

                pred_results = json.loads(mwu.call_do_predictions_from_df(df_prediction, model))
                pred_value = pred_results[0]['pred']

                ad_results = self.determineApplicabilityDomain(model, model.applicabilityDomainName, df_prediction)
                pred_AD = ad_results["AD"]

                line = smiles + "\t" + qsarSmiles + "\t" + str(pred_value) + "\t" + str(pred_AD) + "\n"
                print(line)
                file.write(line)
                file.flush()

        return "OK", 200
    

    @timer
    def determineApplicabilityDomain(self, model: Model, applicabilityDomainName, df_prediction):
        """
        Calculate the applicability domain using the model's training set and the AD measure assigned to the model in the DB
        TODO make sure this works when a model doesnt have a set embedding object
        :param model:
        :param df_prediction:
        :return:
        """
        batch_results = self._determine_applicability_domain_batch(model, applicabilityDomainName, df_prediction)
        if batch_results:
            return batch_results[0]
        return {"AD": False, "adMethod": {"name": applicabilityDomainName}}


def _postprocess_prediction_chunk(args):
    (
        model_id,
        batch_prediction_df,
        prediction_chemicals,
        pred_values,
        report_model_details,
        generate_report,
        response_chemicals,
        standardized_chemicals_for_response,
    ) = args

    predictor = _get_postprocess_predictor()
    mi = ModelInitializer()
    model = mi.init_model(model_id)
    if model is None or hasattr(model, "modelId") is False:
        model_error = f"Invalid model_id: {model_id}"
        return [
            predictor._build_prediction_error_report(
                response_chemical,
                report_model_details,
                model_error,
                standardized_chemical=standardized_chemical,
            )
            for response_chemical, standardized_chemical in zip(
                response_chemicals,
                standardized_chemicals_for_response,
            )
        ]

    predictor._ensure_model_runtime_cache(model)
    pred_array = np.asarray(pred_values).reshape(-1)
    return predictor._build_reports_for_precomputed_predictions(
        model,
        batch_prediction_df,
        prediction_chemicals,
        pred_array,
        report_model_details,
        generate_report,
        response_chemicals=response_chemicals,
        standardized_chemicals_for_response=standardized_chemicals_for_response,
    )


def main():
    
    from dotenv import load_dotenv
    load_dotenv('personal.env')
    ######################################################################################################
    excel_file_path = r"C:\Users\TMARTI02\OneDrive - Environmental Protection Agency (EPA)\0 java\0 model_management\hibernate_qsar_model_building\data\reports\prediction reports upload\WebTEST2.1\HLC v1 modeling_RND_REPRESENTATIVE.xlsx"
    mp = ModelPredictor()
    mp.predictSetFromDB_SmilesFromExcel(1065, excel_file_path, 'Test set')
    ######################################################################################################


if __name__ == '__main__':
    main()
