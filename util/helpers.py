from db.model_cache import ModelArtifactCacheUnavailableError
import copy
import json
import logging
import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.util import Finalize
import threading

from API_Utilities import SearchAPI
from model_ws_db_utilities import ModelPredictor
from report_creator_dict import ReportCreator
from starlette.responses import HTMLResponse, JSONResponse

from model_service_common.config import get_env as _get_env
from model_service_common.sentry import capture_model_exception, flush_sentry, init_sentry, model_scope

from model_ws_db_utilities import getSession
from sqlalchemy.exc import SQLAlchemyError




RESOLVER_API = _get_env('resolver.url', 'RESOLVER_API', default='http://resolver-api:8600/api/resolver')

_PROCESS_PREDICTOR = None
_THREAD_LOCAL = threading.local()


def _coerce_json_safe(value):
    if isinstance(value, dict):
        return {
            str(key): _coerce_json_safe(item)
            for key, item in value.items()
            if key != "imageSrc"
        }

    if isinstance(value, list):
        return [_coerce_json_safe(item) for item in value]

    if isinstance(value, tuple):
        return [_coerce_json_safe(item) for item in value]

    if isinstance(value, set):
        return [_coerce_json_safe(item) for item in value]

    # Convert numpy/pandas scalar-like values without importing heavy dependencies here.
    item_method = getattr(value, "item", None)
    if callable(item_method):
        try:
            scalar_value = item_method()
        except Exception:
            scalar_value = None
        else:
            if scalar_value is not value:
                return _coerce_json_safe(scalar_value)

    tolist_method = getattr(value, "tolist", None)
    if callable(tolist_method):
        try:
            list_value = tolist_method()
        except Exception:
            list_value = None
        else:
            if list_value is not value:
                return _coerce_json_safe(list_value)

    # Make invalid JSON floats safe
    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


def _json_response(content, status_code=200):
    return JSONResponse(content=_coerce_json_safe(content), status_code=status_code)


def _to_obj(x):
    if isinstance(x, (dict, list)):
        return x
    if isinstance(x, (str, bytes, bytearray)):
        return json.loads(x)
    raise TypeError(f"Unsupported prediction type: {type(x)}")


def to_json_str(x):
    if isinstance(x, (dict, list)):
        return json.dumps(_coerce_json_safe(x))
    if isinstance(x, (bytes, bytearray)):
        return x.decode("utf-8")
    if isinstance(x, str):
        return x
    raise TypeError(f"Unsupported prediction type: {type(x)}")


def _to_obj_safe(x):
    try:
        return _coerce_json_safe(_to_obj(x))
    except Exception:
        try:
            return {"error": to_json_str(x)}
        except Exception:
            return {"error": str(x)}


def _strip_image_src(value):
    if not isinstance(value, dict):
        return value

    return _coerce_json_safe(value)


def _build_chemical_identifiers(value=None, fallback=""):
    if isinstance(value, dict):
        fallback_smiles = ""
        if isinstance(fallback, str) and fallback.strip():
            fallback_smiles = fallback.strip()
        return _coerce_json_safe(
            ModelPredictor._ensure_chemical_inchi_key(
                _strip_image_src(value),
                fallback_smiles=fallback_smiles,
            )
        )

    text_value = ""
    if isinstance(value, str) and value.strip():
        text_value = value.strip()
    elif isinstance(fallback, str) and fallback.strip():
        text_value = fallback.strip()

    if not text_value:
        return {}

    chemical_identifiers = {"chemId": text_value}
    if isinstance(value, str) and value.strip():
        chemical_identifiers["smiles"] = text_value
    elif isinstance(fallback, str) and fallback.strip():
        chemical_identifiers["smiles"] = fallback.strip()

    chemical_identifiers = ModelPredictor._ensure_chemical_inchi_key(
        chemical_identifiers,
        fallback_smiles=chemical_identifiers.get("smiles"),
    )

    return chemical_identifiers


def build_error_response(chemical_identifier, code, message, details=None, standardized_chemical=None):
    error = {"code": code, "message": message}
    if details is not None:
        error["details"] = _coerce_json_safe(details)

    payload = {
        "chemicalIdentifiers": _build_chemical_identifiers(chemical_identifier),
        "modelResults": None,
        "error": error,
    }
    if isinstance(standardized_chemical, dict):
        payload["standardizedChemical"] = _build_chemical_identifiers(standardized_chemical)

    return _coerce_json_safe(payload)


def build_batch_error_response(code, message, details=None, model_details=None, predictions=None):
    error = {"code": code, "message": message}
    if details is not None:
        error["details"] = _coerce_json_safe(details)

    payload = {
        "modelDetails": _coerce_json_safe(model_details),
        "results": _format_predictions_for_response(_coerce_json_safe(predictions or [])),
        "error": error,
    }
    return _coerce_json_safe(payload)


def _extract_chemical_identifier(payload, fallback=""):
    if isinstance(payload, str):
        return payload

    if not isinstance(payload, dict):
        return fallback or ""

    chemical = payload.get("chemicalIdentifiers")
    if isinstance(chemical, str):
        return chemical

    if isinstance(chemical, dict):
        for key in ("chemId", "smiles", "canonicalSmiles", "cid", "sid", "name"):
            value = chemical.get(key)
            if isinstance(value, str) and value:
                return value

    for key in ("smiles", "identifier", "chemicalIdentifiers"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value

    return fallback or ""


def normalize_error_payload(payload, chemical_identifier=""):
    obj = _to_obj_safe(payload)

    if isinstance(obj, dict):
        if isinstance(obj.get("error"), dict) and obj.get("modelResults") is None and "chemicalIdentifiers" in obj:
            obj["chemicalIdentifiers"] = _build_chemical_identifiers(
                obj.get("chemicalIdentifiers"),
                _extract_chemical_identifier(obj, chemical_identifier),
            )
            if isinstance(obj.get("standardizedChemical"), dict):
                obj["standardizedChemical"] = _build_chemical_identifiers(obj.get("standardizedChemical"))
            return _coerce_json_safe(obj)

        if "error" in obj:
            details = obj["error"] if not isinstance(obj["error"], str) else None
            message = obj["error"] if isinstance(obj["error"], str) else "Prediction request failed"
            return _coerce_json_safe(build_error_response(
                obj.get("chemicalIdentifiers") or _extract_chemical_identifier(obj, chemical_identifier),
                "prediction_error",
                message,
                details,
                standardized_chemical=obj.get("standardizedChemical"),
            ))

        model_results = obj.get("modelResults")
        if isinstance(model_results, dict) and model_results.get("predictionError"):
            prediction_error = model_results.get("predictionError")
            details = prediction_error if not isinstance(prediction_error, str) else None
            message = prediction_error if isinstance(prediction_error, str) else "Prediction request failed"
            return _coerce_json_safe(build_error_response(
                obj.get("chemicalIdentifiers") or _extract_chemical_identifier(obj, chemical_identifier),
                "prediction_error",
                message,
                details,
                standardized_chemical=obj.get("standardizedChemical"),
            ))

    return _coerce_json_safe(obj)


def _strip_common_model_details(predictions):
    common_model_details = None
    common_model_details_set = False
    stripped_predictions = []
    mismatched_model_details = False

    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue

        model_details = prediction.get("modelDetails")
        if model_details is None:
            continue

        if not common_model_details_set:
            common_model_details = model_details
            common_model_details_set = True
            continue

        if model_details != common_model_details:
            mismatched_model_details = True

    for prediction in predictions:
        if isinstance(prediction, dict):
            prediction_copy = dict(prediction)
            prediction_copy.pop("modelDetails", None)
            stripped_predictions.append(prediction_copy)
        else:
            stripped_predictions.append(prediction)

    if mismatched_model_details:
        logging.warning(
            "Batch predictions returned different modelDetails values; using the first non-null modelDetails at the top level"
        )

    return common_model_details, stripped_predictions


def _strip_top_level_model_details(prediction):
    if isinstance(prediction, dict):
        prediction_copy = dict(prediction)
        prediction_copy.pop("modelDetails", None)
        return prediction_copy
    return prediction


def _format_prediction_for_response(prediction):
    if not isinstance(prediction, dict):
        return prediction

    formatted_prediction = {}
    for key, value in prediction.items():
        if key == "chemicalIdentifiers":
            formatted_prediction["chemical"] = _strip_image_src(value)
        elif key in {"chemical", "standardizedChemical"}:
            formatted_prediction[key] = _strip_image_src(value)
        elif key == "modelResults":
            formatted_prediction["result"] = value
        else:
            formatted_prediction[key] = value

    return formatted_prediction


def _format_predictions_for_response(predictions):
    return [_format_prediction_for_response(prediction) for prediction in predictions]


def build_predictdb_post_payload(predictions, error=None, model_details=None):
    normalized_predictions = [_coerce_json_safe(_to_obj_safe(prediction)) for prediction in predictions]
    if model_details is None:
        model_details, stripped_predictions = _strip_common_model_details(normalized_predictions)
    else:
        stripped_predictions = [_strip_top_level_model_details(prediction) for prediction in normalized_predictions]

    payload = {
        "modelDetails": _coerce_json_safe(model_details),
        "results": _format_predictions_for_response(stripped_predictions),
    }
    if error is not None:
        payload["error"] = _coerce_json_safe(error)
    return _coerce_json_safe(payload)


def build_predictdb_single_payload(prediction):
    normalized_prediction = _coerce_json_safe(_to_obj_safe(prediction))

    if not isinstance(normalized_prediction, dict):
        return normalized_prediction

    # Keep the existing error payload contract for single prediction failures.
    if normalized_prediction.get("error") is not None and normalized_prediction.get("modelResults") is None:
        return normalized_prediction

    model_details = normalized_prediction.get("modelDetails")
    stripped_prediction = _strip_top_level_model_details(normalized_prediction)

    return _coerce_json_safe({
        "modelDetails": _coerce_json_safe(model_details),
        "result": _format_prediction_for_response(stripped_prediction),
    })


def _parse_predictdb_post_input(body):
    if not isinstance(body, dict):
        return None, None, build_batch_error_response("bad_request", "Request body must be a JSON object")

    model_id = body.get("model_id")
    if model_id is None:
        return None, None, build_batch_error_response("bad_request", "'model_id' is required")

    if "chemicals" in body:
        chemicals = body.get("chemicals")
        if not isinstance(chemicals, list):
            return None, None, build_batch_error_response(
                "bad_request",
                "'chemicals' must be an array",
            )

        smiles_list = []
        request_ids = []

        for idx, chemical in enumerate(chemicals):
            if not isinstance(chemical, dict):
                return None, None, build_batch_error_response(
                    "bad_request",
                    f"Each 'chemicals' item must be an object; invalid item at index {idx}",
                )

            if "id" not in chemical:
                return None, None, build_batch_error_response(
                    "bad_request",
                    f"Each 'chemicals' item must include 'id'; missing at index {idx}",
                )

            smiles = chemical.get("smiles")
            if not isinstance(smiles, str):
                return None, None, build_batch_error_response(
                    "bad_request",
                    f"Each 'chemicals' item must include string 'smiles'; invalid item at index {idx}",
                )

            smiles_list.append(smiles)
            request_ids.append(_coerce_json_safe(chemical.get("id")))

        return (model_id, smiles_list, request_ids), None, None

    smiles_list = body.get("smiles")
    if not isinstance(smiles_list, list):
        return None, None, build_batch_error_response(
            "bad_request",
            "Either 'smiles' must be an array or 'chemicals' must be an array of objects",
        )

    if any(not isinstance(s, str) for s in smiles_list):
        return None, None, build_batch_error_response(
            "bad_request",
            "All 'smiles' items must be strings",
        )

    return (model_id, smiles_list, [None] * len(smiles_list)), None, None


def _attach_request_id_to_prediction(prediction, request_id):
    normalized_prediction = _coerce_json_safe(_to_obj_safe(prediction))
    if request_id is None or not isinstance(normalized_prediction, dict):
        return normalized_prediction

    prediction_copy = copy.deepcopy(normalized_prediction)
    chemical_identifiers = prediction_copy.get("chemicalIdentifiers")
    if not isinstance(chemical_identifiers, dict):
        chemical_identifiers = _build_chemical_identifiers(
            chemical_identifiers,
            _extract_chemical_identifier(prediction_copy),
        )
    else:
        chemical_identifiers = copy.deepcopy(chemical_identifiers)

    chemical_identifiers["id"] = request_id
    prediction_copy["chemicalIdentifiers"] = chemical_identifiers
    return prediction_copy


def _error_status_code(payload, default=400):
    if not isinstance(payload, dict):
        return 200

    if payload.get("modelResults") is not None or payload.get("error") is None:
        return 200

    error_code = ((payload.get("error") or {}).get("code") or "").lower()
    if error_code == "bad_request":
        return 400
    if error_code == "not_found":
        return 404
    if error_code in {"resolver_error", "internal_error"}:
        return 500
    return default


def init_process_predictor():
    global _PROCESS_PREDICTOR
    init_sentry("predictor_models")
    Finalize(None, flush_sentry, exitpriority=0)
    _PROCESS_PREDICTOR = ModelPredictor()


def _get_request_predictor():
    predictor = getattr(_THREAD_LOCAL, "predictor", None)
    if predictor is None:
        predictor = ModelPredictor()
        _THREAD_LOCAL.predictor = predictor
    return predictor


def predict_smiles_in_process(args):
    if len(args) == 3:
        model_id, current_smiles, include_model_details = args
    else:
        model_id, current_smiles = args
        include_model_details = True

    predictor = _PROCESS_PREDICTOR
    if predictor is None:
        init_process_predictor()
        predictor = _PROCESS_PREDICTOR
    if predictor is None:
        return build_error_response(current_smiles, "prediction_error", "Failed to initialize process predictor")

    with model_scope(model_id):
        try:
            pred = predictor.predictFromDB(model_id, current_smiles, include_model_details=include_model_details)
            return normalize_error_payload(pred, current_smiles)
        except ModelArtifactCacheUnavailableError:
            raise
        except Exception as exc:
            logging.exception("Unhandled exception in process prediction for %s", current_smiles)
            return build_error_response(current_smiles, "internal_error", "Unhandled prediction error", str(exc))


def dedupe_smiles_preserve_order(smiles_list):
    unique_smiles = []
    index_map = {}
    for idx, smiles in enumerate(smiles_list):
        if smiles not in index_map:
            unique_smiles.append(smiles)
            index_map[smiles] = [idx]
        else:
            index_map[smiles].append(idx)
    return unique_smiles, index_map


def collect_model_details_for_metadata(model_ids, smiles=None):
    predictor = _get_request_predictor()
    model_details_array = []

    for model_id in model_ids:
        try:
            model_details, model_details_error = predictor.get_model_details_dict_for_model_id(model_id)
        except Exception:
            with model_scope(model_id):
                logging.exception("Failed to load modelDetails for metadata model_id=%s", model_id)
            continue

        if model_details_error:
            logging.warning(
                "Failed to load modelDetails for metadata model_id=%s: %s",
                model_id,
                model_details_error,
            )
            continue

        if model_details is not None:
            model_details_array.append(_coerce_json_safe(model_details))

    return model_details_array


def make_predictdb_post_response(body):
    parsed_request, _, error_payload = _parse_predictdb_post_input(body)
    if error_payload is not None:
        return _json_response(error_payload, status_code=400)

    model_id, smiles_list, request_ids = parsed_request

    if not smiles_list:
        return _json_response(build_predictdb_post_payload([]))

    unique_smiles, index_map = dedupe_smiles_preserve_order(smiles_list)
    batch_mode = os.getenv("PREDICT_BATCH_MODE", "thread").strip().lower()
    predictor = _get_request_predictor()
    batch_model_details = None

    if batch_mode == "process":
        try:
            max_workers = int(os.getenv("PREDICT_BATCH_WORKERS", os.cpu_count() or 1))
            max_workers = max(1, min(max_workers, len(unique_smiles)))
            with ProcessPoolExecutor(max_workers=max_workers, initializer=init_process_predictor) as executor:
                unique_results = list(executor.map(predict_smiles_in_process, ((model_id, s, False) for s in unique_smiles)))
        except ModelArtifactCacheUnavailableError as exc:
            capture_model_exception(exc, model=model_id)
            return JSONResponse(build_batch_error_response("model_storage_unavailable", "Model storage is temporarily unavailable"), status_code=503)
        except Exception as exc:
            logging.exception("Unhandled exception in batch process pool")
            return _json_response(
                build_batch_error_response(
                    "internal_error",
                    "Unhandled batch prediction error",
                    str(exc),
                ),
                status_code=500,
            )
    else:
        try:
            raw_results = predictor.predictFromDB(model_id, unique_smiles, include_model_details=False)
            if not isinstance(raw_results, list):
                raise TypeError(f"Batch prediction returned {type(raw_results)} instead of list")
            if len(raw_results) != len(unique_smiles):
                raise ValueError(
                    f"Batch prediction returned {len(raw_results)} results for {len(unique_smiles)} SMILES"
                )
            unique_results = [normalize_error_payload(pred, smi) for smi, pred in zip(unique_smiles, raw_results)]
        except ModelArtifactCacheUnavailableError as exc:
            capture_model_exception(exc, model=model_id)
            return JSONResponse(build_batch_error_response("model_storage_unavailable", "Model storage is temporarily unavailable"), status_code=503)
        except Exception as exc:
            logging.exception("Unhandled exception in batch prediction")
            return _json_response(
                build_batch_error_response(
                    "internal_error",
                    "Unhandled batch prediction error",
                    str(exc),
                ),
                status_code=500,
            )

    batch_status_code = 200
    try:
        batch_model_details, model_details_error = predictor.get_model_details_dict_for_model_id(model_id)
        if model_details_error:
            # Missing models invalidate the whole request. Chemical failures on
            # an existing model remain ordinary per-item results (HTTP 200).
            batch_status_code = 400
            logging.warning(
                "Failed to prefetch batch modelDetails for model_id=%s: %s",
                model_id,
                model_details_error,
            )
    except Exception:
        logging.exception("Failed to prefetch batch modelDetails for model_id=%s", model_id)
        batch_model_details = None

    model_results = [None] * len(smiles_list)
    for smiles, prediction in zip(unique_smiles, unique_results):
        for idx in index_map[smiles]:
            model_results[idx] = _attach_request_id_to_prediction(prediction, request_ids[idx])

    return _json_response(
        build_predictdb_post_payload(model_results, model_details=batch_model_details),
        status_code=batch_status_code,
    )


def make_predictdb_response(model_id, smiles=None, identifier=None, report_format="json"):
    if smiles and identifier:
        return _json_response(
            build_error_response(smiles, "bad_request", f"Both SMILES '{smiles}' and identifier {identifier} are provided"),
            status_code=400,
        )

    if identifier:
        try:
            chemicals, code = SearchAPI.call_resolver_get(RESOLVER_API, identifier)
        except Exception as exc:
            logging.exception("Resolver lookup failed for identifier=%s", identifier)
            return _json_response(
                build_error_response(identifier, "resolver_error", "Resolver lookup failed", str(exc)),
                status_code=500,
            )

        if code != 200 or not chemicals:
            return _json_response(
                build_error_response(identifier, "not_found", f"Could not find {identifier}"),
                status_code=404,
            )
        smiles = (chemicals[0].get("chemical") or {}).get("smiles")

    if not smiles:
        if not identifier:
            return _json_response(
                build_error_response("", "bad_request", "Either 'smiles' or 'identifier' is required"),
                status_code=400,
            )

        return _json_response(
            build_error_response(identifier, "not_found", f"Could not find {identifier}"),
            status_code=404,
        )

    predictor = _get_request_predictor()
    try:
        pred = predictor.predictFromDB(model_id, smiles)
    except ModelArtifactCacheUnavailableError as exc:
        capture_model_exception(exc, model=model_id)
        return JSONResponse(build_error_response(smiles, "model_storage_unavailable", "Model storage is temporarily unavailable"), status_code=503)
    except Exception as exc:
        logging.exception("Unhandled exception in single prediction for %s", smiles)
        return _json_response(
            build_error_response(smiles, "internal_error", "Unhandled prediction error", str(exc)),
            status_code=500,
        )

    report_format = (report_format or "json").lower()
    if report_format not in ("json", "html"):
        report_format = "json"

    normalized_pred = normalize_error_payload(pred, smiles)

    if report_format == "html":
        if isinstance(normalized_pred, dict) and normalized_pred.get("error") is not None and normalized_pred.get("modelResults") is None:
            return _json_response(normalized_pred, status_code=_error_status_code(normalized_pred))
        report_creator = ReportCreator()
        model_results_html = report_creator.create_html_report_from_json(to_json_str(normalized_pred))
        return HTMLResponse(content=model_results_html)

    single_payload = build_predictdb_single_payload(normalized_pred)

    return _json_response(single_payload, status_code=_error_status_code(normalized_pred))


def make_experimental_db_response(identifier, report_format="json", dataset_name=None):
    if not identifier:
        return _json_response(
            build_error_response("", "bad_request", "'identifier' is required"),
            status_code=400,
        )

    try:
        chemicals, code = SearchAPI.call_resolver_get(RESOLVER_API, identifier)
    except Exception as exc:
        logging.exception("Resolver lookup failed for identifier=%s", identifier)
        # TODO what happends if dtxcid isnt in resolver?
        return _json_response(
            build_error_response(identifier, "resolver_error", "Resolver lookup failed", str(exc)),
            status_code=500,
        )

    if code != 200 or not chemicals or len(chemicals)==0:
        return _json_response(
            build_error_response(identifier, "not_found", f"Could not find {identifier}"),
            status_code=404,
        )


    
    session = getSession()

    chemical=chemicals[0].get("chemical")   
    cid = chemical.get("cid")
    
    # print("cid",cid)
    
    
    if not cid:
        return _json_response(
            build_error_response(identifier, "not_found", f"Could not find experimental data for {identifier}"),
            status_code=404,
        )

    from db.project_data_store import get_project_repository, ProjectDataUnavailableError
    try:
        from util.exp_prop import fetch_property_values_grouped_by_chemical, write_results_to_html
        repository = get_project_repository()
        if repository is not None:
            try:
                data = fetch_property_values_grouped_by_chemical(repository, [cid], dataset_name)
            finally:
                if hasattr(repository, "close"):
                    repository.close()
        else:
            # PostgreSQL is an explicit compatibility/export backend.
            try:
                session = getSession()
                try:
                    data = fetch_property_values_grouped_by_chemical(session, [cid], dataset_name)
                finally:
                    session.close()
            except SQLAlchemyError as exc:
                raise ProjectDataUnavailableError("Experimental data storage is unavailable") from exc
    except (ImportError, ProjectDataUnavailableError):
        logging.exception("Experimental data storage is unavailable")
        return _json_response(
            build_error_response(identifier, "experimental_storage_unavailable", "Experimental data storage is temporarily unavailable"),
            status_code=503,
        )

    report_format = (report_format or "json").lower()
    if report_format not in ("json", "html"):
        report_format = "json"

    if report_format == "html":
        html = write_results_to_html(data, write_to_file=False, dataset_name=dataset_name, chemical=chemical)
        return HTMLResponse(content=html)

    return _json_response(data, status_code=200)
    
    
    
    omit_by_dtxcid_dpc = dataset_name is None # sometimes the datapoint contributers will be different chemical with the same qsar smiles (e.g. a salt of the parent)
    data = fetch_property_values_grouped_by_chemical(session, [cid], dataset_name, omit_by_dtxcid_dpc)
    
    if cid in data:
        data[cid]["chemical"]=chemical
    
    
    # print(json.dumps(data, indent=4))
    # print(json.dumps(chemical, indent=4))
    # print(json.dumps(chemicals, indent=4))



    report_format = (report_format or "json").lower()
    if report_format not in ("json", "html"):
        report_format = "json"

    if report_format == "html":
        html = write_results_to_html(data, write_to_file=False, dataset_name=dataset_name, chemical=chemical)
        return HTMLResponse(content=html)

    return _json_response(data, status_code=200)
