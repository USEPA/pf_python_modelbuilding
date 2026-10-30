"""Add report fields from stored data without calling models or external services.

Cache storage/versioning belongs to the caller. These helpers return independent
copies, retain known values, and report whether any public data actually changed.
"""

import copy
import math
from collections.abc import Mapping
from numbers import Number


REPORT_ENRICHMENT_VERSION = 1
_UNAVAILABLE = object()
_RECALLS = ("RECALL_CLASS_0", "RECALL_CLASS_1", "RECALL_CLASS_2")


def _scalar(value):
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (TypeError, ValueError):
            pass
    return value


def _missing(value):
    value = _scalar(value)
    if value is None:
        return True
    if isinstance(value, Number):
        try:
            return not math.isfinite(value)
        except (TypeError, ValueError, OverflowError):
            return True
    return False


def _fill(target, key, value):
    if value is _UNAVAILABLE:
        return False
    if key in target and not _missing(target[key]):
        return False
    if key in target and target[key] is None and value is None:
        return False
    target[key] = copy.deepcopy(value)
    return True


def _mapping(target, key):
    if key not in target or _missing(target[key]):
        target[key] = {}
        return target[key], True
    return (target[key], False) if isinstance(target[key], dict) else (None, False)


def _number(value, allow_string=False):
    value = _scalar(value)
    if not isinstance(value, Number) and not (allow_string and isinstance(value, str)):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _count(value):
    numeric = _number(value)
    if numeric is None or numeric < 0 or not numeric.is_integer():
        return _UNAVAILABLE
    return int(numeric)


def _model_count(model, attribute, frame_attribute):
    value = _count(getattr(model, attribute, None))
    if value is not _UNAVAILABLE:
        return value
    frame = getattr(model, frame_attribute, None)
    if frame is not None:
        try:
            return len(frame)
        except TypeError:
            pass
    return _UNAVAILABLE


def _category_count(payload, model):
    for value in (payload.get("numCategories"), payload.get("num_categories"),
                  getattr(model, "num_categories", None)):
        count = _count(value)
        if count is not _UNAVAILABLE and count >= 2:
            return count
    estimator = getattr(model, "model_obj", None)
    try:
        classes = getattr(estimator, "classes_", None)
        if classes is not None and len(classes) >= 2:
            return len(classes)
    except (AttributeError, TypeError, ValueError):
        pass
    frame = getattr(model, "df_training", None)
    try:
        columns = list(frame.columns)
        labels = frame["Property" if "Property" in columns else columns[1]]
        observed = {_number(value, allow_string=True) for value in labels}
        observed.discard(None)
        if len(observed) >= 2:
            return len(observed)
    except (AttributeError, IndexError, KeyError, TypeError):
        pass
    return _UNAVAILABLE


def _kind(payload):
    is_binary = _scalar(payload.get("propertyIsBinary"))
    if is_binary is False:
        return 0
    if is_binary is not True:
        return None
    categories = payload.get("numCategories", payload.get("num_categories"))
    if _missing(categories):
        # The legacy flag also represents three-class models. A neighbor subset
        # can omit classes, so only model metadata can disambiguate the type.
        return None
    count = _count(categories)
    return count if count in (2, 3) else None


def _records(frame):
    if isinstance(frame, (list, tuple)):
        return [row for row in frame if isinstance(row, Mapping)]
    if frame is None:
        return None
    to_dict = getattr(frame, "to_dict", None)
    if callable(to_dict):
        try:
            rows = to_dict(orient="records")
            return [row for row in rows if isinstance(row, Mapping)]
        except (TypeError, ValueError):
            return None
    return None


def _metrics(rows, kind):
    if kind not in (0, 2, 3):
        return {}
    pairs = []
    for row in rows:
        observed = _number(row.get("exp"), allow_string=True)
        predicted = _number(row.get("pred"), allow_string=True)
        if observed is None or predicted is None:
            continue
        if kind:
            if observed not in range(kind):
                continue
            if kind == 2:
                if not 0 <= predicted <= 1:
                    continue
                predicted = int(predicted >= 0.5)
            elif predicted not in range(kind):
                continue
        pairs.append((observed, predicted))
    if not kind:
        result = {"MAE": None, "RMSE": None, "R2": None}
        if pairs:
            try:
                size = len(pairs)
                result["MAE"] = sum(abs(a - b) for a, b in pairs) / size
                result["RMSE"] = math.sqrt(sum((a - b) ** 2 for a, b in pairs) / size)
                mean_a = sum(a for a, _ in pairs) / size
                mean_b = sum(b for _, b in pairs) / size
                variance_a = sum((a - mean_a) ** 2 for a, _ in pairs)
                variance_b = sum((b - mean_b) ** 2 for _, b in pairs)
                if variance_a and variance_b:
                    covariance = sum((a - mean_a) * (b - mean_b) for a, b in pairs)
                    result["R2"] = covariance ** 2 / (variance_a * variance_b)
            except (ArithmeticError, ValueError):
                pass
            result = {key: None if _missing(value) else value for key, value in result.items()}
        return result
    recalls = []
    for category in range(kind):
        subset = [predicted for observed, predicted in pairs if observed == category]
        recalls.append(sum(predicted == category for predicted in subset) / len(subset) if subset else None)
    result = {
        "A": sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
        "BA": sum(recalls) / kind if all(value is not None for value in recalls) else None,
    }
    if kind == 2:
        result.update(SN=recalls[1], SP=recalls[0])
    else:
        result.update(zip(_RECALLS, recalls))
    return result


def _statistic(statistics, candidates):
    for source in statistics:
        for candidate in candidates:
            value = source.get(candidate, _UNAVAILABLE)
            if value is not _UNAVAILABLE and _number(value, allow_string=True) is not None:
                return _number(value, allow_string=True) if isinstance(value, str) else _scalar(value)
    return _UNAVAILABLE


def _metric_names(kind):
    if kind == 0:
        return ("R2", "RMSE", "MAE")
    if kind == 2:
        return ("A", "BA", "SN", "SP")
    if kind == 3:
        return ("A", "BA") + _RECALLS
    return ()


def _candidates(metric, tag):
    if metric == "A":
        return ("Concordance" + tag, "A" + tag) + (("Concordance_CV", "A_CV") if tag == "_CV_Training" else ())
    if metric == "R2":
        return ("PearsonRSQ" + tag, "R2" + tag) + (("PearsonRSQ_CV", "R2_CV") if tag == "_CV_Training" else ())
    if tag == "_CV_Training":
        return (metric + tag, metric + "_CV", metric + "_CV_Train")
    return (metric + tag,)


def _regression_coefficients_apply(payload):
    method = payload.get("modelMethod")
    return isinstance(method, str) and (
        method.lower() in ("reg", "las", "gcm")
        or any(value in method.lower() for value in ("reg_", "las_", "gcm_"))
    )


def model_details_have_core_metadata(payload):
    """Whether model type/counts are known, independently of undefined metrics.

    A partial model snapshot may exist before these attributes are available.
    Callers must retain a retryable envelope for such payloads rather than stamp
    them as fully processed and prevent later enrichment from complete sources.
    """
    if not isinstance(payload, Mapping):
        return False
    is_binary = _scalar(payload.get("propertyIsBinary"))
    if is_binary is not True and is_binary is not False:
        return False
    performance = payload.get("performance")
    if not isinstance(performance, Mapping):
        return False
    for set_name in ("train", "fiveFoldICV", "external"):
        block = performance.get(set_name)
        if not isinstance(block, Mapping) or _count(block.get("N")) is _UNAVAILABLE:
            return False
    if is_binary:
        categories = _count(payload.get("numCategories"))
        if categories is _UNAVAILABLE or categories < 2:
            return False
    return True


def model_details_need_enrichment(payload):
    """Check the report additions, not arbitrary fields in legacy metadata."""
    if not isinstance(payload, Mapping):
        return False
    if not model_details_have_core_metadata(payload):
        return True
    performance = payload["performance"]
    kind = _kind(payload)
    for set_name in ("train", "fiveFoldICV", "external"):
        if any(_missing(performance[set_name].get(metric)) for metric in _metric_names(kind)):
            return True
    if _regression_coefficients_apply(payload) and _missing(payload.get("modelCoefficients")):
        return True
    return False


def enrich_model_details(payload, model=None):
    """Fill report metadata from serialized attributes/statistics, never inference."""
    enriched = copy.deepcopy(payload)
    if not isinstance(enriched, dict):
        return enriched, False
    changed = False
    if model is not None:
        attributes = {
            "modelId": "modelId", "modelName": "modelName", "modelSource": "modelSource",
            "modelSourceName": "modelSource", "modelMethod": "modelMethod",
            "modelMethodDescription": "modelMethodDescription",
            "modelMethodDescriptionURL": "modelMethodDescriptionURL",
            "propertyName": "propertyName", "propertyDescription": "propertyDescription",
            "propertyIsBinary": "is_binary", "datasetName": "datasetName",
            "unitsModel": "unitsModel", "unitsDisplay": "unitsDisplay",
            "descriptorService": "descriptorService", "embedding": "embedding",
            "applicabilityDomainName": "applicabilityDomainName",
            "applicabilityDomainDescription": "applicabilityDomainDescription",
            "qsarReadyRuleSet": "qsarReadyRuleSet",
        }
        for key, attribute in attributes.items():
            value = getattr(model, attribute, _UNAVAILABLE)
            if value is not _UNAVAILABLE and not _missing(value):
                changed |= _fill(enriched, key, _scalar(value))
    if _scalar(enriched.get("propertyIsBinary")) is True:
        changed |= _fill(enriched, "numCategories", _category_count(enriched, model))
    if _regression_coefficients_apply(enriched):
        coefficients = getattr(model, "_regression_coefficients", _UNAVAILABLE)
        if coefficients is not _UNAVAILABLE and not _missing(coefficients):
            changed |= _fill(enriched, "modelCoefficients", coefficients)
    performance, added = _mapping(enriched, "performance")
    changed |= added
    if performance is None:
        return enriched, changed
    kind = _kind(enriched)
    statistics = [source for source in (
        getattr(model, "modelStatistics", None), enriched.get("modelStatistics")
    ) if isinstance(source, Mapping)]
    counts = {
        "train": _model_count(model, "num_training", "df_training"),
        "fiveFoldICV": _model_count(model, "num_training", "df_training"),
        "external": _model_count(model, "num_prediction", "df_prediction"),
    }
    for set_name, tag, frame_attribute in (
        ("train", "_Training", None),
        ("fiveFoldICV", "_CV_Training", "df_preds_training_cv"),
        ("external", "_Test", "df_preds_test"),
    ):
        block, added = _mapping(performance, set_name)
        changed |= added
        if block is None:
            continue
        changed |= _fill(block, "N", counts[set_name])
        rows = _records(getattr(model, frame_attribute, None)) if frame_attribute else None
        derived = _metrics(rows, kind) if rows is not None else {}
        for metric in _metric_names(kind):
            value = _statistic(statistics, _candidates(metric, tag))
            if value is _UNAVAILABLE:
                value = derived.get(metric, _UNAVAILABLE)
            changed |= _fill(block, metric, value)
    ad_block, added = _mapping(performance, "externalAD")
    changed |= added
    if ad_block is not None:
        mappings = {"Fraction_inside_AD": ("Coverage_Test",)}
        if kind in (2, 3):
            mappings.update({"BA_inside_AD": ("BA_Test_inside_AD",), "BA_outside_AD": ("BA_Test_outside_AD",)})
        elif kind == 0:
            mappings.update({"MAE_inside_AD": ("MAE_Test_inside_AD",), "MAE_outside_AD": ("MAE_Test_outside_AD",)})
        for metric, candidates in mappings.items():
            changed |= _fill(ad_block, metric, _statistic(statistics, candidates))
    return enriched, changed


def enrich_prediction_report(payload, model_details):
    """Add neighbor statistics from the cached observations and predictions."""
    enriched = copy.deepcopy(payload)
    if not isinstance(enriched, dict):
        return enriched, False
    details = model_details if isinstance(model_details, Mapping) else enriched.get("modelDetails")
    if not isinstance(details, Mapping):
        return enriched, False
    kind = _kind(details)
    changed = False
    for name in ("neighborResultsTraining", "neighborResultsPrediction"):
        report = enriched.get(name)
        if not isinstance(report, dict):
            continue
        rows = _records(report.get("neighbors"))
        if rows is None:
            continue
        metrics = _metrics(rows, kind)
        names = ("MAE",) if kind == 0 else _metric_names(kind)
        for metric in names:
            changed |= _fill(report, metric, metrics.get(metric, _UNAVAILABLE))
    return enriched, changed
