"""Add report fields from stored data without calling models or external services.

Cache storage/versioning belongs to the caller. These helpers return independent
copies, retain known values, and report whether any public data actually changed.
"""

import copy
import math
from collections.abc import Mapping
from numbers import Number

from util import predict_constants as pc
from util.model_result_units import get_display_units, normalize_model_details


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
    normalized = normalize_model_details(enriched)
    changed |= normalized is not enriched
    enriched = normalized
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


def _finite_result_number(value):
    value = _scalar(value)
    if isinstance(value, bool):
        return None
    return _number(value)


def _unit_text(value):
    return isinstance(value, str) and bool(value.strip())


def _units_equal(left, right):
    if not _unit_text(left) or not _unit_text(right):
        return False
    from util.units_converter import UnitsConverter
    converter = UnitsConverter()
    return converter._normalize_unit_name(left) == converter._normalize_unit_name(right)


def _report_error(payload):
    if not isinstance(payload, Mapping):
        return False
    result = payload.get("modelResults")
    return bool(payload.get("error") or (result.get("predictionError") if isinstance(result, Mapping) else None))


def prediction_report_model_details(payload, model_details=None):
    """Resolve the metadata needed to interpret a cached result's units."""
    embedded = payload.get("modelDetails")
    details = model_details if isinstance(model_details, Mapping) else embedded
    if isinstance(model_details, Mapping) and isinstance(embedded, Mapping):
        model_id, embedded_id = model_details.get("modelId"), embedded.get("modelId")
        if model_id is None or embedded_id is None or str(model_id) == str(embedded_id):
            unit_fields = {
                name: embedded[name]
                for name in ("propertyName", "unitsModel", "unitsDisplay")
                if not _unit_text(model_details.get(name)) and _unit_text(embedded.get(name))
            }
            if unit_fields:
                details = {**model_details, **unit_fields}
    result = payload.get("modelResults")
    if isinstance(result, Mapping) and result.get("unitsModel") == pc.LOG_L_KG:
        # Old Koc reports can lack modelDetails. The deprecated linear-unit
        # field identifies that format even when the metadata cache is missing.
        context = dict(details) if isinstance(details, Mapping) else {}
        if context.get("unitsModel") in (None, "", pc.LOG_L_KG):
            if not context.get("propertyName") and result.get("unitsLinear") == pc.L_KG:
                context["propertyName"] = pc.KOC
            if get_display_units(context.get("propertyName"), pc.LOG_L_KG, None) == pc.L_KG:
                details = {**context, "unitsModel": pc.LOG_L_KG}
    return normalize_model_details(details)


def _restore_legacy_display(result, details):
    """Restore the standard display fields of reports saved with the old Koc format."""
    if get_display_units(details.get("propertyName"), details.get("unitsModel"), None) != pc.L_KG:
        return False
    if result.get("unitsModel") not in (None, "", pc.LOG_L_KG):
        return False
    display_units = result.get("unitsDisplay")
    if display_units not in (None, "", pc.LOG_L_KG, pc.L_KG):
        return False
    if display_units == pc.L_KG and not any(name in result for name in (
        "unitsLinear", "predictionValueUnitsLinear", "experimentalValueUnitsLinear",
    )):
        return False
    changed = False
    for display_name, legacy_name in (
        ("predictionValueUnitsDisplay", "predictionValueUnitsLinear"),
        ("experimentalValueUnitsDisplay", "experimentalValueUnitsLinear"),
    ):
        # Keep existing linear display values. Otherwise recover a value only
        # when the legacy field carries an explicit linear unit label.
        if display_units != pc.L_KG or _finite_result_number(result.get(display_name)) is None:
            value = result.get(legacy_name) if result.get("unitsLinear") == pc.L_KG else None
            if _finite_result_number(value) is None:
                value = None
            previous = result.get(display_name)
            if previous != value or (previous is not None and _finite_result_number(previous) is None):
                result[display_name] = value
                changed = True
        if legacy_name in result:
            del result[legacy_name]
            changed = True
    if "unitsLinear" in result:
        del result["unitsLinear"]
        changed = True
    if display_units != pc.L_KG:
        result["unitsDisplay"] = pc.L_KG
        changed = True
    return changed


def _repair_result_units(payload, details):
    """Fill missing deterministic conversions; never infer a prediction or MW."""
    result = payload.get("modelResults")
    if not isinstance(result, dict) or _report_error(payload):
        return False
    changed = _restore_legacy_display(result, details)
    value = _finite_result_number(result.get("predictionValueUnitsModel"))
    if value is None:
        return changed
    for name in ("unitsModel", "unitsDisplay"):
        supplied = details.get(name)
        if _unit_text(supplied):
            changed |= _fill(result, name, supplied)
    model_units, display_units = result.get("unitsModel"), result.get("unitsDisplay")
    if not _unit_text(model_units) or not _unit_text(display_units):
        return changed
    # Nonempty conflicting unit metadata is not safe to reinterpret. The caller
    # must regenerate or explicitly refuse that report rather than guess.
    if any(_unit_text(details.get(name)) and not _units_equal(result.get(name), details[name])
           for name in ("unitsModel", "unitsDisplay")):
        return changed
    from util.units_converter import UnitsConverter
    converter = UnitsConverter()
    chemical = payload.get("chemicalIdentifiers")
    standardized = payload.get("standardizedChemical")
    # If standardization supplies a distinct representation, its missing mass
    # cannot safely be borrowed from a salt/parent representation.
    source = standardized if isinstance(standardized, Mapping) and any(
        standardized.get(name) for name in ("smiles", "canonicalSmiles", "averageMass")
    ) else chemical
    mass = _finite_result_number(source.get("averageMass")) if isinstance(source, Mapping) else None
    if mass is not None and mass <= 0:
        mass = None
    chemical_id = chemical.get("smiles") if isinstance(chemical, Mapping) else None
    for model_name, display_name in (
        ("predictionValueUnitsModel", "predictionValueUnitsDisplay"),
        ("experimentalValueUnitsModel", "experimentalValueUnitsDisplay"),
    ):
        raw = _finite_result_number(result.get(model_name))
        if raw is None or not _missing(result.get(display_name)):
            continue
        try:
            converted = converter.convert_units(details.get("propertyName"), raw, model_units,
                                                display_units, chemical_id, molecular_weight=mass)
        except (ArithmeticError, TypeError, ValueError, NameError):
            converted = None
        converted = _finite_result_number(converted)
        if converted is not None:
            changed |= _fill(result, display_name, converted)
    return changed


def prediction_report_missing_fields(payload, model_details=None, require_report_sections=True):
    """List retryable holes in an otherwise successful cached public report.

    Explicit prediction errors need no enrichment. Unknown AD with an explanation
    and explicit unavailable neighbor blocks are scientifically honest states.
    Undefined statistics/experimental values are not missing predictions.
    """
    if not isinstance(payload, Mapping):
        return ("report",)
    if _report_error(payload):
        return ()
    result = payload.get("modelResults")
    if not isinstance(result, Mapping):
        return ("modelResults",)
    missing = []
    for name in ("predictionValueUnitsModel", "predictionValueUnitsDisplay"):
        if _finite_result_number(result.get(name)) is None:
            missing.append("modelResults." + name)
    details = prediction_report_model_details(payload, model_details)
    details = details if isinstance(details, Mapping) else {}
    for name in ("unitsModel", "unitsDisplay"):
        if not _unit_text(result.get(name)):
            missing.append("modelResults." + name)
        elif _unit_text(details.get(name)) and not _units_equal(result[name], details[name]):
            missing.append("modelResults." + name + ":metadata_conflict")
    if not require_report_sections:
        return tuple(missing)
    configured = details.get("applicabilityDomainName")
    expected_methods = {name.strip() for name in configured.split(" and ") if name.strip()} if isinstance(configured, str) else set()
    observed_methods = set()
    ads = result.get("adEstimates")
    if not isinstance(ads, list) or not ads:
        missing.append("modelResults.adEstimates")
    else:
        for index, ad in enumerate(ads):
            if not isinstance(ad, Mapping):
                missing.append(f"modelResults.adEstimates[{index}]")
                continue
            conclusion = ad.get("conclusion")
            reason = ad.get("reasoning") or ad.get("unavailableReason")
            conclusion_key = conclusion.strip().casefold() if isinstance(conclusion, str) else None
            unknown = ad.get("AD") is None and conclusion_key == "unknown" and _unit_text(reason)
            if not isinstance(ad.get("AD"), bool) and not unknown:
                missing.append(f"modelResults.adEstimates[{index}].AD")
            if isinstance(ad.get("AD"), bool) and conclusion is not None:
                expected_conclusion = "inside" if ad["AD"] else "outside"
                if conclusion_key != expected_conclusion:
                    missing.append(f"modelResults.adEstimates[{index}].conclusion:AD_conflict")
            method = ad.get("adMethod")
            method_name = method.get("name") if isinstance(method, Mapping) else None
            method_name = method_name.strip() if isinstance(method_name, str) else None
            if method_name:
                observed_methods.add(method_name)
            # Model metadata defines which criteria a complete report must
            # contain. Do not invent requirements for unnamed legacy fixtures
            # or for strategies whose output schema is not defined here.
            if method_name in expected_methods and not unknown:
                from util import predict_constants as pc
                known_methods = {pc.Applicability_Domain_TEST_Fragment_Counts,
                                 pc.Applicability_Domain_TEST_Embedding_Euclidean,
                                 pc.Applicability_Domain_TEST_All_Descriptors_Euclidean}
                if method_name in known_methods and isinstance(ad.get("AD"), bool) and conclusion is None:
                    missing.append(f"modelResults.adEstimates[{index}].conclusion")
                if method_name == pc.Applicability_Domain_TEST_Fragment_Counts:
                    table = ad.get("fragment_table")
                    fields = {"fragment", "test_value", "training_min", "training_max"}
                    if not isinstance(table, list) or not table or any(
                        not isinstance(row, Mapping) or not fields.issubset(row) for row in table
                    ):
                        missing.append(f"modelResults.adEstimates[{index}].fragment_table")
                elif method_name in {pc.Applicability_Domain_TEST_Embedding_Euclidean,
                                      pc.Applicability_Domain_TEST_All_Descriptors_Euclidean}:
                    if _finite_result_number(ad.get("value")) is None:
                        missing.append(f"modelResults.adEstimates[{index}].value")
                    if _finite_result_number(ad.get("AD_Cutoff")) is None:
                        missing.append(f"modelResults.adEstimates[{index}].AD_Cutoff")
                    analogs = ad.get("analogs")
                    if not isinstance(analogs, list) or not analogs or any(not isinstance(row, Mapping) for row in analogs):
                        missing.append(f"modelResults.adEstimates[{index}].analogs")
            if ad.get("value") is not None and _finite_result_number(ad["value"]) is None:
                missing.append(f"modelResults.adEstimates[{index}].value")
    for method_name in sorted(expected_methods - observed_methods):
        missing.append("modelResults.adEstimates[" + method_name + "]")
    performance = details.get("performance") or {}
    for name, set_name in (("neighborResultsTraining", "train"), ("neighborResultsPrediction", "external")):
        neighbors = payload.get(name)
        if not isinstance(neighbors, Mapping) or not isinstance(neighbors.get("neighbors"), list):
            missing.append(name)
            continue
        source = performance.get(set_name) if isinstance(performance, Mapping) else None
        count = source.get("N") if isinstance(source, Mapping) else None
        if not neighbors["neighbors"] and _finite_result_number(count) is not None and count > 0 and not _unit_text(neighbors.get("unavailableReason")):
            missing.append(name + ".unavailableReason")
    return tuple(missing)


def prediction_report_needs_enrichment(payload, model_details=None, require_report_sections=True):
    return bool(prediction_report_missing_fields(payload, model_details, require_report_sections))


def enrich_prediction_report(payload, model_details):
    """Fill deterministic units and neighbor statistics without model inference."""
    enriched = copy.deepcopy(payload)
    if not isinstance(enriched, dict):
        return enriched, False
    embedded = enriched.get("modelDetails")
    normalized = normalize_model_details(embedded)
    changed = normalized is not embedded
    if changed:
        enriched["modelDetails"] = normalized
    details = prediction_report_model_details(enriched, model_details)
    if not isinstance(details, Mapping):
        return enriched, changed
    kind = _kind(details)
    changed |= _repair_result_units(enriched, details)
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
