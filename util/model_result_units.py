"""Keep model metadata consistent with the display unit contract."""

from util import predict_constants as pc


def _is_log_koc(property_name, units_model):
    return property_name in (pc.KOC, pc.LOG_KOC) and units_model == pc.LOG_L_KG


def get_display_units(property_name, units_model, units_display):
    """Return the display unit without changing the model's calculation unit."""
    if _is_log_koc(property_name, units_model):
        return pc.L_KG
    return units_display


def normalize_model_details(model_details):
    """Correct legacy LogKoc metadata while preserving other model details."""
    if not isinstance(model_details, dict) or not _is_log_koc(
        model_details.get("propertyName"), model_details.get("unitsModel")
    ):
        return model_details
    if model_details.get("unitsDisplay") == pc.L_KG and "unitsLinear" not in model_details:
        return model_details

    normalized = dict(model_details)
    normalized["unitsDisplay"] = pc.L_KG
    normalized.pop("unitsLinear", None)
    return normalized
