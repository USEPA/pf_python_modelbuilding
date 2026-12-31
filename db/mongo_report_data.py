"""Native joins over a pinned project-data import for reports and experiments.

Rows retain the source database's identities and values.  These joins deliberately
mirror the existing SQL: contributor values and mapped QSAR values are distinct,
categories and DSSTox matches may multiply rows, and a snapshot filter excludes
unmapped contributors just as the SQL WHERE clause does.
"""

from collections import defaultdict


def _by(rows, key="id"):
    return {row.get(key): row for row in rows}


def _group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        value = row.get(key)
        if value is not None:
            groups[value].append(row)
    return groups


def _in(repo, table, field, values):
    values = list(dict.fromkeys(value for value in values if value is not None))
    return repo.rows(table, {field: {"$in": values}}) if values else []


def _sources(repo, property_values):
    literature = _by(_in(repo, "exp_prop.literature_sources", "id",
                         (row.get("fk_literature_source_id") for row in property_values)))
    public = _by(_in(repo, "exp_prop.public_sources", "id",
                     (row.get(key) for row in property_values
                      for key in ("fk_public_source_id", "fk_public_source_original_id"))))
    rows = []
    for pv in property_values:
        ls = literature.get(pv.get("fk_literature_source_id"), {})
        ps = public.get(pv.get("fk_public_source_id"), {})
        original = public.get(pv.get("fk_public_source_original_id"), {})
        rows.append({
            "prop_value_id": pv["id"],
            "public_source_name": ps.get("name"),
            "public_source_description": ps.get("description"),
            "public_source_url": ps.get("url"),
            "literature_source_name": ls.get("name"),
            "literature_source_citation": ls.get("citation"),
            "literature_source_doi": ls.get("doi"),
            "public_source_original_name": original.get("name"),
            "public_source_original_description": original.get("description"),
            "public_source_original_url": original.get("url"),
        })
    return rows


def query_parameter_rows(repo, property_value_ids, *, require_unit=False):
    values = _in(repo, "exp_prop.parameter_values", "fk_property_value_id", property_value_ids)
    parameters = _by(_in(repo, "exp_prop.parameters", "id",
                          (row.get("fk_parameter_id") for row in values)))
    units = _by(_in(repo, "exp_prop.units", "id", (row.get("fk_unit_id") for row in values)))
    result = []
    for value in values:
        parameter = parameters.get(value.get("fk_parameter_id"))
        unit = units.get(value.get("fk_unit_id"))
        if parameter is None or (require_unit and unit is None):
            continue
        unit = unit or {}
        result.append({
            "prop_value_id": value.get("fk_property_value_id"),
            "parameter_id": value.get("fk_parameter_id"),
            "parameter_name": parameter.get("name"),
            "unit_id": value.get("fk_unit_id"),
            "value_units": unit.get("abbreviation"),
            **{key: value.get(key) for key in (
                "value_point_estimate", "value_min", "value_max", "value_text",
                "value_qualifier")},
        })
        if require_unit:
            result[-1]["value_error"] = value.get("value_error")
    return result


def _dataset_rows(repo, datasets, dtxsids=None):
    """Return the common INNER/LEFT joins, without discarding duplicate mappings."""
    if dtxsids is None:
        datapoints = _in(repo, "qsar_datasets.data_points", "fk_dataset_id", (d["id"] for d in datasets))
        contributor_rows = _in(repo, "qsar_datasets.data_point_contributors", "fk_data_point_id",
                               (dp["id"] for dp in datapoints))
    else:
        contributor_rows = _in(repo, "qsar_datasets.data_point_contributors", "dtxsid", dtxsids)
        dataset_ids = {d["id"] for d in datasets}
        datapoints = [dp for dp in _in(repo, "qsar_datasets.data_points", "id",
                                      (c.get("fk_data_point_id") for c in contributor_rows))
                      if dp.get("fk_dataset_id") in dataset_ids]
    contributors = _group(contributor_rows, "fk_data_point_id")
    property_values = _by(_in(repo, "exp_prop.property_values", "id",
                              (c.get("exp_prop_property_values_id") for rows in contributors.values() for c in rows)))
    properties = _by(_in(repo, "qsar_datasets.properties", "id", (d.get("fk_property_id") for d in datasets)))
    units = _by(_in(repo, "qsar_datasets.units", "id",
                     (d.get(key) for d in datasets for key in ("fk_unit_id", "fk_unit_id_contributor"))))
    memberships = _group(_in(repo, "qsar_datasets.properties_in_categories", "fk_property_id",
                              properties), "fk_property_id")
    categories = _by(_in(repo, "qsar_datasets.property_categories", "id",
                          (m.get("fk_property_category_id") for rows in memberships.values() for m in rows)))
    dataset_map = _by(datasets)
    for dp in datapoints:
        dataset = dataset_map[dp["fk_dataset_id"]]
        prop = properties.get(dataset.get("fk_property_id"))
        unit = units.get(dataset.get("fk_unit_id_contributor"))
        if prop is None or unit is None:
            continue
        for contributor in contributors.get(dp["id"], []):
            pv = property_values.get(contributor.get("exp_prop_property_values_id"))
            if pv is None:
                continue
            for membership in memberships.get(prop["id"], [{}]):
                category = categories.get(membership.get("fk_property_category_id"), {})
                yield dp, contributor, pv, dataset, prop, unit, units.get(dataset.get("fk_unit_id")), category


def query_raw_experimental_rows(repo, dataset_name=None, snapshot_id=None, keep_only=True):
    datasets = repo.rows("qsar_datasets.datasets", {"name": dataset_name} if dataset_name is not None else None)
    joined = list(_dataset_rows(repo, datasets))
    source_chemicals = _by(_in(repo, "exp_prop.source_chemicals", "id",
                                (pv.get("fk_source_chemical_id") for _, _, pv, *_ in joined)))
    records = _in(repo, "qsar_models.dsstox_records", "dtxcid", (c.get("dtxcid") for _, c, *_ in joined))
    if snapshot_id is not None:
        records = [r for r in records if r.get("fk_dsstox_snapshot_id") == snapshot_id]
    mappings = _group(records, "dtxcid")
    base = []
    used_values = {}
    for dp, c, pv, dataset, prop, unit, qsar_unit, category in joined:
        source = source_chemicals.get(pv.get("fk_source_chemical_id"))
        if source is None or qsar_unit is None or (keep_only and pv.get("keep") is not True):
            continue
        matches = mappings.get(c.get("dtxcid"), [])
        if snapshot_id is not None and not matches:
            continue
        for mapped in matches or [{}]:
            row = {
                "prop_value_id": pv["id"], "canon_qsar_smiles": dp.get("canon_qsar_smiles"),
                **{key: source.get(key) for key in ("source_dtxsid", "source_casrn", "source_chemical_name", "source_smiles", "source_dtxrid")},
                **{"mapped_" + alias: mapped.get(key) for alias, key in (
                    ("dtxsid", "dtxsid"), ("dtxcid", "dtxcid"), ("casrn", "casrn"),
                    ("smiles", "smiles"), ("chemical_name", "preferred_name"), ("mol_weight", "mol_weight"))},
                "prop_name": prop.get("name_ccd"), "prop_type": "experimental",
                "prop_category": category.get("name"), "dataset": dataset.get("name"),
                "prop_value": c.get("property_value"), "prop_unit": unit.get("abbreviation_ccd"),
                "qsar_property_value": dp.get("qsar_property_value"),
                "qsar_exp_prop_property_values_id": dp.get("qsar_exp_prop_property_values_id"),
                "qsar_property_unit": qsar_unit.get("abbreviation_ccd"),
                **{alias: pv.get(key) for alias, key in (
                    ("prop_value_original", "value_original"), ("prop_value_text", "value_text"),
                    ("direct_url", "page_url"), ("brief_citation", "document_name"),
                    ("notes", "notes"), ("qc_flag", "qc_flag"), ("flag_reason", "keep_reason"),
                    ("value_max", "value_max"), ("value_min", "value_min"))},
            }
            base.append(row)
            used_values[pv["id"]] = pv
    return base, query_parameter_rows(repo, used_values), _sources(repo, list(used_values.values()))


def query_experimental_api_rows(repo, dtxsids):
    requested = set(dtxsids)
    dashboard = repo.rows("qsar_datasets.datasets_in_dashboard")
    datasets = _in(repo, "qsar_datasets.datasets", "id", (d.get("fk_datasets_id") for d in dashboard))
    memberships = _group(dashboard, "fk_datasets_id")
    joined = list(_dataset_rows(repo, datasets, requested))
    sources = _by(_sources(repo, list({pv["id"]: pv for _, _, pv, *_ in joined}.values())), "prop_value_id")
    result = []
    for dp, c, pv, dataset, prop, unit, _, category in joined:
        if c.get("dtxsid") not in requested or pv.get("keep") is not True:
            continue
        # The SQL join requires both dataset and property identity; preserve its multiplicity.
        for membership in memberships.get(dataset["id"], []):
            if membership.get("fk_property_id") != dataset.get("fk_property_id"):
                continue
            result.append({
                "dtxsid": c.get("dtxsid"), "dtxcid": c.get("dtxcid"), "smiles": c.get("smiles"),
                "prop_name": prop.get("name_ccd"), "prop_type": "experimental",
                "prop_category": category.get("name"), "dataset": dataset.get("name"),
                "prop_value": c.get("property_value"), "prop_unit": unit.get("abbreviation_ccd"),
                **sources[pv["id"]], "direct_url": pv.get("page_url"),
                "brief_citation": pv.get("document_name"), "data_version": "2.1.1",
            })
    return result
