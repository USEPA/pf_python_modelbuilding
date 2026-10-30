"""Native joins over the immutable Mongo copy of the project source tables.

The repository returns losslessly decoded source rows.  These readers preserve
SQL join multiplicity, descriptor order and the existing TSV parsing rules.
"""
from collections import defaultdict
from io import StringIO

import numpy as np
import pandas as pd


def _rows_for_values(repository, table, field, values, filters=None):
    values = list(dict.fromkeys(value for value in values if value is not None))
    for start in range(0, len(values), 1000):
        yield from repository.rows(table, {**(filters or {}), field: {"$in": values[start:start + 1000]}})


def _points(repository, dataset_name):
    datasets = repository.rows("qsar_datasets.datasets", {"name": dataset_name})
    return list(_rows_for_values(repository, "qsar_datasets.data_points", "fk_dataset_id", [row["id"] for row in datasets]))


def _ordered_points(repository, points):
    # PostgreSQL database collation can order punctuation differently from
    # Python. Permanent repositories carry ranks exported from that source.
    sort_from_source = getattr(repository, "sort_canonical_rows", None)
    if callable(sort_from_source):
        return sort_from_source(points)
    # Small test/in-memory repositories need not carry a source collation map.
    return sorted(points, key=lambda row: (row.get("canon_qsar_smiles") is None, row.get("canon_qsar_smiles") or ""))


def get_dataset_details(repository, dataset_name):
    dataset = repository.one("qsar_datasets.datasets", {"name": dataset_name})
    if dataset is None:
        return None
    def related(table, field):
        value = dataset.get(field)
        return repository.one(table, {"id": value}) if value is not None else None
    unit = related("qsar_datasets.units", "fk_unit_id") or {}
    display = related("qsar_datasets.units", "fk_unit_id_contributor") or {}
    prop = related("qsar_datasets.properties", "fk_property_id") or {}
    return {
        "id": dataset["id"], "dataset_name": dataset.get("name"),
        "dataset_description": dataset.get("description"),
        "units_model": unit.get("abbreviation_ccd"),
        "units_display": display.get("abbreviation_ccd"),
        "dsstox_mapping_strategy": dataset.get("dsstox_mapping_strategy"),
        "property_name": prop.get("name_ccd"), "property_description": prop.get("description"),
    }


def _descriptor_sets(repository, descriptor_set_name=None, descriptor_service=None):
    filters = {"name": descriptor_set_name} if descriptor_set_name is not None else {"descriptor_service": descriptor_service}
    return repository.rows("qsar_descriptors.descriptor_sets", filters)


def get_descriptor_headers(repository, descriptor_set_name):
    sets = _descriptor_sets(repository, descriptor_set_name)
    raw = sets[0].get("headers_tsv") if sets else None
    headers = [part for part in str(raw).strip().rstrip("\r\n").split("\t") if part] if raw is not None else []
    if not headers:
        raise ValueError(f"No headers found for descriptor set '{descriptor_set_name}'")
    return headers


def _joined_instances(repository, dataset_name, descriptor_sets, splitting_name=None, exclude=None, allow_null=False):
    points = _points(repository, dataset_name)
    if exclude is not None:
        excluded = {row.get("canon_qsar_smiles") for row in _points(repository, exclude) if row.get("canon_qsar_smiles") is not None}
        points = [row for row in points if row.get("canon_qsar_smiles") not in excluded]
    descriptors = defaultdict(list)
    for ds in descriptor_sets:
        for row in _rows_for_values(repository, "qsar_descriptors.descriptor_values", "canon_qsar_smiles", [p.get("canon_qsar_smiles") for p in points], {"fk_descriptor_set_id": ds["id"]}):
            if allow_null or row.get("values_tsv") is not None:
                descriptors[row.get("canon_qsar_smiles")].append(row)
    memberships = defaultdict(list)
    if splitting_name is not None:
        splits = repository.rows("qsar_datasets.splittings", {"name": splitting_name})
        point_ids = [point["id"] for point in points]
        for split in splits:
            for member in _rows_for_values(repository, "qsar_datasets.data_points_in_splittings", "fk_data_point_id", point_ids, {"fk_splitting_id": split["id"]}):
                memberships[member["fk_data_point_id"]].append(member)
    points = _ordered_points(repository, points)
    for point in points:
        smiles = point.get("canon_qsar_smiles")
        if smiles is None:  # SQL equality never joins NULL to NULL.
            continue
        for descriptor in descriptors[smiles]:
            for membership in memberships[point["id"]] if splitting_name is not None else [None]:
                yield point, descriptor, membership


def _frame(headers_tsv, instances):
    lines = [f"ID\tProperty\t{headers_tsv}\r\n"]
    lines.extend(f"{point.get('canon_qsar_smiles')}\t{point.get('qsar_property_value')}\t{descriptor.get('values_tsv')}\r\n" for point, descriptor, _ in instances)
    return pd.read_csv(StringIO("".join(lines)), sep="\t", na_values="null")


def get_training_prediction_instances(repository, dataset_name, descriptor_set_name, splitting_name):
    sets = _descriptor_sets(repository, descriptor_set_name)
    if not sets or sets[0].get("headers_tsv") is None:
        raise ValueError(f"No headers found for descriptor set '{descriptor_set_name}'")
    joined = list(_joined_instances(repository, dataset_name, sets, splitting_name))
    return tuple(_frame(sets[0]["headers_tsv"], (row for row in joined if row[2].get("split_num") == split)) for split in (0, 1))


def get_training_prediction_instances2(repository, dataset_name, descriptor_service, splitting_name):
    sets = _descriptor_sets(repository, descriptor_service=descriptor_service)
    if not sets or sets[0].get("headers_tsv") is None:
        return None, None
    joined = list(_joined_instances(repository, dataset_name, sets, splitting_name))
    return tuple(_frame(sets[0]["headers_tsv"], (row for row in joined if row[2].get("split_num") == split)) for split in (0, 1))


def get_training_ids(repository, dataset_name, descriptor_set_name, splitting_name):
    rows = [(point["id"], point.get("qsar_property_value")) for point, _, member in _joined_instances(repository, dataset_name, _descriptor_sets(repository, descriptor_set_name), splitting_name, allow_null=True) if member.get("split_num") == 0]
    return pd.DataFrame(rows, columns=["fk_data_point_id", "qsar_property_value"])


def get_instances_excluding(repository, dataset_name, exclude_dataset, descriptor_set_name):
    sets = _descriptor_sets(repository, descriptor_set_name)
    if not sets or sets[0].get("headers_tsv") is None:
        raise ValueError(f"No headers found for descriptor set '{descriptor_set_name}'")
    return _frame(sets[0]["headers_tsv"], _joined_instances(repository, dataset_name, sets, exclude=exclude_dataset))


def get_external_instances(repository, model):
    sets = _descriptor_sets(repository, model.descriptorSetName)
    if not sets or sets[0].get("headers_tsv") is None:
        raise ValueError(f"No headers found for descriptor set '{model.descriptorSetName}'")
    return _frame(sets[0]["headers_tsv"], _joined_instances(repository, model.external_dataset_name, sets))


def get_instances(repository, dataset_name, descriptor_set_name):
    headers = get_descriptor_headers(repository, descriptor_set_name)
    rows = []
    for point, descriptor, _ in _joined_instances(repository, dataset_name, _descriptor_sets(repository, descriptor_set_name), allow_null=True):
        raw = descriptor.get("values_tsv")
        values = [] if raw is None else str(raw).rstrip("\r\n").split("\t")
        if len(values) != len(headers):
            raise ValueError(f"Descriptor value count mismatch for ID '{point.get('canon_qsar_smiles')}': expected {len(headers)}, got {len(values)}.")
        rows.append([point.get("canon_qsar_smiles"), point.get("qsar_property_value"), *values])
    result = pd.DataFrame(rows, columns=["ID", "Property", *headers])
    result[["Property", *headers]] = result[["Property", *headers]].apply(pd.to_numeric, errors="coerce")
    return result


def getDatapointsLookup(repository, dataset_name):
    points = _ordered_points(repository, _points(repository, dataset_name))
    return pd.DataFrame([(row["id"], row.get("canon_qsar_smiles"), row.get("qsar_property_value")) for row in points], columns=["fk_data_point_id", "qsar_smiles", "exp"])


def getMappedDatapoints(repository, dataset_name):
    points = _points(repository, dataset_name)
    def first(value):
        return str(value).split("|", 1)[0].strip() if value is not None else None
    records = defaultdict(list)
    for record in _rows_for_values(repository, "qsar_models.dsstox_records", "dtxcid", [first(point.get("qsar_dtxcid")) for point in points], {"fk_dsstox_snapshot_id": 4}):
        records[record.get("dtxcid")].append(record)
    rows = []
    for point in points:
        cid = first(point.get("qsar_dtxcid"))
        for record in records[cid] if cid is not None and records[cid] else [{}]:
            rows.append({
                "canon_qsar_smiles": point.get("canon_qsar_smiles"),
                "qsar_exp_prop_property_values_id_first": first(point.get("qsar_exp_prop_property_values_id")),
                "dtxcid": cid,
                **{field: record.get(field) for field in ("dtxsid", "casrn", "preferred_name", "smiles", "mol_weight")},
            })
    return pd.DataFrame(rows, columns=["canon_qsar_smiles", "qsar_exp_prop_property_values_id_first", "dtxcid", "dtxsid", "casrn", "preferred_name", "smiles", "mol_weight"]).replace("", np.nan).dropna(axis=1, how="all")
