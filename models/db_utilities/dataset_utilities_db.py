'''
Created on Jan 22, 2026

@author: TMARTI02
'''

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import text
import logging
from io import StringIO
import pandas as pd
import numpy as np


from utils import print_first_row
from model_ws_db_utilities import getSession
from models.ModelBuilder import Model
from functools import wraps
from inspect import signature


def _project_data_reader(function):
    """Keep explicit SQL sessions compatible while routing Mongo natively."""
    @wraps(function)
    def read(session, *args, **kwargs):
        from db.project_data_store import is_mongo_repository
        if is_mongo_repository(session):
            from db import mongo_training_data
            bound = signature(function).bind(session, *args, **kwargs)
            bound.apply_defaults()
            return getattr(mongo_training_data, function.__name__)(*bound.arguments.values())
        return function(session, *args, **kwargs)
    return read


    
def _load_df(tsv_string):
    """Loads data from TSV/CSV into a pandas dataframe"""
    if "\t" in tsv_string:
        separator = '\t'
    else:
        separator = ','
        
    # print('separator*',separator,'*')
        
    df = pd.read_csv(StringIO(tsv_string), sep=separator, na_values="null")
    return df



def getSqlMappedDataPoints():
        """
        Useful for creating a lookup between canon_qsar_smiles and the dsstox info
        """
        
        return text("""
        WITH filtered_dp AS (
          SELECT
            dp.canon_qsar_smiles,
            dp.qsar_exp_prop_property_values_id,
            dp.qsar_dtxcid,
            TRIM(SPLIT_PART(dp.qsar_exp_prop_property_values_id, '|', 1)) AS qsar_exp_prop_property_values_id_first,
            TRIM(SPLIT_PART(dp.qsar_dtxcid, '|', 1)) AS dtxcid
          FROM qsar_datasets.data_points AS dp
          JOIN qsar_datasets.datasets AS d
            ON dp.fk_dataset_id = d.id
          WHERE d.name = :dataset_name
        )
        SELECT
          fdp.canon_qsar_smiles,
          --fdp.qsar_exp_prop_property_values_id,
          fdp.qsar_exp_prop_property_values_id_first,
          --fdp.qsar_dtxcid,
          fdp.dtxcid,
          r.dtxsid,
          r.casrn,
          r.preferred_name,
          r.smiles,
          r.mol_weight
        FROM filtered_dp AS fdp
        LEFT JOIN qsar_models.dsstox_records AS r
          ON r.dtxcid = fdp.dtxcid
         AND r.fk_dsstox_snapshot_id = 4;
        """)
    
@_project_data_reader
def getMappedDatapoints(session, dataset_name):
    logging.info(f"Getting mapped datapoints for {dataset_name}")
    df_pv = pd.read_sql(getSqlMappedDataPoints(), con=session.get_bind(), params={"dataset_name": dataset_name})
    df_pv = df_pv.replace('', np.nan).dropna(axis=1, how='all')  # drop the columns with no data
    logging.info(f"Done")
    return df_pv





    
    
@_project_data_reader
def get_dataset_details(session, dataset_name):
    """
    Gets m meta data (except training and test set tsvs).
    TODO Should this info be stored directly in m object and then for new models we won't need to query the db since will be already in the pickled object?
    """
    try:
        
        query = """
        SELECT 
            d.id,
            d.name as dataset_name,
            d.description as dataset_description, 
            u.abbreviation_ccd AS units_model,
            u2.abbreviation_ccd AS units_display,
            d.dsstox_mapping_strategy,
            p.name_ccd as property_name,
            p.description as property_description
        FROM qsar_datasets.datasets AS d
        LEFT JOIN qsar_datasets.units AS u ON d.fk_unit_id = u.id
        LEFT JOIN qsar_datasets.units AS u2 ON d.fk_unit_id_contributor = u2.id
        LEFT JOIN qsar_datasets.properties AS p ON d.fk_property_id = p.id
        """
                    # SQL query to retrieve m details
        sql = text(query + "\nWHERE d.name = :dataset_name")

        # Use left joins so can still get a result if something is missing (like fk_ad_method was not set for m)
        # print(sql)

        # Execute the query
        row = session.execute(sql, {'dataset_name': dataset_name}).fetchone()
        row_dict = dict(row._mapping) if row is not None else None

        # Process the result
        return row_dict

    except Exception as ex:
        print(f"Exception occurred: {ex}")
        raise



@_project_data_reader
def get_training_ids(session, datasetName, descriptorSetName, splittingName):


    sql = text("""
        SELECT dp.id as fk_data_point_id, dp.qsar_property_value
        FROM qsar_datasets.datasets d
        JOIN qsar_datasets.data_points dp on dp.fk_dataset_id = d.id
        JOIN qsar_descriptors.descriptor_values dv ON dp.canon_qsar_smiles = dv.canon_qsar_smiles
        JOIN qsar_datasets.data_points_in_splittings dpis ON dpis.fk_data_point_id = dp.id
        JOIN qsar_descriptors.descriptor_sets ds on ds.id = dv.fk_descriptor_set_id
        join qsar_datasets.splittings s on s.id = dpis.fk_splitting_id
        WHERE d.name = :datasetName
        AND ds.name = :descriptorSetName
        AND s.name = :splittingName
        AND dpis.split_num = 0;
        """)

    try:
        
        res = session.execute(sql, {'datasetName': datasetName, 'descriptorSetName': descriptorSetName,
                                        'splittingName': splittingName})
        
        df = pd.DataFrame(res.fetchall(), columns=res.keys())
        return df
    
    except SQLAlchemyError:
        logging.exception("An exception was thrown!")
        return None     




# @timer    
@_project_data_reader
def get_training_prediction_instances(session, datasetName, descriptorSetName, splittingName):


    sql = text("""
        select headers_tsv from qsar_descriptors.descriptor_sets ds
        where ds.name=:descriptorSetName
        """)
    
    try:
        results = session.execute(sql, {'descriptorSetName': descriptorSetName}).fetchone()
        instance_header = "ID\tProperty\t" + results[0] + "\r\n"
        # print(instance_header)
        
        sql = text("""
            SELECT dp.canon_qsar_smiles, dp.qsar_property_value, dv.values_tsv, dpis.split_num
            FROM qsar_datasets.datasets d
            JOIN qsar_datasets.data_points dp on dp.fk_dataset_id = d.id
            JOIN qsar_descriptors.descriptor_values dv ON dp.canon_qsar_smiles = dv.canon_qsar_smiles
            JOIN qsar_datasets.data_points_in_splittings dpis ON dpis.fk_data_point_id = dp.id
            JOIN qsar_descriptors.descriptor_sets ds on ds.id = dv.fk_descriptor_set_id
            join qsar_datasets.splittings s on s.id = dpis.fk_splitting_id
            WHERE d.name = :datasetName
            AND ds.name = :descriptorSetName
            AND s.name = :splittingName
            AND dv.values_tsv IS NOT NULL
            ORDER BY dp.canon_qsar_smiles;
            """)
        
        sb_training = [instance_header]
        sb_prediction = [instance_header]
    
        results = session.execute(sql, {'datasetName': datasetName, 'descriptorSetName': descriptorSetName,
                                        'splittingName': splittingName})
    
        for row in results:
            chemical_id, qsar_property_value, descriptors, split_num = row
            instance = _generate_instance(chemical_id, qsar_property_value, descriptors)
            
            # print(len(instance.split("\t")))
                        
            if instance is None:
                logging.debug(f"{id}\tnull instance\tdatasetName={datasetName}\tdescriptorSetName={descriptorSetName}")
                continue
        
            if split_num == 0:
                sb_training.append(instance)
        
            elif split_num == 1:
                sb_prediction.append(instance)
                
        df_training = _load_df(''.join(sb_training))
        df_prediction = _load_df(''.join(sb_prediction))
        
        # print(df_training.shape)
        # first_row_dict = df_training.loc[0].to_dict()
        # print(json.dumps(first_row_dict, indent=4))
                
        logging.debug('trainingSet shape' + str(df_training.shape))
        logging.debug('predictionSet shape' + str(df_prediction.shape))
    
        return df_training, df_prediction
    
    except SQLAlchemyError:
        logging.exception("An exception was thrown!")
        return None, None     



@_project_data_reader
def get_training_prediction_instances2(session, datasetName, descriptorService, splittingName):
    try:
        # Get descriptor headers
        sql_headers = text("""
            SELECT ds.headers_tsv
            FROM qsar_descriptors.descriptor_sets ds
            WHERE ds.descriptor_service = :descriptorService
            LIMIT 1
        """)

        results = session.execute(
            sql_headers,
            {'descriptorService': descriptorService}
        ).fetchone()

        if results is None or results[0] is None:
            logging.warning(
                "No descriptor headers found for descriptorService=%s",
                descriptorService
            )
            return None, None

        instance_header = "ID\tProperty\t" + results[0] + "\r\n"

        sql = text("""
            SELECT
                dp.canon_qsar_smiles,
                dp.qsar_property_value,
                dv.values_tsv,
                dpis.split_num
            FROM qsar_datasets.datasets d
            JOIN qsar_datasets.data_points dp
                ON dp.fk_dataset_id = d.id
            JOIN qsar_descriptors.descriptor_values dv
                ON dp.canon_qsar_smiles = dv.canon_qsar_smiles
            JOIN qsar_descriptors.descriptor_sets ds
                ON ds.id = dv.fk_descriptor_set_id
            JOIN qsar_datasets.data_points_in_splittings dpis
                ON dpis.fk_data_point_id = dp.id
            JOIN qsar_datasets.splittings s
                ON s.id = dpis.fk_splitting_id
            WHERE d.name = :datasetName
              AND ds.descriptor_service = :descriptorService
              AND s.name = :splittingName
              AND dv.values_tsv IS NOT NULL
            ORDER BY dp.canon_qsar_smiles
        """)

        sb_training = [instance_header]
        sb_prediction = [instance_header]

        results = session.execute(
            sql,
            {
                'datasetName': datasetName,
                'descriptorService': descriptorService,
                'splittingName': splittingName
            }
        )

        for row in results:
            chemical_id, qsar_property_value, descriptors, split_num = row
            instance = _generate_instance(chemical_id, qsar_property_value, descriptors)

            if instance is None:
                logging.debug(
                    "null instance datasetName=%s descriptorService=%s chemical_id=%s",
                    datasetName,
                    descriptorService,
                    chemical_id
                )
                continue

            if split_num == 0:
                sb_training.append(instance)
            elif split_num == 1:
                sb_prediction.append(instance)

        df_training = _load_df(''.join(sb_training))
        df_prediction = _load_df(''.join(sb_prediction))

        logging.debug("trainingSet shape %s", df_training.shape)
        logging.debug("predictionSet shape %s", df_prediction.shape)

        return df_training, df_prediction

    except SQLAlchemyError:
        logging.exception("An exception was thrown!")
        return None, None

@_project_data_reader
def get_external_instances(session, model: Model):
        # TODO: Finish implementation
        logging.debug("Getting model external set TSVs")
        
        sql = text("""
        select headers_tsv from qsar_descriptors.descriptor_sets ds
        where ds.name=:descriptorSetName
        """)
    
        try:
            results = session.execute(sql, {'descriptorSetName': model.descriptorSetName}).fetchone()
            instance_header = "ID\tProperty\t" + results[0] + "\r\n"
    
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

            results = session.execute(sql, {'datasetName': model.external_dataset_name, 'descriptorSetName': model.descriptorSetName})

            for row in results:
                chemical_id, qsar_property_value, descriptors = row
                instance = _generate_instance(chemical_id, qsar_property_value, descriptors)

                if instance is None:
                    logging.debug(f"{id}\tnull instance\tdatasetName={model.external_dataset_name}\tdescriptorSetName={model.descriptorSetName}")
                    continue

                sb_external.append(instance)
                counter_external += 1

            # model.df_external = _load_df("".join(sb_external))
            df_external = _load_df("".join(sb_external))

            # model.num_external = model.df_external.shape[0]
            
            logging.debug(f"external_set shape:{df_external.shape}")

            return df_external

        except SQLAlchemyError as ex:
            print(f"An error occurred: {ex}")
        finally:
            pass


def get_training_cv_instances(session, dataset_name, descriptor_set_name):
    folds = {}
    for i in range(1, 6):
        fold_splitting_name = f'RND_REPRESENTATIVE_CV{i}'
            
        df_training, df_prediction = get_training_prediction_instances(
            session, dataset_name, descriptor_set_name, fold_splitting_name
        )
        folds[i] = {"train": df_training, "pred": df_prediction}
    return folds



from sklearn.model_selection import PredefinedSplit


def filter_training_cv_cohort(df_training_base, folds, id_col="ID", y_col="Property"):
    """Retain the exact main-training row multiset in every original CV subset.

    Shared descriptors distinguish rows with the same chemical ID/target. Each
    fold keeps its original ordering and may use a retained row only as often as
    it occurs in the filtered base cohort. No chemical normalization is applied.
    """
    from collections import Counter
    required = {id_col, y_col}
    if not required.issubset(df_training_base.columns):
        raise ValueError("Training cohort must contain identifier and target columns")
    missing = object()

    def row_keys(frame, columns):
        for row in frame[columns].itertuples(index=False, name=None):
            values = []
            for value in row:
                absent = pd.isna(value)
                values.append(missing if isinstance(absent, (bool, np.bool_)) and absent else value)
            yield tuple(values)

    result = {}
    for fold_id, fold in folds.items():
        retained = dict(fold)
        for subset in ("train", "pred"):
            frame = fold.get(subset)
            if frame is None or not required.issubset(frame.columns):
                raise ValueError("CV subsets must contain identifier and target columns")
            columns = [column for column in df_training_base.columns if column in frame.columns]
            available = Counter(row_keys(df_training_base, columns))
            mask = []
            for key in row_keys(frame, columns):
                keep = available[key] > 0
                mask.append(keep)
                if keep:
                    available[key] -= 1
            retained[subset] = frame.loc[mask].copy()
        result[fold_id] = retained
    return result

def make_cv_for_base_training(df_training_base, folds, id_col="ID", y_col="Property"):
    """
    Build a PredefinedSplit CV for scikit-learn that:
      - uses df_training_base rows as the sample universe,
      - assigns fold test membership from folds[i]["pred"] (returned by get_training_cv_instances),
      - ensures IDs match df_training_base[id_col] exactly.

    Returns:
      X (DataFrame), y (Series), cv (PredefinedSplit), feature_cols (list[str])
    """
    # Basic checks
    if id_col not in df_training_base.columns or y_col not in df_training_base.columns:
        raise ValueError(f"df_training_base must have columns '{id_col}' and '{y_col}'")

    # Keep a clean index and consistent ID dtype
    df = df_training_base.reset_index(drop=True).copy()
    # Convert IDs to string for robust matching (optional; drop if IDs are numeric and consistent)
    df[id_col] = df[id_col].astype(str)

    # Build mapping of ID -> fold_id (0-based) from the CV folds' test (pred) sets
    id_to_fold = {}
    all_cv_test_ids = []

    for fold_id, (_, fold_dict) in enumerate(sorted(folds.items(), key=lambda kv: kv[0])):
        pred_df = fold_dict.get("pred")
        if pred_df is None or pred_df.empty:
            continue

        # Be robust to dtype mismatches
        pred_ids = pred_df[id_col].astype(str).tolist()

        for _id in pred_ids:
            all_cv_test_ids.append(_id)
            if _id in id_to_fold and id_to_fold[_id] != fold_id:
                raise ValueError(f"ID '{_id}' appears as test in multiple folds: {id_to_fold[_id]} and {fold_id}")
            id_to_fold[_id] = fold_id

    # Validate membership relative to base training
    train_ids_set = set(df[id_col].tolist())
    test_only_outside = sorted(set(all_cv_test_ids) - train_ids_set)
    
    if test_only_outside:
        # These IDs exist in the CV pred sets but not in the base training set.
        # We ignore them in the test_fold array (they won't be used by scikit-learn anyway).
        print(f"Warning: {len(test_only_outside)} CV test IDs not in base training; they will be ignored. "
              f"Examples: {test_only_outside[:5]}")

    # Build test_fold array aligned to df rows:
    #  - value = fold_id (0..K-1) if row is in that fold's test set,
    #  - value = -1 if the row never appears as test in any CV fold (always-train row).
    # Every copy of one identifier belongs to the same validation fold. Assigning
    # only its last row would leave earlier copies in every training partition.
    test_fold = np.asarray([id_to_fold.get(identifier, -1) for identifier in df[id_col]], dtype=int)

    # Report any base training IDs missing from all CV test sets
    missing_from_all_folds = int((test_fold == -1).sum())
    if missing_from_all_folds > 0:
        print(f"Note: {missing_from_all_folds} base training rows are not in any CV fold's test set "
              f"(they will be in the training set for every fold).")

    cv = PredefinedSplit(test_fold)

    # Build X and y from the base training DataFrame, using its columns only
    feature_cols = [c for c in df.columns if c not in (id_col, y_col)]
    X = df[feature_cols].copy()
    y = df[y_col].copy()

    return X, y, cv, feature_cols



@_project_data_reader
def get_instances_excluding(
    session,
    datasetName,          # the dataset to load
    datasetName2,         # exclude any canon_qsar_smiles present in this dataset
    descriptorSetName
):
    """
    Return a single DataFrame of instances for datasetName/descriptorSetName,
    excluding any canon_qsar_smiles that appear in datasetName2.
    """
    sql_headers = text("""
        SELECT headers_tsv
        FROM qsar_descriptors.descriptor_sets ds
        WHERE ds.name = :descriptorSetName
    """)

    try:
        # Build header
        res_header = session.execute(sql_headers, {'descriptorSetName': descriptorSetName}).fetchone()
        instance_header = "ID\tProperty\t" + res_header[0] + "\r\n"

        # Main query without splittings; exclude rows found in datasetName2
        sql_main = text("""
            SELECT dp.canon_qsar_smiles, dp.qsar_property_value, dv.values_tsv
            FROM qsar_datasets.datasets d
            JOIN qsar_datasets.data_points dp
              ON dp.fk_dataset_id = d.id
            JOIN qsar_descriptors.descriptor_values dv
              ON dv.canon_qsar_smiles = dp.canon_qsar_smiles
            JOIN qsar_descriptors.descriptor_sets ds
              ON ds.id = dv.fk_descriptor_set_id
            WHERE d.name = :datasetName
              AND ds.name = :descriptorSetName
              AND NOT EXISTS (
                    SELECT 1
                    FROM qsar_datasets.datasets d2
                    JOIN qsar_datasets.data_points dp2
                      ON dp2.fk_dataset_id = d2.id
                    WHERE d2.name = :datasetName2
                      AND dp2.canon_qsar_smiles = dp.canon_qsar_smiles
              )
              AND dv.values_tsv IS NOT NULL
            ORDER BY dp.canon_qsar_smiles
        """)

        sb = [instance_header]

        results = session.execute(sql_main, {
            'datasetName': datasetName,
            'descriptorSetName': descriptorSetName,
            'datasetName2': datasetName2
        })

        for row in results:
            chemical_id, qsar_property_value, descriptors = row
            instance = _generate_instance(chemical_id, qsar_property_value, descriptors)

            if instance is None:
                logging.debug(f"{chemical_id}\tnull instance\tdatasetName={datasetName}\tdescriptorSetName={descriptorSetName}")
                continue

            sb.append(instance)

        df = _load_df(''.join(sb))

        logging.debug('instances shape ' + str(df.shape))
        return df

    except SQLAlchemyError:
        logging.exception("An exception was thrown!")
        return None
    
    

def _generate_instance(chemical_id, qsar_property_value, descriptors):
        return f"{chemical_id}\t{qsar_property_value}\t{descriptors}\r\n"


@_project_data_reader
def get_descriptor_headers(session, descriptorSetName):
    """
    Fetch and parse descriptor headers for the given descriptor set.

    Returns:
      list[str]: descriptor column names in order.

    Raises:
      ValueError if no headers are found or headers_tsv is NULL/empty.
    """
    headers_sql = text("""
        SELECT headers_tsv
        FROM qsar_descriptors.descriptor_sets ds
        WHERE ds.name = :descriptorSetName
    """)
    row = session.execute(headers_sql, {'descriptorSetName': descriptorSetName}).fetchone()
    if not row or row[0] is None:
        msg = f"No headers found for descriptor set '{descriptorSetName}'"
        logging.error(msg)
        raise ValueError(msg)

    headers_tsv = str(row[0]).strip().rstrip('\r\n')
    # Filter out empty header tokens (in case of trailing tabs)
    descriptor_cols = [h for h in headers_tsv.split('\t') if h != '']
    if not descriptor_cols:
        msg = f"Descriptor headers are empty for descriptor set '{descriptorSetName}'"
        logging.error(msg)
        raise ValueError(msg)

    return descriptor_cols


@_project_data_reader
def get_instances(session, datasetName, descriptorSetName):
    """
    Returns a pandas DataFrame with columns:
      ID, Property, <descriptor_1>, <descriptor_2>, ...

    Behavior:
      - Strict check: if any row's descriptor value count does not match the header count,
        raises ValueError (no padding/truncation).

    Returns:
      pd.DataFrame on success

    On SQLAlchemyError:
      returns (None, None)
    """
    try:
        descriptor_cols = get_descriptor_headers(session, descriptorSetName)

        data_sql = text("""
            SELECT dp.canon_qsar_smiles, dp.qsar_property_value, dv.values_tsv
            FROM qsar_datasets.datasets d
            JOIN qsar_datasets.data_points dp ON dp.fk_dataset_id = d.id
            JOIN qsar_descriptors.descriptor_values dv ON dp.canon_qsar_smiles = dv.canon_qsar_smiles
            JOIN qsar_descriptors.descriptor_sets ds ON ds.id = dv.fk_descriptor_set_id
            WHERE d.name = :datasetName
              AND ds.name = :descriptorSetName
            ORDER BY dp.canon_qsar_smiles
        """)

        rows = []
        params = {'datasetName': datasetName, 'descriptorSetName': descriptorSetName}
        for chem_id, prop_val, values_tsv in session.execute(data_sql, params):
            vals = [] if values_tsv is None else str(values_tsv).rstrip('\r\n').split('\t')

            expected = len(descriptor_cols)
            got = len(vals)
            if got != expected:
                msg = (
                    f"Descriptor value count mismatch for ID '{chem_id}': "
                    f"expected {expected}, got {got}."
                )
                logging.error(msg)
                raise ValueError(msg)

            rows.append([chem_id, prop_val] + vals)

        columns = ['ID', 'Property'] + descriptor_cols
        df = pd.DataFrame(rows, columns=columns)

        # Convert numeric columns where possible
        to_convert = ['Property'] + descriptor_cols
        df[to_convert] = df[to_convert].apply(pd.to_numeric, errors='coerce')

        logging.debug(f"Number of datapoints: {df.shape}")
        return df

    except SQLAlchemyError:
        logging.exception("An exception was thrown!")
        return None



@_project_data_reader
def getDatapointsLookup(session, datasetName):
    """
    Returns a pandas DataFrame with columns:
      ID, Property, <descriptor_1>, <descriptor_2>, ...

    Behavior:
      - Strict check: if any row's descriptor value count does not match the header count,
        raises ValueError (no padding/truncation).

    Returns:
      pd.DataFrame on success

    On SQLAlchemyError:
      returns (None, None)
    """
    try:

        data_sql = text("""
            SELECT dp.id, dp.canon_qsar_smiles, dp.qsar_property_value
            FROM qsar_datasets.datasets d
            JOIN qsar_datasets.data_points dp ON dp.fk_dataset_id = d.id
            WHERE d.name = :datasetName
            ORDER BY dp.canon_qsar_smiles
        """)

        rows = []
        params = {'datasetName': datasetName}
        
        for fk_data_point_id, qsar_smiles, exp in session.execute(data_sql, params):
            rows.append([fk_data_point_id, qsar_smiles, exp])

        columns = ['fk_data_point_id', 'qsar_smiles',"exp"] 
        df = pd.DataFrame(rows, columns=columns)

        # Convert numeric columns where possible
        # to_convert = ['Property'] + descriptor_cols
        # df[to_convert] = df[to_convert].apply(pd.to_numeric, errors='coerce')

        logging.debug(f"Number of datapoints: {df.shape}")
        return df

    except SQLAlchemyError:
        logging.exception("An exception was thrown!")
        return None












def add_model_prediction_to_df(df, model_id, pred_name, add_squared_column=True, repository=None):
    """
    #adds model prediction as a descriptor column    
    """
    
    from model_ws_db_utilities import ModelInitializer
    import json
    from model_ws_utilities import call_do_predictions_from_df
    
    mi = ModelInitializer()
    model = mi.init_model(model_id, repository=repository) if repository is not None else mi.init_model(model_id)
    json_test_set_kow = call_do_predictions_from_df(df, model)
    test_set_kow = json.loads(json_test_set_kow)
    
    df_kow = pd.DataFrame(test_set_kow).drop(columns=['exp'], errors='ignore').rename(columns={'id':'ID', 'pred':pred_name})
# Optional: enforce column order
    df_kow = df_kow[['ID', pred_name]]
    
    if add_squared_column:
        df_kow[f'{pred_name}2'] = df_kow[pred_name] ** 2
    
# print(test_set_kow[0])
    df = df.merge(df_kow, on='ID', how='left', validate='m:1')
    
    return df


def _dataset_with_logp(dataset_name, repository=None, backend=None):
    from db.project_data_store import get_project_repository, is_mongo_repository
    session = repository if repository is not None else get_project_repository(backend=backend)
    if session is None:
        session = getSession()
    try:
        df_training, df_prediction = get_training_prediction_instances(session, dataset_name, "WebTEST-default", "RND_REPRESENTATIVE")
        pinned = session if is_mongo_repository(session) else None
        df_prediction = add_model_prediction_to_df(df_prediction, "1069", "LOGP_Martin", repository=pinned)
        df_training = add_model_prediction_to_df(df_training, "1069", "LOGP_Martin", repository=pinned)
        return df_training, df_prediction
    finally:
        if repository is None and hasattr(session, "close"):
            session.close()


def getLogKowPredictionsForDataset(repository=None, backend=None):
    return _dataset_with_logp("KOC v1 modeling", repository=repository, backend=backend)


def getBcfPredictionsForDataset(repository=None, backend=None):
    return _dataset_with_logp("exp_prop_BCF_v1_modeling", repository=repository, backend=backend)



from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
import json

def add_qsar_ready_rule_set(
    session,
    dataset_name: str,
    rule_set: str
):
    """
    Update qsar_datasets.datasets.dsstox_mapping_strategy by adding/updating
    qsarReadyRuleSet for the dataset with the given name.
    """
    sql = text("""
        SELECT dsstox_mapping_strategy
        FROM qsar_datasets.datasets
        WHERE name = :dataset_name
        LIMIT 1
    """)

    row = session.execute(sql, {"dataset_name": dataset_name}).fetchone()
    if not row:
        raise ValueError(f"Dataset not found: {dataset_name}")

    strategy = row[0]

    # If stored as JSON string, parse it
    if isinstance(strategy, str):
        strategy = json.loads(strategy)

    if not isinstance(strategy, dict):
        raise ValueError("dsstox_mapping_strategy is not a JSON object")

    # Add the new field
    strategy["qsarReadyRuleSet"] = rule_set
    
    print(dataset_name, strategy)    
    # return

    update_sql = text("""
        UPDATE qsar_datasets.datasets
        SET dsstox_mapping_strategy = :strategy
        WHERE name = :dataset_name
    """)

    session.execute(update_sql, {
        "strategy": json.dumps(strategy),
        "dataset_name": dataset_name
    })
    session.commit()

def add_qsarReadyRuleSetToDatasets():
    
    dataset_names = [
        "exp_prop_RBIODEG_RIFM_2026_08_12_CHEMREG",
        "exp_prop_RBIODEG_10_day_RIFM_2026_08_12_CHEMREG",
        "exp_prop_RBIODEG_10_day2_RIFM_2026_08_12_CHEMREG",
        "exp_prop_RBIODEG_10_day2_RIFM_2026_08_12_CHEMREG_resplit",
        "exp_prop_RBIODEG_Multiclass_RIFM_2026_08_12_CHEMREG",
        "exp_prop_RBIODEG_301F v2 modeling",
        "KOC v2 modeling",
    ]
    
    session=getSession()
    rule_set = "qsar-ready_04242025_0"
    for dataset_name in dataset_names:
        add_qsar_ready_rule_set(session, dataset_name, rule_set)


if __name__ == '__main__':
    
    # test getting the detailed property data:
    from dotenv import load_dotenv
    load_dotenv('../../personal.env')
    
    add_qsarReadyRuleSetToDatasets()
    
    # dataset_name = 'KOC v1 modeling'
    # dataset_name = 'ECOTOX_2024_12_12_96HR_Fish_LC50_v3a modeling'
    # SplittingGenerator.create_splittings(dataset_name)
    
    # ExpDataGetter.get_mapped_records_by_source(dataset_name)
    
    
    
# *************************************************************************************************
    # from util.database_utilities import getSession
    # session = getSession()
    
    # df_pv = getMappedPropertyValues(session, dataset_name)
    #
    # print('\nMapped property values:')
    # for i in range(1, 3):
    #     print_first_row(df_pv, row=i)
    #
    # print('\nMapped datapoints:')
    # df_dps = getMappedDatapoints(session, dataset_name)
    #
    # for i in range(1, 3):
    #     print_first_row(df_dps, row=i)
        
    # descriptorSetName = 'WebTEST-default'
    # df_dps = getDatapoints(session, dataset_name, descriptorSetName)
    # print_first_row(df_dps)
    # print(df_dps.shape)
    
    # df_lookup = getDatapointsLookup(session, dataset_name)
    # print_first_row(df_lookup)
    # print(df_lookup.shape)

    
    # print_first_row(df_dps, row=1)

