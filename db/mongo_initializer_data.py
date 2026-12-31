"""Mongo implementations of the legacy ModelInitializer reader interface."""
import pandas as pd
from db import mongo_model_data as models, mongo_training_data as datasets


def _dataset_name(repo, model):
    name = getattr(model, 'datasetName', None)
    if name:
        return name
    record = repo.one('qsar_models.models', {'id': int(model.modelId)}) or {}
    if record.get('dataset_name'):
        return record['dataset_name']
    dataset_id = getattr(model, 'datasetId', None)
    return (repo.one('qsar_datasets.datasets', {'id': dataset_id}) or {}).get('name') if dataset_id is not None else None


def _named(repo, table, model, name_attr, id_attr):
    name = getattr(model, name_attr, None)
    if name:
        return name
    value = getattr(model, id_attr, None)
    return (repo.one(table, {'id': value}) or {}).get('name') if value is not None else None


def _published(repo, model):
    return models.load_model(repo, model.modelId) if models._publication(repo, model.modelId) else None


def read(name, args):
    repo = args['session']
    model = args.get('model', args.get('m'))
    if model is not None and hasattr(repo, 'with_split_revision'):
        repo = repo.with_split_revision(getattr(model, '_project_split_revision', None))
    if name == 'get_model_bytes':
        return models.get_model_bytes(repo, args['model_id'])
    if name == 'get_model_statistics':
        model.modelStatistics = models.get_model_statistics(repo, model.modelId)
        return None
    if name == 'get_model_details':
        stored = _published(repo, model)
        if stored is not None:
            model.__dict__.update(stored.__dict__)
        else:
            _, metadata = models._metadata_row(repo, model.modelId)
            if metadata is not None:
                args['self'].row_to_model_details(model, metadata)
                model._project_data_version = repo.version
                model._project_split_revision = None
        return None
    if name == 'getQsarDtxcid':
        dataset = repo.one('qsar_datasets.datasets', {'name': args['datasetName']})
        if not dataset or args['qsarSmiles'] is None:
            return None
        row = repo.one('qsar_datasets.data_points', {'fk_dataset_id': dataset['id'], 'canon_qsar_smiles': args['qsarSmiles']})
        cid = row.get('qsar_dtxcid') if row else None
        return str(cid).split('|', 1)[0] if cid is not None else None
    if name == 'getDtxsid':
        cid = args['dtxcid']
        if cid is None:
            return None, None
        row = repo.one('qsar_models.dsstox_records', {'dtxcid': cid, 'fk_dsstox_snapshot_id': 1})
        return (row.get('dtxsid'), row.get('preferred_name')) if row else (None, None)
    if name == 'get_external_dataset_name':
        return getattr(model, 'external_dataset_name', None) or (repo.one('qsar_models.models', {'id': int(model.modelId)}) or {}).get('external_dataset_name')
    if name == 'get_external_dataset_description':
        existing = getattr(model, 'external_dataset_description', None)
        if existing:
            return existing
        external = read('get_external_dataset_name', args)
        return (repo.one('qsar_datasets.datasets', {'name': external}) or {}).get('description') if external else None
    if name in ('get_dsstox_records_for_dataset', 'get_dsstox_records_for_dataset_external'):
        external = name.endswith('_external')
        attribute = 'df_dsstoxRecords_external' if external else 'df_dsstoxRecords'
        stored = _published(repo, model)
        frame = getattr(stored, attribute, None)
        if frame is not None:
            setattr(model, attribute, frame.copy())
            return getattr(model, attribute)
        if external and getattr(model, '_external_source_records_unavailable', False):
            return getattr(model, 'df_dsstoxRecords_external', None)
        dataset = args.get('external_dataset_name') or (getattr(model, 'external_dataset_name', None) if external else _dataset_name(repo, model))
        frame = models._dsstox_records(repo, dataset, external=external)
        setattr(model, 'df_dsstoxRecords_external' if external else 'df_dsstoxRecords', frame)
        return frame
    if name == 'get_training_prediction_instances':
        stored = _published(repo, model)
        if stored is not None and getattr(stored, 'df_training', None) is not None and getattr(stored, 'df_prediction', None) is not None:
            model.df_training = stored.df_training.copy()
            model.df_prediction = stored.df_prediction.copy()
            model.num_training, model.num_prediction = len(model.df_training), len(model.df_prediction)
            return None
        descriptor = _named(repo, 'qsar_descriptors.descriptor_sets', model, 'descriptorSetName', 'descriptorSetId')
        splitting = _named(repo, 'qsar_datasets.splittings', model, 'splittingName', 'splittingId')
        model.df_training, model.df_prediction = datasets.get_training_prediction_instances(repo, _dataset_name(repo, model), descriptor, splitting)
        split = repo.one('qsar_datasets.splittings', {'name': splitting}) or {}
        if not model.df_training.empty:
            folds = model.df_training[['ID']].copy()
            folds['cv_fold'] = split['id'] - 1
            model.df_training = model.df_training.merge(folds, on='ID', how='left')
        model.num_training, model.num_prediction = len(model.df_training), len(model.df_prediction)
        return None
    if name == 'get_external_instances':
        stored = _published(repo, model)
        if stored is not None and getattr(stored, 'df_external', None) is not None:
            model.df_external = stored.df_external.copy()
            model.num_external = len(model.df_external)
            return None
        if not getattr(model, '_external_source_records_unavailable', False):
            model.df_external = datasets.get_external_instances(repo, model)
            model.num_external = len(model.df_external)
        return None
    if name in ('get_predictions', 'get_cv_predictions', 'get_external_predictions'):
        stored = _published(repo, model)
        external = name == 'get_external_predictions'
        if stored is not None or (external and getattr(model, '_external_source_records_unavailable', False)):
            source = stored or model
            attribute = 'df_preds_external' if external else ('df_preds_training_cv' if name == 'get_cv_predictions' else 'df_preds_test')
            frame = getattr(source, attribute, None)
            if frame is not None and (name != 'get_predictions' or args['split_num'] == 1):
                return frame.copy()
            if name == 'get_predictions' and args['split_num'] == 0 and getattr(source, 'df_training', None) is not None:
                return pd.DataFrame({'id': source.df_training['ID'], 'exp': source.df_training['Property'], 'pred': source.do_predictions(source.df_training)})
            return pd.DataFrame(columns=['id', 'exp', 'pred'] + (['cv_fold'] if name == 'get_cv_predictions' else []))
        if external:
            return models._predictions(repo, model.modelId, args.get('external_dataset_name') or getattr(model, 'external_dataset_name', None), [43], require_membership=False)
        if name == 'get_cv_predictions':
            splits = [row['id'] for row in repo.rows('qsar_datasets.splittings') if str(row.get('name', '')).startswith('RND_REPRESENTATIVE_CV')]
            return models._predictions(repo, model.modelId, _dataset_name(repo, model), splits, cv=True)
        return models._predictions(repo, model.modelId, _dataset_name(repo, model), [args['fk_splitting_id']], split_num=args['split_num'])
    raise ValueError('Unsupported Mongo model reader')
