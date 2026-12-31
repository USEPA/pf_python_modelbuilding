import logging

import pypmml

from models import df_utilities as dfu
from models import ModelBuilder as mb

from models import EmbeddingFromImportance as efi
from models import genetic_optimizer as go
from models import genetic_optimizer_sklearn as go2


import time as time
import numpy as np
import pandas as pd
from flask import abort
import requests

from sklearn2pmml.pipeline import PMMLPipeline as PMMLPipeline
# from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from model_registry import models
# from models.case_studies.run_model_building import run_dataset

# from xgboost.testing.ranking import run_ranking_categorical
# from models.runGA import qsar_method



from utils import timer
from pandas.core.dtypes.common import is_categorical_dtype


def get_stored_model(model_id):
    """Resolve database model IDs and retain locally initialized named models."""
    if model_id is None:
        return None
    if str(model_id).isdecimal():
        # The initializer handles permanent Mongo storage, the in-process cache,
        # and explicit source-version pins. Named upload IDs remain local.
        from model_ws_db_utilities import ModelInitializer

        return ModelInitializer().init_model(str(model_id))
    return models.get(model_id)


def get_model_info(qsar_method):
    """Returns a short, generic description for each QSAR method"""
    qsar_method = qsar_method.lower()

    if qsar_method == 'rf':
        return 'sklearn implementation of random forest ' \
               '(https://scikit-learn.org/stable/modules/generated/' \
               'sklearn.ensemble.RandomForestClassifier.html)'
    elif qsar_method == 'svm':
        return 'sklearn implementation of SVM using NuSVR for regression' \
               ' or SVC for classification ' \
               '(https://scikit-learn.org/stable/modules/svm.html),' \
               ' no applicability domain'
    elif qsar_method == 'dnn':
        return 'tensorflow/keras implementation of DNN'
    elif qsar_method == 'xgb':
        return 'python implementation of extreme gradient boosting ' \
               '(https://xgboost.readthedocs.io/en/latest/get_started.html)'
    elif qsar_method == 'knn':
        return 'sklearn implementation of KNN ' \
               '(https://scikit-learn.org/stable/modules/generated/' \
               'sklearn.neighbors.KNeighborsClassifier.html)'
    else:
        return qsar_method + ' not implemented'


# def call_build_model_with_preselected_descriptors(qsar_method, training_tsv, remove_log_p_descriptors, use_pmml_pipeline,
#                                                   scale_features, descriptor_names_tsv=None,
#                                                   n_jobs=8):
#     """Loads TSV training data into a pandas DF and calls the appropriate training method"""
#
#     df_training = dfu.load_df(training_tsv)
#     qsar_method = qsar_method.lower()
#
#     model = instantiateModel(df_training, n_jobs, qsar_method, remove_log_p_descriptors, use_pmml_pipeline=use_pmml_pipeline, scale_features=scale_features)
#
#     if not model:
#         abort(404, qsar_method + ' not implemented')
#
#     model.build_model(use_pmml_pipeline=use_pmml_pipeline, scale_features=scale_features,
#                       descriptor_names=descriptor_names_tsv)
#     # Returns trained model:
#     return model

def call_build_model_with_preselected_descriptors(qsar_method, training_tsv, prediction_tsv, remove_log_p, use_pmml_pipeline,
                                                  scale_features, descriptor_names_tsv=None,
                                                  n_jobs=8,filterColumnsInBothSets=True):
    """Loads TSV training data into a pandas DF and calls the appropriate training method"""

    df_training = dfu.load_df(training_tsv)
    logging.debug('training shape=', df_training.shape)
    df_prediction = dfu.load_df(prediction_tsv)

    if filterColumnsInBothSets:
        df_training = dfu.filter_columns_in_both_sets(df_training, df_prediction)
        logging.debug('training shape after removing bad descriptors in both sets=', df_training.shape)

    qsar_method = qsar_method.lower()


    model = instantiateModel(df_training, n_jobs, qsar_method, remove_log_p, use_pmml_pipeline=use_pmml_pipeline, scale_features=scale_features)

    if not model:
        abort(404, qsar_method + ' not implemented')

    model.build_model(use_pmml_pipeline=use_pmml_pipeline, scale_features=scale_features,
                      descriptor_names=descriptor_names_tsv)
    # Returns trained model:
    return model


def call_build_model_with_preselected_descriptors_from_df(params, df_training, df_prediction, cv=None, 
                                                          descriptor_names_tsv=None, filterColumnsInBothSets=True):
    """Loads TSV training data into a pandas DF and calls the appropriate training method"""

    
    logging.debug('training shape='+ str(df_training.shape))
    

    if filterColumnsInBothSets:
        df_training = dfu.filter_columns_in_both_sets(df_training, df_prediction)
        logging.debug('training shape after removing bad descriptors in both sets='+str(df_training.shape))

    qsar_method = params.qsar_method.lower()


    model = instantiateModel(df_training, params.n_threads, qsar_method, params.remove_log_p_descriptors, 
                             use_pmml_pipeline=params.use_pmml_pipeline, 
                             scale_features=params.scale_features)

    if hasattr(params, 'logp_columns') and params.logp_columns:
        model.logp_columns = list(params.logp_columns)

    if params.hyperparameter_grid:
        model.hyperparameter_grid=params.hyperparameter_grid
        
        
    # print(json.dumps(model.hyperparameter_grid,indent=4))

    if not model:
        abort(404, qsar_method + ' not implemented')

    model.build_model(use_pmml_pipeline=params.use_pmml_pipeline, 
                      scale_features=params.scale_features, cv=cv, 
                      descriptor_names=descriptor_names_tsv)
    # Returns trained model:
    return model

def call_cross_validate(qsar_method, cv_training_tsv, cv_prediction_tsv, descriptor_names_tsv, use_pmml_pipeline,
                        remove_log_p=False, hyperparameters={}, n_jobs=8):
    """Loads TSV training data into a pandas DF and calls the appropriate training method"""
    # print(qsar_method, remove_log_p_descriptors, params, n_jobs, descriptor_names_tsv)

    # print(cv_training_tsv)
    # print('\n')
    # print(cv_prediction_tsv)


    df_training = dfu.load_df(cv_training_tsv)
    logging.debug('training shape=', df_training.shape)
    df_prediction = dfu.load_df(cv_prediction_tsv)
    df_training = dfu.filter_columns_in_both_sets(df_training, df_prediction)


    qsar_method = qsar_method.lower()

    model = instantiateModel(df_training, n_jobs, qsar_method, remove_log_p, use_pmml_pipeline=use_pmml_pipeline)

    if not model:
        abort(404, qsar_method + ' not implemented')

    # Returns trained model
    model.build_cv_model(use_pmml_pipeline=use_pmml_pipeline, descriptor_names=descriptor_names_tsv,
                         params=hyperparameters)

    df_prediction = dfu.load_df(cv_prediction_tsv)
    predictions = model.do_predictions(df_prediction)

    pred_ids = np.array(df_prediction[df_prediction.columns[0]])
    pred_labels = np.array(df_prediction[df_prediction.columns[1]])

    if predictions is None:
        return None

    # Pulls together IDs, exp vals, and predictions into JSON format
    results = pd.DataFrame(np.column_stack([pred_ids, pred_labels, predictions]), columns=['id', 'exp', 'pred'])
    results_json = results.to_json(orient='records')
    return results_json


def instantiateModel(df_training, n_jobs, qsar_method, remove_log_p, use_pmml_pipeline=False,
                     scale_features=False):
    logging.debug('Instantiating ' + qsar_method.upper() + ' model in model builder, num_jobs=' + str(
        n_jobs) + ', remove_log_p_descriptors=' + str(remove_log_p))

    model = None

    if qsar_method == 'svm':
        model = mb.SVM(df_training, remove_log_p, n_jobs)
    elif qsar_method == 'rf':
        model = mb.RF(df_training, remove_log_p, n_jobs)
    elif qsar_method == 'xgb':
        model = mb.XGB(df_training, remove_log_p, n_jobs)
    elif qsar_method == 'lgb':
        model = mb.LGB(df_training, remove_log_p, n_jobs)
    elif qsar_method == 'knn':
        model = mb.KNN(df_training, remove_log_p, n_jobs)
    elif qsar_method == 'reg': 
        model = mb.REG(df_training, remove_log_p, n_jobs)    
    elif qsar_method == 'gcm':
        model = mb.GCM(df_training, remove_log_p, n_jobs)    
    elif qsar_method == 'las':
        model = mb.LAS(df_training, remove_log_p, n_jobs)
    # elif qsar_method == 'dnn':
    #     model = dnn.Model(df_training, remove_log_p_descriptors)
    elif qsar_method == "huber":
        model = mb.HUBER(df_training, remove_log_p, n_jobs)
    elif qsar_method == "ransac":
        model = mb.RANSAC(df_training, remove_log_p, n_jobs)
    elif qsar_method == "theil_sen":
        model = mb.THEIL_SEN(df_training, remove_log_p, n_jobs)
    else:
        pass
        # 404 NOT FOUND if requested QSAR method has not been implemented
    
    if dfu.isBinary(df_training):
        model.num_categories = 2
        model.is_binary = True
    elif dfu.isTernary(df_training):
        model.num_categories = 3
        model.is_binary = True
    else:
        model.num_categories = None # TODO: Is this the correct way to handle non-categorical models?
        model.is_binary = False
    
    model.use_pmml = use_pmml_pipeline
                
    obj = mb.model_registry_model_obj(qsar_method, model.is_binary, model.num_categories)
                                      

    # TODO: see if always including the StandardScaler works properly
    # if use_pmml_pipeline is False or scale_features:
    #     model.model_obj = PMMLPipeline([('standardizer', StandardScaler()), ('estimator', obj)])
    # else:
    #     model.model_obj = PMMLPipeline([('estimator', obj)])
    needs_scaling = should_scale_model(qsar_method)

    if needs_scaling or scale_features:
        model.model_obj = PMMLPipeline(
            [
                ("standardizer", StandardScaler()),
                ("estimator", obj)
            ]
        )
    else:
        model.model_obj = PMMLPipeline(
            [
                ("estimator", obj)
            ]
        )

    # print(model.get_model_description())
    return model



def instantiateModelForPrediction(qsar_method, is_binary, pmml_file_path, use_sklearn2pmml):
    logging.debug('instantiateModel2 ' + qsar_method.upper() + ' model in model builder')

    model = None

    if qsar_method == 'svm':
        model = mb.SVM()
    elif qsar_method == 'rf':
        model = mb.RF()
    elif qsar_method == 'xgb':
        model = mb.XGB()
    elif qsar_method == 'knn':
        model = mb.KNN()
    elif qsar_method == 'reg':
        model = mb.REG()
    # elif qsar_method == 'dnn':
    #     model = dnn.Model(df_training, remove_log_p_descriptors)
    else:
        pass
        # 404 NOT FOUND if requested QSAR method has not been implemented
    model.is_binary = is_binary

    print('Setting model from pmml file')
    t1 = time.time()

    if use_sklearn2pmml:
        model.set_model_obj_pmml_for_prediction(qsar_method=qsar_method, pmml_file_path=pmml_file_path)
        if is_binary and qsar_method == 'rf':
            # The PMML reader imports ScoreDistribution record counts. Modern
            # sklearn trees expect class proportions in their stored values.
            for estimator in model.model_obj.estimators_:
                values = estimator.tree_.value
                totals = values.sum(axis=-1, keepdims=True)
                np.divide(values, totals, out=values, where=totals != 0)
    else:
        model.model_obj = pypmml.Model.fromFile(pmml_file_path)
    t2 = time.time()

    print('Done in ', (t2 - t1), ' secs')

    # import pickle
    # with open('model.pickle', 'wb') as handle:
    #     pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
    #
    # t3 = time.time()
    # with open('model.pickle', 'rb') as handle:
    #     model2 = pickle.load(handle)
    # t4 = time.time()
    # print('Loaded from pickle file in ', (t4 - t3), ' secs')

    print(model.get_model_description())
    return model


def call_build_embedding_ga(qsar_method, training_tsv, prediction_tsv, remove_log_p,
                            num_generations, num_optimizers, num_jobs, n_threads, descriptor_coefficient, max_length,
                            threshold, use_wards, run_rfe, run_sfs=True):
    """Loads TSV training data into a pandas DF and calls the appropriate training method"""
    df_training = dfu.load_df(training_tsv)
    df_prediction = dfu.load_df(prediction_tsv)
    df_training = dfu.filter_columns_in_both_sets(df_training, df_prediction)
    print('training shape=', df_training.shape)

    qsar_method = qsar_method.lower()

    ga_model = instantiateModel(df_training=df_training, n_jobs=n_threads, qsar_method=qsar_method,
                                 remove_log_p=remove_log_p, use_pmml_pipeline=False)
    
    go.NUM_GENERATIONS = num_generations
    go.NUM_OPTIMIZERS = num_optimizers
    go.NUM_JOBS = num_jobs
    go.DESCRIPTOR_COEFFICIENT = descriptor_coefficient
    go.MAXIMUM_LENGTH = max_length
    go.THRESHOLD = threshold

    t1 = time.time()
    
    #TODO update to use modern library for GA (eg. go2)
    descriptor_names = go.runGA(df_training, ga_model, use_wards, remove_log_p_descriptors=remove_log_p)

    from models.EmbeddingFromImportance import perform_iterative_recursive_feature_elimination as run_rfe_it
    from models.EmbeddingFromImportance import perform_iterative_sequential_feature_selection as run_sfs_it

    if run_rfe:
        run_rfe_it(ga_model,df_training=df_training, n_threads=n_threads)

    if run_sfs:
        run_sfs_it(ga_model,df_training=df_training)


    # embedding = json.dumps(descriptor_names)
    # print('embedding='+embedding)

    t2 = time.time()
    timeMin = (t2 - t1) / 60
    return descriptor_names, timeMin



def call_build_embedding_ga_db(df_training, df_prediction, gap, cv=None):
    """Loads TSV training data into a pandas DF and calls the appropriate training method"""
        
    df_training = dfu.filter_columns_in_both_sets(df_training, df_prediction)
    qsar_method = gap.qsar_method.lower()

    model = instantiateModel(df_training=df_training, n_jobs=gap.n_threads, qsar_method=qsar_method,
                                 remove_log_p=gap.remove_log_p_descriptors, use_pmml_pipeline=False)
    
    if gap.hyperparameter_grid:
        model.hyperparameter_grid=gap.hyperparameter_grid
    
    t1 = time.time()
    
    # print(go.NUM_GENERATIONS)
                
    # descriptor_names = go2.runGA(df_training=df_training, model=model, params=gap)
    descriptor_names = list(go2.runGA_2_stage(df_training=df_training, model=model, params=gap, cv=cv))
    
    model.embedding = descriptor_names
    
    logging.info(f"embedding from GA ({len(model.embedding)} descriptors): {model.embedding}")

    from models.EmbeddingFromImportance import perform_iterative_recursive_feature_elimination as run_rfe_it
    from models.EmbeddingFromImportance import perform_iterative_sequential_feature_selection as run_sfs_it

    if gap.run_rfe:
        run_rfe_it(model,df_training,gap.n_threads, n_steps=1, cv=5 if cv is None else cv)
        logging.info(f"embedding after iterative RFE ({len(model.embedding)} descriptors): {model.embedding}")


    if gap.run_sfs:
        run_sfs_it(model=model, df_training=df_training, cv=5 if cv is None else cv, descriptor_coefficient=gap.descriptor_coefficient, alpha=gap.alpha)
        logging.info(f"embedding after SFS ({len(model.embedding)} descriptors): {model.embedding}")


    # embedding = json.dumps(descriptor_names)
    # print('embedding='+embedding)

    t2 = time.time()
    timeMin = (t2 - t1) / 60
    return model.embedding, timeMin



def call_build_embedding_importance(qsar_method, training_tsv, prediction_tsv, remove_log_p_descriptors, n_threads,
                                    num_generations, use_permutative, run_rfe, fraction_of_max_importance,
                                    min_descriptor_count, max_descriptor_count, use_wards,
                                    remove_fragment_descriptors=False, remove_acnt_descriptors=False):
    """Generates importance based embedding"""

    df_training = dfu.load_df(training_tsv)
    logging.debug('in call_build_embedding_importance, df_training.shape',df_training.shape)
    df_prediction = dfu.load_df(prediction_tsv)
    logging.debug('in call_build_embedding_importance, df_prediction.shape',df_prediction.shape)
    
    
    return call_build_embedding_importance_from_df(
        qsar_method=qsar_method, df_training=df_training, df_prediction=df_prediction,
        remove_log_p_descriptors=remove_log_p_descriptors,
        remove_fragment_descriptors=remove_fragment_descriptors,
        remove_acnt_descriptors=remove_acnt_descriptors,
        n_threads=n_threads, num_generations=num_generations,
        use_permutative=use_permutative, run_rfe=run_rfe,
        fraction_of_max_importance=fraction_of_max_importance,
        min_descriptor_count=min_descriptor_count, max_descriptor_count=max_descriptor_count,
        use_wards=use_wards,
    )



# def call_build_embedding_group_contribution_from_df(df_training, min_count):
#     train_column_names = dfu.prepare_gcm_instances(df_training, min_count)
#     return train_column_names


def call_build_embedding_importance_from_df(qsar_method, df_training, df_prediction, remove_log_p_descriptors, 
                                            remove_fragment_descriptors,remove_acnt_descriptors,
                                            n_threads, num_generations, use_permutative, run_rfe, fraction_of_max_importance,
                                    min_descriptor_count, max_descriptor_count, use_wards, hyperparameter_grid = None,
                                    run_sfs=False, cv=5, descriptor_coefficient=0.002, alpha=0.7,
                                    n_min=2, n_max=20):
    """Generates importance based embedding"""


    # print('in call_build_embedding_importance, df_training.shape',df_training.shape)
    # print('in call_build_embedding_importance, df_prediction.shape',df_prediction.shape)

    df_training = dfu.filter_columns_in_both_sets(df_training, df_prediction)
    
    # print('in call_build_embedding_importance, df_training.shape2',df_training.shape)

    model = instantiateModel(df_training=df_training, n_jobs=n_threads, qsar_method=qsar_method,
                                 remove_log_p=remove_log_p_descriptors, use_pmml_pipeline=False)
    
    if hyperparameter_grid:
        model.hyperparameter_grid = hyperparameter_grid
    
    

    t1 = time.time()

    efi.generateEmbedding(model, df_training, df_prediction, remove_log_p_descriptors=remove_log_p_descriptors,
                          remove_fragment_descriptors=remove_fragment_descriptors, remove_acnt_descriptors=remove_acnt_descriptors,
                          num_generations=num_generations, n_threads=n_threads, use_permutative=use_permutative,
                          fraction_of_max_importance=fraction_of_max_importance,
                          min_descriptor_count=min_descriptor_count, max_descriptor_count=max_descriptor_count,
                          use_wards=use_wards)

    logging.info(f"After importance FS, {len(model.embedding)} descriptors: {model.embedding}")

    if run_rfe: #Not can't be used for knn        
        # efi.perform_recursive_feature_elimination(model=model, df_training=df_training, n_threads=n_threads,n_steps=1)
        # print('After RFE, ', len(model.embedding), "descriptors", model.embedding)
        efi.perform_iterative_recursive_feature_elimination(model, df_training, n_threads, n_steps=1,cv=cv)
        logging.info(f"After RFE, {len(model.embedding)} descriptors: {model.embedding}")

    
    if run_sfs:
        
        # efi.perform_sequential_feature_selection(model=model, df_training=df_training, n_features_to_select=n_features_to_select)
        efi.perform_iterative_sequential_feature_selection(model=model, df_training=df_training, cv=cv, descriptor_coefficient=descriptor_coefficient, alpha=alpha, n_min=n_min, n_max=n_max)
        logging.info(f"After SFS, {len(model.embedding)} descriptors: {model.embedding}")

    # Fit final model using final embedding:
    # train_ids, train_labels, train_features, train_column_names = \
    #     dfu.prepare_instances2(df_training, model.embedding, False)
    # model.model_obj.fit(train_features, train_labels)  # train the model
    # # model.embedding = train_column_names # just in case the order changed but shouldnt matte
    #
    # # Run calcs on test set to see how well embedding did:
    #
    # if df_prediction.shape[0] != 0:
    #     print("Final results for embedded model:")
    #     score = model.do_predictions(df_prediction, return_score=True)

    t2 = time.time()
    timeMin = (t2 - t1) / 60

    # Returns embedding results:
    return model.embedding, timeMin

def call_build_embedding_lasso(qsar_method, training_tsv, prediction_tsv, remove_log_p_descriptors, n_threads,run_rfe):
    """Generates importance based embedding"""

    print('enter call_build_embedding_lasso')
    df_training = dfu.load_df(training_tsv)
    print('in call_build_embedding_importance, df_training.shape',df_training.shape)

    df_prediction = dfu.load_df(prediction_tsv)
    df_training = dfu.filter_columns_in_both_sets(df_training, df_prediction)
    # print(df_training.shape)

    t1 = time.time()

    model = call_build_model_with_preselected_descriptors(qsar_method=qsar_method,
                                                              training_tsv=training_tsv, prediction_tsv=prediction_tsv,
                                                              remove_log_p=remove_log_p_descriptors,
                                                              use_pmml_pipeline=False,
                                                              scale_features=True,
                                                              descriptor_names_tsv=None,
                                                              n_jobs=n_threads)

    clf = model.model_obj.steps[1][1]
    coef = clf.coef_
    desc = model.model_obj.feature_names_in_
    res = pd.DataFrame(np.column_stack([desc, coef]), columns=['desc', 'coef'])
    res2 = res.loc[(res['coef'] != 0.0)]

    # print(res)
    # print(res.shape)
    # print('')
    # print(res2)
    # print(res2.shape)
    # res2_list = ', '.join(res2['desc'].astype(str))
    # embedding=res2_list
    model.embedding = list(res2['desc'])

    print('before rfe, embedding size=',len(model.embedding))

    if run_rfe:
        # efi.perform_recursive_feature_elimination(model=model, df_training=df_training, n_threads=n_threads,n_steps=1)
        # print('After RFE, ', len(model.embedding), "descriptors", model.embedding)

        embedding_old = model.embedding
        while True:  # need to get more aggressive (remove 2 at a time) since first RFE didnt remove enough
            efi.perform_recursive_feature_elimination(model=model, df_training=df_training, n_threads=n_threads,
                                                      n_steps=1)
            print('After RFE iteration, ', len(model.embedding), "descriptors", model.embedding)
            if len(model.embedding) == len(embedding_old):
                break
            embedding_old = model.embedding


    # Fit final model using final embedding:
    train_ids, train_labels, train_features, train_column_names = \
        dfu.prepare_instances2(df_training, model.embedding, False)
    model.model_obj.fit(train_features, train_labels)  # train the model

    clf = model.model_obj.steps[1][1]
    coef = clf.coef_

    desc = model.model_obj.feature_names_in_
    res = pd.DataFrame(np.column_stack([desc, coef]), columns=['desc', 'coef'])
    res2 = res.loc[(res['coef'] != 0.0)]

    # res2_list = ', '.join(res2['desc'].astype(str))
    # embedding=res2_list
    model.embedding = list(res2['desc'])

    # Run calcs on test set to see how well embedding did:
    # if df_prediction.shape[0] != 0:
    #     print("Final results for embedded model:")
    #     score = model.do_predictions(df_prediction, return_score=True)

    t2 = time.time()
    timeMin = (t2 - t1) / 60
    descriptor_names = model.embedding
    # Returns embedding results:
    return descriptor_names, timeMin

def api_call_init(qsar_method, model_string, details, url_host, model_id):
    url = url_host + 'models/' + qsar_method + '/init'

    # print(model_string)
    # print(len(bytes(model_string, 'utf-8')))

    data = details
    data['model_id'] = model_id

    print(data)

    data['model'] = model_string  # store pmml string model in the payload

    # payload = {'request': json.dumps(data)}
    # print(data)
    # files = {'model': ('model.pmml', bytes(model_string, 'utf-8'))}
    # r = requests.post(url=url, data=data, files=files, timeout=999999)

    r = requests.post(url=url, json=data, timeout=999999)

    return r.text


def api_call_info(qsar_method, url_host):
    url = url_host + 'models/' + qsar_method + '/info'
    # print(url)
    r = requests.get(url=url, timeout=999999)
    # print(r.text)
    return r.text


def api_call_details(url_host, model_id):
    url = url_host + 'models/' + str(model_id)
    # print(url)
    r = requests.get(url=url, timeout=999999)
    # print(r.text)
    return r.text


def api_call_predict(url_host, prediction_tsv, model_id):
    url = url_host + 'models/predict'
    # print(url)

    data = {'model_id': model_id,
            'prediction_tsv': prediction_tsv}

    r = requests.post(url=url, data=data, timeout=999999)
    # print(r.text)
    return r.text


def api_call_build_embedding_ga(qsar_method, training_tsv, prediction_tsv, remove_log_p, n_threads, num_generations,
                                num_optimizers,
                                num_jobs, descriptor_coefficient, max_length, threshold, use_wards, urlHost):
    data = {'qsar_method': qsar_method,
            'training_tsv': training_tsv,
            'prediction_tsv': prediction_tsv,
            'remove_log_p_descriptors': remove_log_p,
            'n_threads': n_threads,
            'num_generations': num_generations,
            'num_optimizers': num_optimizers,
            'descriptor_coefficient': descriptor_coefficient,
            'threshold': threshold,
            'max_length': max_length,
            'num_jobs': num_jobs,
            'use_wards': use_wards}

    # print(data)

    url = urlHost + 'models/' + qsar_method + '/embedding'

    # print(url)
    # sending post request and saving response as response object
    r = requests.post(url=url, data=data, timeout=999999)
    # print(r.text)
    return r.text


def api_call_build_with_preselected_descriptors(qsar_method, training_tsv, remove_log_p, num_jobs, embedding_tsv,
                                                model_id, url_host):
    data = {'training_tsv': training_tsv,
            'remove_log_p_descriptors': remove_log_p,
            'num_jobs': num_jobs,
            'embedding_tsv': embedding_tsv,
            'model_id': model_id}

    # print(data)
    url = url_host + 'models/' + qsar_method + '/train'

    # print(url)
    # sending
    # post request and saving response as response object
    r = requests.post(url=url, data=data, timeout=999999)
    # print(r.text)
    return r.text


# def call_build_model_with_preselected_descriptors(qsar_method, training_tsv, remove_log_p_descriptors, descriptor_names_tsv,
#                                                   model_id):
#     """Loads TSV training data into a pandas DF and calls the appropriate training method"""
#
#     df_training = dfu.load_df(training_tsv)
#
#     qsar_method = qsar_method.lower()
#
#     model = None
#     if qsar_method == 'rf':
#         model = rf.Model(df_training, remove_log_p_descriptors, 30, model_id)
#     elif qsar_method == 'knn':
#         model = knn.Model(df_training, remove_log_p_descriptors, model_id)
#     elif qsar_method == 'xgb':
#         model = xgb.Model(df_training, remove_log_p_descriptors, model_id)
#     elif qsar_method == 'svm':
#         model = svm.Model(df_training, remove_log_p_descriptors, 30, model_id)
#     else:
#         # 404 NOT FOUND if requested QSAR method has not been implemented
#         abort(404, qsar_method + ' not implemented with preselected descriptors')
#
#     # Returns trained model
#     model.build_model_with_preselected_descriptors(descriptor_names_tsv)
#     return model



def call_generate_plot(training_tsv, prediction_tsv, model, model_name, plot_type):
    df_training = dfu.load_df(training_tsv)
    df_prediction = dfu.load_df(prediction_tsv)
    return model.create_plot(df_training, df_prediction, model_name, plot_type)



def call_do_predictions(prediction_tsv, model):
    """Loads TSV prediction data into a pandas DF, stores IDs and exp vals,
    and calls the appropriate prediction method"""

    # print('prediction_tsv',prediction_tsv)

    if isinstance(prediction_tsv, pd.DataFrame):
        df_prediction = prediction_tsv
    elif isinstance(prediction_tsv, str):
        df_prediction = dfu.load_df(prediction_tsv)
    else:
        raise Exception('prediction_tsv must be a pandas DF or a string with TSV data')

    pred_ids = np.array(df_prediction[df_prediction.columns[0]])
    pred_labels = np.array(df_prediction[df_prediction.columns[1]])
    predictions = model.do_predictions(df_prediction)

    if predictions is None:
        return None

    # Pulls together IDs, exp vals, and predictions into JSON format

    # print('pred_ids',pred_ids)

    results = pd.DataFrame(np.column_stack([pred_ids, pred_labels, predictions]), columns=['id', 'exp', 'pred'])
    results_json = results.to_json(orient='records')
    
    print(results_json)
    
    return results_json


# @timer
def call_do_predictions_from_df(df_prediction, model):
    """Loads TSV prediction data into a pandas DF, stores IDs and exp vals,
    and calls the appropriate prediction method"""

    # print('prediction_tsv',prediction_tsv)

    pred_ids = np.array(df_prediction[df_prediction.columns[0]])
    pred_labels = np.array(df_prediction[df_prediction.columns[1]])
    predictions = model.do_predictions(df_prediction)

    # print(predictions)
    # print(pred_labels)

    if predictions is None:
        return None

    # Pulls together IDs, exp vals, and predictions into JSON format

    # print('pred_ids',pred_ids)

    results = pd.DataFrame(np.column_stack([pred_ids, pred_labels, predictions]), columns=['id', 'exp', 'pred'])
    results_json = results.to_json(orient='records')
    return results_json

def call_do_predictions_to_df(prediction_tsv, model):
    """Loads TSV prediction data into a pandas DF, stores IDs and exp vals,
    and calls the appropriate prediction method"""
    df_prediction = dfu.load_df(prediction_tsv)
    pred_ids = np.array(df_prediction[df_prediction.columns[0]])
    pred_labels = np.array(df_prediction[df_prediction.columns[1]])
    predictions = model.do_predictions(df_prediction)
    if predictions is None:
        return None
    results = pd.DataFrame(np.column_stack([pred_ids, pred_labels, predictions]), columns=['id', 'exp', 'pred'])
    return results


def get_model_details(m):
    """Returns detailed description of models, with version and parameter info, for each QSAR method"""
    description = m.get_model_description()
    if description:
        return description
    else:
        # 404 NOT FOUND if requested QSAR method has not been implemented
        abort(404, 'details for m not available')


def should_scale_model(qsar_method: str) -> bool:
    return qsar_method in {
        "svm", "knn", "las", "huber", "ransac", "theil_sen", "reg", "gcm"
    }


def apply_outlier_filter(
    df: pd.DataFrame,
    columns=None,
    methods=None,
    target_col: str = "Property",
    trim_mode: str = "remove",
    iqr_k: float = 1.5,
    hampel_k: float = 3.0,
    robust_z_thresh: float = 3.5,
    esd_alpha: float = 0.05,
    esd_max_outliers: int = 10,
    min_rows: int = 8,
):
    """
    Minimal reusable outlier filter for training data.

    Parameters
    ----------
    df : DataFrame
        Input dataframe.
    columns : list[str] | None
        Columns to test. If None, uses [target_col].
    methods : list[str] | None
        Supported: ['iqr', 'hampel', 'robust_z', 'esd'].
        More can be added later.
    target_col : str
        Default label column.
    trim_mode : str
        'remove' or 'flag' or 'winsorize' (winsorize can be added later).
    iqr_k : float
        IQR multiplier.
    hampel_k : float
        MAD multiplier.
    robust_z_thresh : float
        Threshold for robust z-score.
    esd_alpha : float
        Significance level for generalized ESD.
    esd_max_outliers : int
        Max outliers for ESD.
    min_rows : int
        Skip expensive tests if too few rows.

    Returns
    -------
    df_out : DataFrame
        Filtered or flagged dataframe.
    report : DataFrame
        Row-level summary with boolean flags and reasons.
    """

    if df is None or df.empty:
        return df, pd.DataFrame()

    df_out = df.copy()

    if methods is None:
        methods = ["iqr"]

    if columns is None:
        columns = [target_col]

    # Keep only columns that exist and are numeric-ish
    columns = [c for c in columns if c in df_out.columns]
    if len(columns) == 0:
        return df_out, pd.DataFrame()

    # Build report frame
    report = pd.DataFrame(index=df_out.index)
    report["is_outlier"] = False
    report["outlier_reason"] = ""

    def _mark(mask, reason):
        nonlocal report
        report.loc[mask, "is_outlier"] = True
        report.loc[mask, "outlier_reason"] = (
            report.loc[mask, "outlier_reason"].astype(str).replace("nan", "")
            + ("; " if reason else "") + reason
        )

    for col in columns:
        x = pd.to_numeric(df_out[col], errors="coerce")
        valid = x.dropna()
        if len(valid) < min_rows:
            continue

        if "iqr" in methods:
            q1 = valid.quantile(0.25)
            q3 = valid.quantile(0.75)
            iqr = q3 - q1
            lo = q1 - iqr_k * iqr
            hi = q3 + iqr_k * iqr
            mask = (x < lo) | (x > hi)
            _mark(mask.fillna(False), f"iqr:{col}")

        if "hampel" in methods:
            med = valid.median()
            mad = np.median(np.abs(valid - med))
            if mad > 0:
                scale = 1.4826 * mad
                lo = med - hampel_k * scale
                hi = med + hampel_k * scale
                mask = (x < lo) | (x > hi)
                _mark(mask.fillna(False), f"hampel:{col}")

        if "robust_z" in methods:
            med = valid.median()
            mad = np.median(np.abs(valid - med))
            if mad > 0:
                rz = 0.6745 * (x - med) / mad
                mask = rz.abs() > robust_z_thresh
                _mark(mask.fillna(False), f"robust_z:{col}")

        if "esd" in methods:
            # Minimal placeholder ESD:
            # conservative first version = flag by robust z on the target column
            # Replace with full generalized ESD later.
            if col == target_col and len(valid) >= min_rows:
                med = valid.median()
                mad = np.median(np.abs(valid - med))
                if mad > 0:
                    rz = 0.6745 * (x - med) / mad
                    mask = rz.abs() > robust_z_thresh
                    _mark(mask.fillna(False), f"esd_proxy:{col}")

    if trim_mode == "flag":
        return pd.concat([df_out, report], axis=1), report

    if trim_mode == "remove":
        df_out = df_out.loc[~report["is_outlier"]].copy()
        return df_out, report

    # future extension point for winsorize
    return df_out, report
