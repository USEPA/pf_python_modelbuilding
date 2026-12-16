
"""
Flask webservice to build QSAR models with a variety of modeling strategies (RF, SVM, DNN, XGB...more to come?)
Run with Python 3.9 to avoid problems with parallelizing RF (bug in older versions of joblib backing sklearn)
@author: TMARTI02 (Todd Martin) - RF, base webservice code, predictions for new chemicals and reports
@author: GSincl01 (Gabriel Sinclair) - SVM (based on work by CRupakhe), XGB, refactored webservice code
@author: cramslan (Christian Ramsland) - DNN
Repository created 05/21/2021
"""

from flask import request, abort, Flask, send_file, jsonify

import json
import logging
import os
import pickle
import gzip
import tempfile

from dotenv import load_dotenv
load_dotenv('personal.env')

_mongo_data = os.getenv("PREDICTOR_DATA_BACKEND", "mongo").lower() == "mongo"
os.environ.setdefault("PREDICTOR_MODEL_ARTIFACT_CACHE_ENABLED", "true" if _mongo_data else "false")
os.environ.setdefault("MODEL_ARTIFACT_CACHE_ENABLED", "true" if _mongo_data else "false")
os.environ.setdefault("PREDICTOR_MODEL_POSTGRES_FALLBACK_ENABLED", "false" if _mongo_data else "true")
os.environ.setdefault("MODEL_POSTGRES_FALLBACK_ENABLED", "false" if _mongo_data else "true")
os.environ.setdefault("MONGO_CACHE_ENABLED", "true" if _mongo_data else "false")

from model_ws_db_utilities import ModelPredictor, ModelInitializer

# why not make the following methods part of a Utility class then call methods from instance of it?
from model_ws_utilities import get_model_info, call_build_model_with_preselected_descriptors, models, \
    call_build_embedding_ga, call_build_embedding_importance, call_build_embedding_lasso, call_cross_validate, \
    call_do_predictions, instantiateModelForPrediction, get_model_details, call_generate_plot, get_stored_model

from db.project_data_store import ProjectDataUnavailableError
from db.model_cache import ModelArtifactCacheUnavailableError
from model_service_common.sentry import capture_model_exception, init_sentry, model_scope

from applicability_domain import applicability_domain_utilities as adu

from sklearn2pmml import sklearn2pmml

from util import predict_constants as pc

import util.get_model_file as gmf
import io

from report_creator_dict import ReportCreator

custom_level_styles = {
    'debug': {'color': 'cyan'},
    'info': {'color': 'yellow'},
    'warning': {'color': 'red', 'bold': True},
    'error': {'color': 'white', 'background': 'red'},
}
from logging import INFO, DEBUG, ERROR
import coloredlogs
level = INFO
coloredlogs.install(level=level, milliseconds=True, level_styles=custom_level_styles,
                    fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s (%(filename)s:%(lineno)d)')

app = Flask(__name__)
init_sentry("predictor_models")
log = logging.getLogger('werkzeug')
log.setLevel(logging.DEBUG)


@app.errorhandler(ProjectDataUnavailableError)
@app.errorhandler(ModelArtifactCacheUnavailableError)
def model_storage_unavailable(error):
    capture_model_exception(error)
    return jsonify(error="Model storage is temporarily unavailable"), 503


def get_version():
    try:
        from build_info import BUILD_TIMESTAMP, BUILD_NUMBER
    except ImportError:
        BUILD_TIMESTAMP = None
        BUILD_NUMBER = None

    return dict(name="predictor_models",
                title="EPA/Models",
                version="1.0.0",
                compiled=BUILD_TIMESTAMP,
                build_id=BUILD_NUMBER)


def get_metadata():
    return dict(
        version=get_version()
    )
    

@app.route('/hello/<name>', methods=['GET'])
def say_hello(name):
    """
    API endpoint that returns a greeting for the given name.
    The name is extracted from the URL path parameter.
    """
    return "Hello, " + name


@app.route('/api/predictor_models/<string:qsar_method>/info', methods=['GET'])
def method_info(qsar_method):
    """Returns a short, generic description of the QSAR method"""
    return get_model_info(qsar_method), 200


@app.route('/api/predictor_models/<string:qsar_method>/train', methods=['POST'])
def train(qsar_method):
    """Trains a model for the specified QSAR method on provided data"""

    logging.debug('enter train')

    obj = request.form
    training_tsv = obj.get('training_tsv')  # Retrieves the training data as a TSV
    prediction_tsv = obj.get('prediction_tsv')  # Retrieves the training data as a TSV

    if obj.get('use_pmml'):
        use_pmml = obj.get('use_pmml', '').lower() == 'true'
    else:
        abort(400, 'missing use_pmml')

    # TODO we might want to have option to not use standardization at all- not needed for RF or XGB (only need for kNN)- standardization causes interoperability problems when loading pmml

    if obj.get('scale_features') or obj.get("include_standardization_in_pmml"):
        scale_features = obj.get('scale_features', '').lower() == 'true' or obj.get("include_standardization_in_pmml", "").lower() == "true"
    else:
        abort(400, 'missing scale_features and/or include_standardization_in_pmml')

    if training_tsv is None:
        training_tsv = request.files.get('training_tsv').read().decode('UTF-8')
    # Can't train a model without data
    if training_tsv is None:
        abort(400, 'missing training tsv')

    model_id = obj.get('model_id')  # Optional identifier in the in-process registry

    if obj.get('remove_log_p'):  # Sets boolean remove_log_p from string
        remove_log_p = obj.get('remove_log_p', '').lower() == 'true'
    else:
        remove_log_p = False

    if obj.get('num_jobs'):
        n_jobs = int(obj.get('num_jobs'))
    else:
        n_jobs = 8

    embedding = get_embedding(obj)
    logging.debug("embedding = ***\t", embedding, '\t***')

    if embedding and embedding == 'error':
        abort(400, 'non blank embedding and dont have tab character')

    model = call_build_model_with_preselected_descriptors(qsar_method=qsar_method,
                                                          training_tsv=training_tsv,
                                                          prediction_tsv=prediction_tsv,
                                                          remove_log_p=remove_log_p,
                                                          use_pmml_pipeline=use_pmml,
                                                          scale_features=scale_features,
                                                          descriptor_names_tsv=embedding,
                                                          n_jobs=n_jobs, filterColumnsInBothSets=True)

    if model is None:
        abort(500, 'unknown model training error')

    # Sets status 200 OK
    status = 200

    # If model number provided for storage, stores the model and sets status 201 CREATED instead
    if model_id and model_id.strip():
        models[model_id] = model
        status = 201

    # Returns model bytes
    if use_pmml:
        pmml_file = 'model.pmml'
        sklearn2pmml(model.model_obj,
                     pmml_file)  # write pmml to harddrive temporarily- TODO will this cause problems in docker???
        with open(pmml_file, 'r') as file:
            return bytes(file.read(), 'utf-8'), status  # return pmml as string, todo compress it?
    else:
        return pickle.dumps(model), status


@app.route('/api/predictor_models/prediction_applicability_domain', methods=['POST'])
def prediction_applicability_domain():
    """Generates applicability domain values"""

    obj = request.form
    applicability_domain = obj.get('applicability_domain')

    test_tsv = _read_text_form_or_file("test_tsv")
    training_tsv = _read_text_form_or_file("training_tsv")

    if obj.get('remove_log_p'):  # Sets boolean remove_log_p from string
        remove_log_p = obj.get('remove_log_p', '').lower() == 'true'
    else:
        remove_log_p = False

    # Can't train a model without data
    if training_tsv is None:
        abort(400, 'missing training tsv')

    # Need test set to run AD on:
    if test_tsv is None:
        abort(400, 'missing test tsv')

    embedding = get_embedding(obj)

    logging.debug("embedding = ***\t", embedding, '\t***')

    if embedding and embedding == 'error':
        abort(400, 'non blank embedding and dont have tab character')

    output, ad_cutoff = adu.generate_applicability_domain_with_preselected_descriptors(training_tsv=training_tsv,
                                                                            test_tsv=test_tsv,
                                                                            remove_log_p=remove_log_p,
                                                                            embedding=embedding,
                                                                            applicability_domain=applicability_domain,
                                                                            filterColumnsInBothSets=True)
    result = output.to_json(orient='records', lines=True)
    # print(result)
    return result


def get_embedding(obj):
    embedding_tsv = obj.get('embedding_tsv')

    if embedding_tsv is None:
        embedding_tsv_obj = request.files.get('embedding_tsv')  # try  reading from file
        if embedding_tsv_obj is not None:
            embedding_tsv = embedding_tsv_obj.read().decode('UTF-8')

    if embedding_tsv is None:
        return None

    if len(embedding_tsv) == 0:
        embedding = None
    else:
        embedding = []
        if "\t" in embedding_tsv:
            embedding = embedding_tsv.split("\t")
        else:
            return 'error'

    return embedding


@app.route('/api/predictor_models/<string:qsar_method>/embedding', methods=['POST'])
def train_embedding_ga(qsar_method):
    """Post method that trains GA embedding for the specified QSAR method on provided data"""

    logging.debug('Enter train_embedding (method to make GA based embedding)')

    obj = request.form

    training_tsv = obj.get('training_tsv')  # Retrieves the training data as a TSV
    if training_tsv is None:
        training_tsv = request.files.get('training_tsv').read().decode('UTF-8')
    if training_tsv is None:
        abort(400, 'missing training tsv')

    prediction_tsv = obj.get('prediction_tsv')  # Retrieves the training data as a TSV
    if prediction_tsv is None:
        logging.debug('prediction_tsv is none!')
        prediction_tsv = request.files.get('prediction_tsv').read().decode('UTF-8')
    if prediction_tsv is None:
        abort(400, 'missing prediction tsv')

    if obj.get('remove_log_p'):  # Sets boolean remove_log_p from string
        remove_log_p = obj.get('remove_log_p', '').lower() == 'true'
    else:
        remove_log_p = False

    if obj.get('use_wards'):  # Sets boolean remove_log_p from string
        use_wards = obj.get('use_wards', '').lower() == 'true'
    else:
        use_wards = False

    num_generations = int(obj.get('num_generations'))
    num_optimizers = int(obj.get('num_optimizers'))
    num_jobs = int(obj.get('num_jobs'))

    max_length = int(obj.get('max_length'))
    threshold = int(obj.get('threshold'))
    descriptor_coefficient = float(obj.get('descriptor_coefficient'))
    n_threads = int(obj.get('n_threads'))

    embedding, timeMin = call_build_embedding_ga(qsar_method=qsar_method,
                                                 training_tsv=training_tsv,
                                                 prediction_tsv=prediction_tsv,
                                                 remove_log_p=remove_log_p,
                                                 num_generations=num_generations,
                                                 num_optimizers=num_optimizers,
                                                 num_jobs=num_jobs, n_threads=n_threads,
                                                 descriptor_coefficient=descriptor_coefficient,
                                                 max_length=max_length,
                                                 threshold=threshold,
                                                 use_wards=use_wards,
                                                 run_rfe=False)

    result_obj = {}
    result_obj['embedding'] = embedding
    result_obj['timeMin'] = timeMin
    result_str = json.dumps(result_obj)

    logging.debug('result_str=' + result_str)
    return result_str


@app.route('/api/predictor_models/<string:qsar_method>/embedding_importance', methods=['POST'])
def train_embedding_importance(qsar_method):
    """Post method that trains importance based embedding for the specified QSAR method on provided data"""

    logging.debug('Enter train_embedding_importance')

    obj = request.form

    training_tsv = obj.get('training_tsv')  # Retrieves the training data as a TSV
    if training_tsv is None:
        training_tsv = request.files.get('training_tsv').read().decode('UTF-8')
    if training_tsv is None:
        abort(400, 'missing training tsv')

    prediction_tsv = obj.get('prediction_tsv')  # Retrieves the training data as a TSV
    if prediction_tsv is None:
        logging.debug('prediction_tsv is none!')
        prediction_tsv = request.files.get('prediction_tsv').read().decode('UTF-8')
    if prediction_tsv is None:
        abort(400, 'missing prediction tsv')

    if obj.get('remove_log_p'):  # Sets boolean remove_log_p from string
        remove_log_p = obj.get('remove_log_p', '').lower() == 'true'
    else:
        remove_log_p = False

    if obj.get('use_wards'):  # Sets boolean remove_log_p from string
        use_wards = obj.get('use_wards', '').lower() == 'true'
    else:
        use_wards = False

    if obj.get('run_rfe'):  # Sets boolean remove_log_p from string
        run_rfe = obj.get('run_rfe', '').lower() == 'true'
    else:
        run_rfe = False

    if obj.get('use_permutative'):  # Sets boolean remove_log_p from string
        use_permutative = obj.get('use_permutative', '').lower() == 'true'
    else:
        use_permutative = False

    # TODO add importance_type for when not using permutative importance

    num_generations = int(obj.get('num_generations'))
    fraction_of_max_importance = float(obj.get('fraction_of_max_importance'))
    min_descriptor_count = int(obj.get('min_descriptor_count'))
    max_descriptor_count = int(obj.get('max_descriptor_count'))
    n_threads = int(obj.get('n_threads'))

    embedding, timeMin = call_build_embedding_importance(qsar_method=qsar_method,
                                                         training_tsv=training_tsv,
                                                         prediction_tsv=prediction_tsv,
                                                         remove_log_p_descriptors=remove_log_p,
                                                         n_threads=n_threads,
                                                         num_generations=num_generations,
                                                         use_permutative=use_permutative,
                                                         run_rfe=run_rfe,
                                                         fraction_of_max_importance=fraction_of_max_importance,
                                                         min_descriptor_count=min_descriptor_count,
                                                         max_descriptor_count=max_descriptor_count,
                                                         use_wards=use_wards,
                                                         remove_fragment_descriptors=obj.get('remove_fragment_descriptors', '').lower() == 'true',
                                                         remove_acnt_descriptors=obj.get('remove_acnt_descriptors', '').lower() == 'true')

    result_obj = {}
    result_obj['embedding'] = embedding
    result_obj['timeMin'] = timeMin
    result_str = json.dumps(result_obj)

    logging.debug('result_str=' + result_str)
    return result_str


@app.route('/api/predictor_models/<string:qsar_method>/embedding_lasso', methods=['POST'])
def train_embedding_lasso(qsar_method):
    """Post method that trains importance based embedding for the specified QSAR method on provided data"""

    logging.debug('Enter train_embedding_importance')

    obj = request.form

    training_tsv = obj.get('training_tsv')  # Retrieves the training data as a TSV
    if training_tsv is None:
        training_tsv = request.files.get('training_tsv').read().decode('UTF-8')
    if training_tsv is None:
        abort(400, 'missing training tsv')

    prediction_tsv = obj.get('prediction_tsv')  # Retrieves the training data as a TSV
    if prediction_tsv is None:
        print('prediction_tsv is none!')
        prediction_tsv = request.files.get('prediction_tsv').read().decode('UTF-8')
    if prediction_tsv is None:
        abort(400, 'missing prediction tsv')

    if obj.get('remove_log_p'):  # Sets boolean remove_log_p from string
        remove_log_p = obj.get('remove_log_p', '').lower() == 'true'
    else:
        remove_log_p = False

    if obj.get('run_rfe'):  # Sets boolean remove_log_p from string
        run_rfe = obj.get('run_rfe', '').lower() == 'true'
    else:
        run_rfe = False

    n_threads = int(obj.get('n_threads'))

    embedding, timeMin = call_build_embedding_lasso(qsar_method=qsar_method,
                                                    training_tsv=training_tsv,
                                                    prediction_tsv=prediction_tsv,
                                                    remove_log_p_descriptors=remove_log_p,
                                                    n_threads=n_threads,
                                                    run_rfe=run_rfe)

    result_obj = {}
    result_obj['embedding'] = embedding
    result_obj['timeMin'] = timeMin
    result_str = json.dumps(result_obj)

    print('result_str=' + result_str)
    return result_str


@app.route('/api/predictor_models/<string:qsar_method>/cross_validate', methods=['POST'])
def cross_validate_fold(qsar_method):
    """Trains a model for the specified QSAR method on provided data"""
    print('\n********************************************************************************************************')
    print('run_cross_validate_fold')

    obj = request.form

    if obj.get('use_pmml'):
        use_pmml = obj.get('use_pmml', '').lower() == 'true'
    else:
        abort(400, 'missing use_pmml')

    training_tsv = obj.get('training_tsv')  # Retrieves the training data as a TSV
    if training_tsv is None:
        training_tsv = request.files.get('training_tsv').read().decode('UTF-8')
    if training_tsv is None:
        abort(400, 'missing training tsv')

    prediction_tsv = obj.get('prediction_tsv')  # Retrieves the training data as a TSV
    if prediction_tsv is None:
        print('prediction_tsv is none!')
        prediction_tsv = request.files.get('prediction_tsv').read().decode('UTF-8')
    if prediction_tsv is None:
        abort(400, 'missing prediction tsv')

    # print('prediction_tsv',prediction_tsv)

    if obj.get('remove_log_p'):  # Sets boolean remove_log_p from string
        remove_log_p = obj.get('remove_log_p', '').lower() == 'true'
    else:
        remove_log_p = False

    if obj.get('num_jobs'):
        n_jobs = int(obj.get('num_jobs'))
    else:
        n_jobs = 8

    embedding = get_embedding(obj)

    if embedding and embedding == 'error':
        abort(400, 'non blank embedding and dont have tab character')

    print("embedding = ***\t", embedding, '\t***')

    hyperparameters = obj.get('hyperparameters')
    hyperparameters = json.loads(hyperparameters)  # convert to dictionary

    return call_cross_validate(qsar_method=qsar_method,
                               cv_training_tsv=training_tsv, cv_prediction_tsv=prediction_tsv,
                               descriptor_names_tsv=embedding,
                               use_pmml_pipeline=use_pmml,
                               remove_log_p=remove_log_p,
                               hyperparameters=hyperparameters, n_jobs=n_jobs)



def convert_starlette_jsonresponse_to_flask(resp):
    """Preserve JSON/HTML bodies, status, and content type from shared handlers."""
    return app.response_class(resp.body, status=resp.status_code, headers=dict(resp.headers))


@app.route('/api/predictor_models/predictDB', methods=['POST', 'GET'])
def predictDB():
    """Automates prediction and AD for single smiles using model in database
    """    
    
    if request.method == 'POST':
        obj = request.form
    elif request.method == 'GET':
        obj = request.args
    smiles = obj.get('smiles')  # Retrieves the model number to use
    model_id = obj.get('model_id')
    identifier = obj.get('identifier')
    report_format = obj.get('report_format', 'json').lower()
    
    if report_format not in ['json', 'html']:
        report_format = 'json'
        
    # mp = ModelPredictor()
    # results = mp.predictFromDB(model_id, smiles)
    # print(type(results))
    # print(json.dumps(results, indent=4))
    #
    #
    # # if "invalid" in results.lower():
    # #     return results, 400
    #
    # if report_format == "html":
    #     rc = ReportCreator()
    #     html = rc.create_html_report_from_json(json.dumps(results))
    #     return html, 200
    # else:
    #     return results, 200
    #
    # return mp.predictFromDB(model_id, smiles, report_format), 200

    from util.helpers import make_predictdb_response

    with model_scope(obj.get('model_id', type=int), tag_transaction=True):
        response = make_predictdb_response(
            model_id=model_id,
            smiles=smiles,
            identifier=identifier,
            report_format=report_format,
        )
    return convert_starlette_jsonresponse_to_flask(response)

@app.route('/api/predictor_models/predict_identifier', methods=['POST', 'GET'])
def predict_identifier():
    """Automates prediction and AD for single identifier using model in database
    """    
    
    if request.method == 'POST':
        obj = request.form
    elif request.method == 'GET':
        obj = request.args
    
    identifier = obj.get('identifier')  # Retrieves the model number to use
    
    model_id = obj.get('model_id')
    report_format = obj.get('report_format', 'json').lower()
    
    if report_format not in ['json', 'html']:
        report_format = 'json'
    
    from util.helpers import make_predictdb_response

    with model_scope(obj.get('model_id', type=int), tag_transaction=True):
        return convert_starlette_jsonresponse_to_flask(make_predictdb_response(
            model_id=model_id, identifier=identifier, report_format=report_format
        ))


def _read_text_form_or_file(field_name: str):
    # Prefer file upload
    f = request.files.get(field_name)
    if f:
        name = getattr(f, "filename", "")
        data = f.read()
        if name.endswith(".gz") or (len(data) >= 2 and data[:2] == b"\x1f\x8b"):
            data = gzip.decompress(data)
        return data.decode("utf-8")

    # Fallback to form field
    val = request.form.get(field_name)
    return val


@app.route('/api/predictor_models/predict', methods=['POST'])
def predict():
    """input: model_id and prediction_tsv
       output: predictions json (list of 'id', 'exp', 'pred')
    """    

    obj = request.form
    model_id = obj.get('model_id')

    prediction_tsv = _read_text_form_or_file("prediction_tsv")

    if prediction_tsv is None:
        abort(400, 'missing prediction tsv')
    if model_id is None:
        abort(400, 'missing model id')

    model = get_stored_model(model_id)
    if model is None and not model_id.isdecimal():
        abort(400, 'Need to init model or use predictDB API call instead')

    if model is None:
        abort(404, 'no stored model with id ' + model_id)

    return call_do_predictions(prediction_tsv, model), 200


@app.route('/api/predictor_models/plot', methods=['POST'])
def generate_plot():
    """Makes predictions for a stored model on provided data"""
    obj = request.form
    model_id = obj.get('model_id')  # Retrieves the model number to use

    model_name = obj.get('model_name')  # Retrieves the model number to use

    plot_type = obj.get('plot_type')

    training_tsv = _read_text_form_or_file("training_tsv")
    prediction_tsv = _read_text_form_or_file("prediction_tsv")

    # Can't make predictions without data
    if prediction_tsv is None:
        abort(400, 'missing prediction tsv')
    if training_tsv is None:
        abort(400, 'missing training tsv')
    # Can't make predictions without a model
    if model_id is None:
        abort(400, 'missing model id')

    model = get_stored_model(model_id)

    # 404 NOT FOUND if no model stored under provided number
    if model is None:
        abort(404, 'no stored model with id ' + model_id)

    # Calls the appropriate prediction method and returns the results
    return call_generate_plot(training_tsv, prediction_tsv, model, model_name, plot_type), 200


@app.route('/api/predictor_models/initPMML', methods=['POST'])
def initPMML():
    """Loads a model and stores it under the provided number"""

    form_obj = dict(request.get_json() or {})
    model_id = form_obj.get('model_id')  # Retrieves the model number to use for persistent storage

    # Can't store a model unless number is specified
    if model_id is None:
        abort(400, 'missing model id')

    if model_id in models:
        print('already have model in memory')
        model = models[model_id]
        return model.get_model_description(), 201

    # Retrieves the model file from the request files
    model_file = form_obj['model']

    print('use_sklearn2mml in form_obj:', form_obj.get('use_sklearn2pmml'))

    if form_obj.get('use_sklearn2pmml') is None:
        abort(400, 'missing use_sklearn2pmml')

    for name in ('use_sklearn2pmml', 'is_binary'):
        value = form_obj.get(name)
        if isinstance(value, str) and value.strip().lower() in {'true', 'false'}:
            value = value.strip().lower() == 'true'
        if not isinstance(value, bool):
            abort(400, f'{name} must be a boolean or true/false string')
        form_obj[name] = value
    use_sklearn2pmml = form_obj['use_sklearn2pmml']

    print('use_sklearn2mml variable', form_obj.get('use_sklearn2pmml'))

    model = None

    # print (files_obj)

    if model_file is None:
        print('Missing model bytes')
        # Can't store a model if none provided
        abort(400, 'missing model bytes')

    print('have model file, type = ', type(model_file))
    with tempfile.TemporaryDirectory(prefix='predictor-pmml-') as directory:
        pmml_file_path = os.path.join(directory, 'model.pmml')
        with open(pmml_file_path, 'w', encoding='utf-8') as file:
            file.write(model_file)
        model = instantiateModelForPrediction(qsar_method=form_obj['qsar_method'],
                                              is_binary=form_obj['is_binary'], pmml_file_path=pmml_file_path,
                                              use_sklearn2pmml=use_sklearn2pmml)
    model.set_details(details=form_obj)

    # Stores model under provided number
    models[model_id] = model

    print('After init model_description =', model.get_model_description())

    # 400 BAD REQUEST if something is wrong with the loaded bytes
    if model is None:
        print('Model is none')
        abort(400, 'unknown model initialization error')

    # Return storage ID and 201 CREATED
    return model.get_model_description(), 201


@app.route('/api/predictor_models/initPickle', methods=['POST'])
def initPickle():
    """Loads a model and stores it under the provided number"""
    print('enter initPickle')

    form_obj = request.form
    # print('form_obj',form_obj)
    files_obj = request.files  # Retrieves the files attached to the request

    model_id = form_obj.get('model_id')  # Retrieves the model number to use for persistent storage

    # Can't store a model unless number is specified
    if model_id is None:
        abort(400, 'missing model id')

    # Retrieves the model file from the request files
    model_file = files_obj['model']

    # print (files_obj)

    if model_file is not None:

        print('have model file, type = ', type(model_file))

        # print('is_categorical', is_categorical)
        model = pickle.loads(model_file.read())

        if not hasattr(model, "is_binary"):
            print('model.is_binary is none, setting to false')
            model.is_binary = False

        # Stores model under provided number
        models[model_id] = model

        print('After init model_description =', model.get_model_description())
        return model.get_model_description(), 201

    else:
        # Can't store a model if none provided
        abort(400, 'missing model bytes')


@app.get(pc.URL_LOCAL_FILE_API)
def get_file():
        
    # Validate and parse query params
    type_id_str = request.args.get("type_id")
    model_id_str = request.args.get("model_id")

    if not type_id_str or not model_id_str:
        return jsonify(error="Missing required query params: typeId and modelId"), 400

    try:
        type_id = int(type_id_str)
        model_id = int(model_id_str)
    except ValueError:
        return jsonify(error="typeId and modelId must be integers"), 400

    # Open a session and fetch file data
    try:
        raw_bytes, file_name, mime_type = gmf.fetch_model_file(model_id=model_id, type_id=type_id)
    except (gmf.ProjectDataUnavailableError, gmf.model_cache.ModelArtifactCacheUnavailableError) as exc:
        capture_model_exception(exc, model=model_id)
        return jsonify(error="Model storage is temporarily unavailable"), 503
    except FileNotFoundError as e:
        return jsonify(error=str(e)), 404
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        capture_model_exception(e, model=model_id)
        return jsonify(error=f"Database error: {e}"), 500

    # New rule: if typeId == 2 then download, else inline
    as_attachment = (type_id == 2)

    # Stream the file
    bio = io.BytesIO(raw_bytes)
    bio.seek(0)
    return send_file(
        bio,
        mimetype=mime_type,
        download_name=str(file_name),
        as_attachment=as_attachment,
        max_age=0,
        etag=False,
        conditional=False,
    )
       

@app.route('/api/predictor_models/<string:model_id>', methods=['GET'])
def details(model_id):
    """Returns a detailed description of the QSAR model with version and parameter information (also inits the model if needed)"""

    model = get_stored_model(model_id)

    # 404 NOT FOUND if no model stored under provided number
    if model is None:
        abort(404, 'no stored model with id ' + model_id)

    # Retrieves details from specified model
    model_details = get_model_details(model)
    if model_details is None:
        # 404 NOT FOUND if model has no detail information
        abort(404, 'no details for stored model with id ' + model_id)

    # Return description and 200 OK
    return model_details, 200


@app.route('/api/predictor_models/models', methods=['GET'])
def available_models():
    """Returns a detailed description of the QSAR model with version and parameter information"""

    # model = mwu.models[model_id]
    mi = ModelInitializer()
    models = mi.get_available_models()

    # Return description and 200 OK
    return models, 200


@app.route('/api/predictor_models/reg_coeff/<string:model_id>', methods=['GET'])
def model_coeffs(model_id):
    """Returns a detailed description of the QSAR model with version and parameter information"""

    model = get_stored_model(model_id)

    # 404 NOT FOUND if no model stored under provided number
    if model is None:
        abort(404, 'no stored model with id ' + model_id)
        
    if hasattr(model, 'getOriginalRegressionCoefficients2') and callable(getattr(model, 'getOriginalRegressionCoefficients2')):
        y = model.df_training[model.df_training.columns[1]]
        X = model.df_training[model.embedding]
        coeff_dict = model.getOriginalRegressionCoefficients2(X, y)
        return coeff_dict, 200
    else:
        return "Cant return coefficients for " + model.qsar_method


@app.route('/api/predictor_models/<string:model_id>/object', methods=['GET'])
def model_obj(model_id):
    """Returns model object"""

    model = get_stored_model(model_id)

    # 404 NOT FOUND if no model stored under provided number
    if model is None:
        abort(404, 'no stored model with id ' + model_id)

    if model.model_obj is None:
        # 404 NOT FOUND if model has no detail information
        abort(404, 'no model object for id ' + model_id)

    return send_file(
        io.BytesIO(pickle.dumps(model.model_obj)),
        mimetype="application/octet-stream",
        download_name=f"model_{model_id}.pkl",
        as_attachment=True,
        max_age=0,
    )


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5004, debug=True)
