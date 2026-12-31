# -*- coding: utf-8 -*-
"""
Created on Wed Jan 25 08:14:14 2023

@author: NCHAREST
This is a refactored version of the python model building repo's model object, intended to better utilize OOP and more elegant design patterning.'
"""
import logging
import math
import time

from scipy import stats

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from models import df_utilities as DFU
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from utils import to_json_safe

from sklearn.svm import SVC, SVR
from sklearn.linear_model import LogisticRegression, LinearRegression, Lasso, HuberRegressor, RANSACRegressor, TheilSenRegressor
from xgboost import XGBRegressor, XGBClassifier

from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score


from sklearn.metrics import balanced_accuracy_score

import numpy as np

from os.path import exists
import json


__author__ = "Nathaniel Charest, Todd Martin (modified to work with webservice, added XGB)"

# use_standardizer = True

# %%

importance_type = 'weight' #default, TODO make a passable parameter to app when generating embedding
# importance_type = 'gain'
# importance_type = 'cover'
# importance_type = 'total_gain'
# importance_type ='total_cover'

SEED=42


def _is_pypmml_model(model_obj):
    try:
        import pypmml
    except ImportError:
        return False

    return isinstance(model_obj, pypmml.Model)


def _is_pmml_pipeline(model_obj):
    try:
        from sklearn2pmml.pipeline import PMMLPipeline
    except ImportError:
        return False

    return isinstance(model_obj, PMMLPipeline)


def _is_pipeline_or_pmml_model(model_obj):
    return (
        isinstance(model_obj, Pipeline)
        or _is_pmml_pipeline(model_obj)
        or 'PMML' in type(model_obj).__name__
    )

def model_registry_model_obj(regressor_name, is_categorical, num_categories=2):
    '''
    model registry for getting model_obj (not pipeline)
    :param regressor_name:
    :param is_categorical:
    :return: model obj
    TODO move to each model class and remove this method?
    '''

    if regressor_name == 'knn':
        if is_categorical:
            return KNeighborsClassifier()
        else:
            return KNeighborsRegressor()
    elif regressor_name == 'rf':
        if is_categorical:
            return RandomForestClassifier(random_state=SEED)
        else:
            return RandomForestRegressor(random_state=SEED)
    elif regressor_name == 'svm':
        if is_categorical:
            return SVC(probability=True)
        else:
            return SVR()
    elif regressor_name == 'xgb':
        
        if is_categorical:
            
            if num_categories > 2:
                return XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss"
            )
            else:
                        
            # return XGBClassifier()
            # return XGBClassifier(use_label_encoder=False, eval_metric='logloss')
                return XGBClassifier(eval_metric='logloss',random_state=SEED)
            # return XGBClassifier(use_label_encoder=False, eval_metric='auc')
        else:
            return XGBRegressor(importance_type=importance_type, random_state=SEED)
    elif regressor_name == 'lgb':
        from lightgbm import LGBMRegressor, LGBMClassifier

        if is_categorical:
            # return XGBClassifier()
            # return XGBClassifier(use_label_encoder=False, eval_metric='logloss')
            return LGBMClassifier(eval_metric='logloss',random_state=SEED)
            # return XGBClassifier(use_label_encoder=False, eval_metric='auc')
        else:
            return LGBMRegressor(eval_metric='rmse',random_state=SEED,)
    
    elif regressor_name == 'gcm' or regressor_name == 'reg':

        #liblinear allows generation of standard deviations of parameters
        # l2 is default, Prefer dual=False when n_samples > n_features
        
        if is_categorical:
            solver = 'lbfgs' if num_categories is not None and num_categories > 2 else 'liblinear'
            return LogisticRegression(solver=solver, max_iter=1000, dual=False)
        else:
            return LinearRegression()
    
    elif regressor_name == 'las':
        if is_categorical:
            return Lasso()
        else:
            return Lasso()

    elif regressor_name == "huber":
        if is_categorical:
            return LogisticRegression(solver="liblinear", max_iter=1000, dual=False)
        else:
            return HuberRegressor()
    
    elif regressor_name == "ransac":
        if is_categorical:
            return LogisticRegression(solver="liblinear", max_iter=1000, dual=False)
        else:
            return RANSACRegressor()
    
    elif regressor_name == "theil_sen":
        if is_categorical:
            return LogisticRegression(solve="liblinear", max_iter=1000, dual=False)
        else:
            return TheilSenRegressor()

    else:
        raise KeyError(
            r"Instantiating a model from the model_registry has failed. Did you remember to update the registry with your new type of fitting algorithm?")


def scoring_strategy_defaults(is_categorical):
    # to see available metrics:
    # import sklearn
    # print(sorted(sklearn.metrics.SCORERS.keys()))

    if is_categorical == True:
        return 'balanced_accuracy'  # TMM: Changed to BA since "matthews_corrcoef" was not an available metric
    elif is_categorical == False:
        # return 'r2'
        return 'neg_root_mean_squared_error'
    else:
        raise ValueError(r"is_categorical has been set to a non-Boolean")


class Model:


    def __init__(self, df_training=None, remove_log_p_descriptors=None, n_jobs=4):

        self.training_descriptor_std_devs = None  # standard deviations of training set descriptors
        self.training_descriptor_means = None  # means of training set descriptors
        self.remove_log_p_descriptors = remove_log_p_descriptors
        self.n_jobs = n_jobs

        self.regressor_name = '' #TODO set to None instead?
        self.qsar_method = None
        self.qsar_method_version = None

        self.model_obj = None
        self.embedding = None
        # self.coeff = None
        self.is_binary = None
        self.num_categories = None
        self.training_stats = {}
        self.seed = SEED

        self.description = None
        self.description_url = None
        self.hyperparameter_grid = None
        self.hyperparameters = None  # best params from the hyperparameter gridsearch
        self.use_pmml = None
        self.use_sklearn2pmml = None

        #Extra metadata 2025-12-08
        self.modelId = None
        self.modelName = None
        self.modelSource = None
        self.modelStatistics = None
        
        self.modelMethod = None
        self.modelMethodDescription = None
        self.modelMethodDescriptionURL = None
        
        self.datasetId = None
        self.datasetName = None
        self.datasetDescription = None
        self.unitsModel = None
        self.unitsDisplay = None
        self.dsstoxMappingStrategy = None
        
        self.propertyName = None
        self.propertyDescription = None

        self.descriptorSetId = None
        self.descriptorSetName = None
        self.descriptorService = None
        self.headersTsv = None
        self.splittingId = None
        self.splittingName = None
        self.applicabilityDomainName = None
        self.applicabilityDomainDescription = None
        self.omitSalts = None
        self.qsarReadyRuleSet = None
         
        self.df_dsstoxRecords = None
        self.df_training = df_training
        self.df_prediction = None
        self.logp_columns = None
        
        self.num_training = None
        self.num_prediction = None
                
        self.df_preds_test = None  # external predictions for test set
        self.df_preds_training_cv = None  # cross validation predictions for training set

        self.external_dataset_name = None
        self.external_dataset_description = None
        self.num_external = None
        self.df_dsstoxRecords_external = None  # dsstoxRecords for external set
        self.df_external = None
        self.df_preds_external = None  # external predictions for external set
        
        self.detailsFile = None


    def get_model(self):
        return self.model_obj


    def to_dict(self):
        """Convert the object to a dictionary.
        \nCommenting out the ones we dont need to see in ModelResults"""

        return {
            "modelId": self.modelId,
            "modelName": self.modelName,
            # "datasetId": self.datasetId,
            "datasetName": self.datasetName,
            "unitsName": self.unitsName,
            # "dsstox_mapping_strategy": self.dsstox_mapping_strategy,
            "propertyName": self.propertyName,
            # "descriptorSetId": self.descriptorSetId,
            # "descriptorSetName": self.descriptorSetName,
            "descriptorService": self.descriptorService,
            # "headersTsv": self.headersTsv,  #dont need to export via API
            # "splittingId": self.splittingId,
            "splittingName": self.splittingName,
            "applicabilityDomainName": self.applicabilityDomainName,
            "descriptorEmbeddingTsv": self.descriptorEmbeddingTsv,
            "omitSalts": self.omitSalts,
            "qsarReadyRuleSet": self.qsarReadyRuleSet,
            # "trainingSet": self.trainingSet,
            # "predictionSet": self.predictionSet

            #TODO add following
            # self.regressor_name = ''
            # self.version = '0.0.1'
            # self.model_obj = None
            # self.embedding = None
            # self.is_binary = None
            # self.training_stats = {}
            # self.description = None
            # self.description_url = None
            # self.hyperparameter_grid = None
            # self.hyperparameters = None  # best params from the hyperparameter gridsearch
            # self.use_pmml = None
            # self.use_sklearn2pmml = None


        }


    # def getOriginalRegressionCoefficients(self):
    #
    #     # print('enter getOriginalRegressionCoefficients')
    #
    #     model_obj = self.get_model()
    #     reg = model_obj.steps[1][1]
    #     scale = model_obj.steps[0][1]
    #
    #     # Get the scaled coefficients and intercept
    #     beta_scaled = reg.coef_
    #     intercept_scaled = reg.intercept_
    #
    #     # Get the means and standard deviations used by the StandardScaler
    #     means = scale.mean_
    #     stds = scale.scale_
    #
    #     # Transform the coefficients to the unscaled version
    #     beta_unscaled = beta_scaled / stds
    #
    #     # Transform the intercept to the unscaled version
    #     intercept_unscaled = intercept_scaled - np.sum((means * beta_scaled) / stds)
    #
    #     # Report the unscaled coefficients and intercept
    #     # print("Intercept (unscaled):", intercept_unscaled)
    #     # print("Coefficients (unscaled):", beta_unscaled)
    #     # print(self.embedding)
    #
    #     # from collections import OrderedDict
    #     # coefficients_dict = OrderedDict()
    #     #
    #     # # Create a dictionary for the coefficients, starting with the intercept
    #     # coefficients_dict['Intercept'] = intercept_unscaled
    #     #
    #     # # Add the coefficients in the order of embedding
    #     # coefficients_dict.update(dict(zip(self.embedding, beta_unscaled)))
    #     #
    #     # # print(coefficients_dict)
    #     # # return coefficients_dict
    #     # return json.dumps(coefficients_dict,indent=4)
    #
    #     coefficients = []
    #     coefficients.append({"name": "Intercept", "coefficient": float(intercept_unscaled)})
    #     for name, coef in zip(self.embedding, beta_unscaled):
    #         coefficients.append({"name": name, "coefficient": float(coef)})
    #
    #     return json.dumps(coefficients,indent=4)
    


    # def getOriginalRegressionCoefficients2(self, X, y):
    #     """
    #     Return a list of dicts: [{'name': <str>, 'coefficient': <float>, 'std_error': <float>}]
    #     for the unscaled coefficients and intercept.
    #
    #     Assumptions:
    #     - reg is an OLS-like estimator (e.g., LinearRegression) with fit_intercept=True.
    #     - X is the training DataFrame used to fit the model, with columns matching self.embedding.
    #     - y is the training target (Series or 1D array).
    #
    #     Notes:
    #     - For multi-output regression, this computes SEs for the first target only.
    #     - If any feature has std == 0 (constant feature), SEs for that coefficient are set to NaN.
    #     """
    #     model_obj = self.get_model()
    #     reg = model_obj.steps[1][1]    # e.g., LinearRegression
    #     scale = model_obj.steps[0][1]  # StandardScaler
    #
    #     # Arrange X columns in the same order as self.embedding (features used by the model)
    #     X_feats = X[self.embedding].to_numpy(dtype=float)
    #
    #     # Use the scaler from the pipeline to transform X
    #     X_scaled = scale.transform(X_feats)
    #
    #     # Ensure y is 1D np.array
    #     y = np.asarray(y).ravel()
    #     n, p = X_scaled.shape
    #
    #     # Extract scaled coefficients/intercept (handle multi-output)
    #     beta_scaled = np.asarray(reg.coef_)
    #     intercept_scaled = np.asarray(reg.intercept_)
    #
    #     if beta_scaled.ndim == 2:
    #         beta_scaled = beta_scaled[0]
    #     if intercept_scaled.ndim > 0:
    #         intercept_scaled = intercept_scaled[0]
    #
    #     # Scaler params
    #     means = np.asarray(scale.mean_, dtype=float)
    #     stds  = np.asarray(scale.scale_, dtype=float)
    #
    #     # Compute unscaled coefficients
    #     with np.errstate(divide='ignore', invalid='ignore'):
    #         beta_unscaled = np.divide(beta_scaled, stds, where=stds != 0)
    #     intercept_unscaled = intercept_scaled - np.sum((means * beta_scaled) / stds)
    #
    #     # OLS residuals and sigma^2
    #     y_hat = reg.predict(X_scaled)
    #     residuals = y - y_hat
    #     # Degrees of freedom: n - (p + 1) when intercept is included
    #     df_resid = n - (p + 1)
    #     if df_resid <= 0:
    #         raise ValueError("Not enough degrees of freedom to estimate standard errors.")
    #     RSS = np.sum(residuals**2)
    #     sigma2 = RSS / df_resid
    #
    #     # Build design matrix consistent with fit_intercept=True (assumed)
    #     Z = np.column_stack([np.ones(n, dtype=float), X_scaled])  # shape: (n, p+1)
    #
    #     # Covariance of scaled parameters: sigma^2 * (Z^T Z)^(-1)
    #     XtX = Z.T @ Z
    #     XtX_inv = np.linalg.pinv(XtX)  # robust to singularity
    #     cov_scaled = sigma2 * XtX_inv   # shape: (p+1, p+1)
    #
    #     # Transform covariance to unscaled parameters using linear transform:
    #     # theta_unscaled = T @ theta_scaled
    #     # where theta = [intercept, beta_1, ..., beta_p]
    #     T = np.zeros((p + 1, p + 1), dtype=float)
    #     T[0, 0] = 1.0
    #     # Intercept row depends on scaled intercept and scaled betas
    #     with np.errstate(divide='ignore', invalid='ignore'):
    #         ratios = np.divide(means, stds, where=stds != 0)  # mean_j / std_j
    #     T[0, 1:] = -ratios
    #     # Coefficient rows: beta_unscaled_j = beta_scaled_j / std_j
    #     with np.errstate(divide='ignore', invalid='ignore'):
    #         inv_stds = np.divide(1.0, stds, where=stds != 0)
    #     np.fill_diagonal(T[1:, 1:], inv_stds)
    #
    #     cov_unscaled = T @ cov_scaled @ T.T
    #     se_unscaled = np.sqrt(np.diag(cov_unscaled))
    #
    #     # Build coefficients: list of dicts with name, coefficient, std_error
    #     coefficients = []
    #     coefficients.append({
    #         "name": "Intercept",
    #         "coefficient": float(intercept_unscaled),
    #         "std_error": float(se_unscaled[0]),
    #     })
    #     for i, (name, coef) in enumerate(zip(self.embedding, beta_unscaled), start=1):
    #         # If std was zero (constant feature), set SE to NaN
    #         se = se_unscaled[i] if np.isfinite(inv_stds[i-1]) else np.nan
    #         coefficients.append({
    #             "name": name,
    #             "coefficient": float(coef),
    #             "std_error": float(se) if np.isfinite(se) else np.nan,
    #         })
    #
    #     return json.dumps(coefficients,indent=4)
    

    def getOriginalRegressionCoefficients2(self, X, y):
        """
        Return a JSON list of dicts:
          [{'name': <str>, 'coefficient': <float>, 'std_error': <float>}]
        for coefficients and intercept, in original units when possible.

        Supports:
        - LinearRegression (OLS) in a Pipeline.
        - LogisticRegression (binary) in a Pipeline.
          - For L2 (default) or no penalty: SEs via observed information.
          - For L1/elastic-net or multinomial: SEs are NaN.

        Implementation details:
        - Builds the information matrix in the estimator’s input space using pipeline[:-1].transform(X),
          which ensures alignment with reg.coef_.
        - Handles dense and sparse matrices safely.
        - If the step immediately before the estimator is a simple StandardScaler, results are transformed
          back to original feature units; otherwise coefficients/SEs are reported in the estimator space.

        :param X:
        :param y:
        
        """
        from scipy import sparse as sp

        pipe = self.get_model()
        if not hasattr(pipe, "steps") or len(pipe.steps) == 0:
            raise ValueError("Expected a sklearn Pipeline in self.get_model().")

        reg = pipe.steps[-1][1]
        if hasattr(reg, "estimator_"):
            reg = reg.estimator_

        # Transform X through all preprocessing steps before the estimator
        if len(pipe.steps) > 1:
            preproc = pipe[:-1]
            X_in = preproc.transform(X[self.embedding])
        else:
            preproc = None
            X_in = X[self.embedding].to_numpy(dtype=float)

        # y as 1D array
        y = np.asarray(y).ravel()

        # Convert to appropriate types and get shape
        is_sparse = sp.issparse(X_in)
        if is_sparse:
            X_mat = X_in.tocsr()
            n, p = X_mat.shape
        else:
            X_mat = np.asarray(X_in, dtype=float)
            n, p = X_mat.shape

        # Build design matrix Z = [1, X_mat] in estimator's space
        if is_sparse:
            ones_col = sp.csr_matrix(np.ones((n, 1), dtype=float))
            Z = sp.hstack([ones_col, X_mat], format="csr")  # shape (n, p+1)
        else:
            Z = np.column_stack([np.ones(n, dtype=float), X_mat])  # shape (n, p+1)

        # Extract coefficients in estimator's space
        beta_scaled = np.asarray(getattr(reg, "coef_", []))
        intercept_scaled = np.asarray(getattr(reg, "intercept_", 0.0))
        if beta_scaled.ndim == 2:
            beta_scaled = beta_scaled[0]
        else:
            beta_scaled = np.asarray(beta_scaled, dtype=float).ravel()
        intercept_scaled = float(np.ravel(intercept_scaled)[0] if np.ndim(intercept_scaled) > 0 else intercept_scaled)

        # Decide linear vs logistic
        is_logistic = hasattr(reg, "predict_proba") and hasattr(reg, "classes_")

        cov_scaled = None
        if is_logistic:
            classes_ = getattr(reg, "classes_", None)
            if classes_ is None or len(classes_) != 2:
                cov_scaled = None  # multinomial not handled here
            else:
                # Probabilities in estimator’s input space
                proba = reg.predict_proba(X_mat)
                if not np.isfinite(proba).all():
                    cov_scaled = None
                else:
                    p_hat = proba[:, 1]

                    # Class weights (handles class_weight='balanced' or dict)
                    weights = np.ones(n, dtype=float)
                    cw_param = getattr(reg, "class_weight", None)
                    if cw_param is not None:
                        if cw_param == "balanced":
                            classes = np.unique(y)
                            n_classes = len(classes)
                            counts = {c: np.sum(y == c) for c in classes}
                            w_map = {c: (n / (n_classes * counts[c])) for c in classes}
                        elif isinstance(cw_param, dict):
                            w_map = cw_param
                        else:
                            w_map = None
                        if w_map is not None:
                            weights = np.array([w_map.get(yi, 1.0) for yi in y], dtype=float)

                    # Observed information H = Z' W Z (+ penalty for L2)
                    w = weights * p_hat * (1.0 - p_hat)
                    w = np.maximum(w, 0.0)
                    if is_sparse:
                        Z_w = Z.multiply(np.sqrt(w)[:, None])  # sparse row scaling
                        H = (Z_w.T @ Z_w).toarray()
                    else:
                        Z_w = Z * np.sqrt(w)[:, None]
                        H = Z_w.T @ Z_w

                    # Regularization detection (new/old API)
                    def _reg_type_and_lambda(reg_):
                        # Returns ("l2" | "l1" | "elasticnet" | "none", lam)
                        # lam = 1/C for L2; 0 if none/unsupported; intercept not penalized elsewhere.
                        C = float(getattr(reg_, "C", 1.0))
                        if np.isinf(C):
                            return "none", 0.0
                        l1r = getattr(reg_, "l1_ratio", None)
                        if l1r is not None:
                            if l1r == 0:
                                return "l2", (1.0 / C if C > 0 else np.inf)
                            if l1r == 1:
                                return "l1", 0.0
                            return "elasticnet", 0.0
                        pen = getattr(reg_, "penalty", None)
                        if pen in ("none",):
                            return "none", 0.0
                        if pen in ("l1", "elasticnet"):
                            return pen, 0.0
                        # Treat missing/None as L2 (scikit-learn default)
                        return "l2", (1.0 / C if C > 0 else np.inf)

                    reg_type, lam = _reg_type_and_lambda(reg)

                    # Add L2 penalty if applicable (intercept unpenalized)
                    if reg_type == "l2" and np.isfinite(lam) and lam > 0:
                        P = np.zeros_like(H)
                        P[1:, 1:] = lam * np.eye(p)
                        H = H + P
                    elif reg_type in ("l1", "elasticnet"):
                        H = None  # not supported for SEs

                    if H is not None and np.all(np.isfinite(H)):
                        # Add tiny jitter for numerical stability before inversion
                        jitter = 1e-12
                        H_j = H + jitter * np.eye(p + 1)
                        cov_scaled = np.linalg.pinv(H_j)
                    else:
                        cov_scaled = None
        else:
            # OLS-like linear regression in estimator's space
            y_hat = reg.predict(X_mat)
            residuals = y - y_hat
            df_resid = n - (p + 1)
            if df_resid <= 0:
                raise ValueError("Not enough degrees of freedom to estimate standard errors.")
            RSS = float(np.sum(residuals ** 2))
            sigma2 = RSS / df_resid
            if is_sparse:
                XtX = (Z.T @ Z).toarray()
            else:
                XtX = Z.T @ Z
            XtX_inv = np.linalg.pinv(XtX)
            cov_scaled = sigma2 * XtX_inv

        # SEs in estimator's space
        if cov_scaled is None or not np.isfinite(cov_scaled).all():
            se_scaled = np.full(p + 1, np.nan, dtype=float)
        else:
            diag_cov = np.diag(cov_scaled)
            diag_cov = np.where(diag_cov >= 0, diag_cov, 0.0)
            se_scaled = np.sqrt(diag_cov)

        # Default: report in estimator's space
        intercept_est = intercept_scaled
        beta_est = beta_scaled.copy()
        se_est = se_scaled.copy()

        # Try to unscale back to original units if the step just before the estimator is StandardScaler
        if len(pipe.steps) > 1:
            prev_step = pipe.steps[-2][1]
            if hasattr(prev_step, "scale_") and hasattr(prev_step, "transform"):
                stds = np.asarray(prev_step.scale_, dtype=float)
                means_attr = getattr(prev_step, "mean_", None)
                if means_attr is None:
                    means = np.zeros_like(stds, dtype=float)
                else:
                    means = np.asarray(means_attr, dtype=float)

                if stds.shape[0] == p:  # ensure dimension match
                    # Build linear transform T for [a, b] -> [a*, b*]
                    mask = (stds != 0.0)
                    inv_stds = np.zeros_like(stds, dtype=float)
                    inv_stds[mask] = 1.0 / stds[mask]
                    ratios = np.zeros_like(stds, dtype=float)
                    ratios[mask] = means[mask] * inv_stds[mask]

                    T = np.zeros((p + 1, p + 1), dtype=float)
                    T[0, 0] = 1.0
                    T[0, 1:] = -ratios
                    np.fill_diagonal(T[1:, 1:], inv_stds)

                    theta_est = np.concatenate([[intercept_est], beta_est])
                    theta_orig = T @ theta_est
                    intercept_orig = theta_orig[0]
                    beta_orig = theta_orig[1:]

                    if np.isfinite(se_est).all() and cov_scaled is not None and np.isfinite(cov_scaled).all():
                        cov_orig = T @ cov_scaled @ T.T
                        d = np.diag(cov_orig)
                        d = np.where(d >= 0, d, 0.0)
                        se_orig = np.sqrt(d)
                    else:
                        se_orig = np.full(p + 1, np.nan, dtype=float)

                    intercept_est = float(intercept_orig)
                    beta_est = beta_orig
                    se_est = se_orig

                    # If feature had zero std, its SE is undefined in original units
                    for j in range(p):
                        if stds[j] == 0.0:
                            se_est[j + 1] = np.nan

        # Assemble output
        coefficients = []
        coefficients.append({
            "name": "Intercept",
            "coefficient": float(intercept_est),
            "std_error": float(se_est[0]) if np.isfinite(se_est[0]) else np.nan,
        })
        for j, (name, coef) in enumerate(zip(self.embedding, beta_est), start=1):
            se = se_est[j]
            coefficients.append({
                "name": name,
                "coefficient": float(coef),
                "std_error": float(se) if np.isfinite(se) else np.nan,
            })

        return json.dumps(coefficients, indent=4)

    def set_model_obj_pmml_for_prediction(self, pmml_file_path, qsar_method):
        from sklearn_pmml_model.ensemble import (
            PMMLForestClassifier,
            PMMLForestRegressor,
            PMMLGradientBoostingClassifier,
            PMMLGradientBoostingRegressor,
        )
        from sklearn_pmml_model.svm import PMMLSVC, PMMLSVR
        from sklearn_pmml_model.neighbors import PMMLKNeighborsRegressor, PMMLKNeighborsClassifier

        # print(type(self.model_obj))
        # print(pmml_file_path)
        # self.model_obj = Model_pypmml.fromFile(pmml_file_path)
        # if True:
        #     return

        if self.is_binary:
            if qsar_method == 'rf':
                self.model_obj = PMMLForestClassifier(pmml=pmml_file_path)
            elif qsar_method == 'xgb':
                self.model_obj = PMMLGradientBoostingClassifier(pmml=pmml_file_path)
            elif qsar_method == 'svm':
                self.model_obj = PMMLSVC(pmml=pmml_file_path)
            elif qsar_method == 'knn':
                self.model_obj = PMMLKNeighborsClassifier(pmml=pmml_file_path)
        else:
            if qsar_method == 'rf':
                self.model_obj = PMMLForestRegressor(pmml=pmml_file_path)
            elif qsar_method == 'xgb':
                self.model_obj = PMMLGradientBoostingRegressor(pmml=pmml_file_path)
            elif qsar_method == 'svm':
                self.model_obj = PMMLSVR(pmml=pmml_file_path)
            elif qsar_method == 'knn':
                self.model_obj = PMMLKNeighborsRegressor(pmml=pmml_file_path)

    def set_details(self, details):
        logging.debug('\nenter set_details')

        for key in details:
            if key == 'model':
                continue
            print(key, type(details[key]), details[key])
            value = details[key]

            # if key =='embedding':
            #     print(len(value))

            setattr(self, key, value)


    
    
    def get_model_description(self):
        modelDescription = ModelDescription(self)
        # return json.dumps(modelDescription.__dict__)
    
        safe_dict = to_json_safe(modelDescription.__dict__)
        return json.dumps(safe_dict, ensure_ascii=False)
    
    def get_model_description_dict(self):
        modelDescription = ModelDescription(self)
        return to_json_safe(modelDescription.__dict__)
        # return modelDescription.__dict__


    def get_model_description_pretty(self):
        modelDescription = ModelDescription(self)
        return json.dumps(modelDescription.__dict__, indent=4)


    def has_hyperparameter_grid(self):
        """
        Whether or not there are multiple hyperparameter grid options per parameter
        :return:
        """
        for key in self.hyperparameter_grid:
            if len(self.hyperparameter_grid[key]) > 1:
                return True
        return False

    def get_single_parameters(self):
        """
        Get hyperparameters from a grid with a single set of options
        :return:
        """
        parameters = {}

        for key in self.hyperparameter_grid:
            parameters[key] = self.hyperparameter_grid[key][0]
        return parameters


    def xgb_make_feature_map(self):
        """
        Return a renamed copy of df plus a mapping:
          safe_name -> original_name
    
        Only descriptor/feature columns should be renamed; keep ID/Property/etc. unchanged
        if you want, but for the simplest patch we rename only columns after the first 2.
        """
                
        # mapping = {}
        cols_to_rename = list(self.df_training.columns[2:])
        self.feature_rename_map = {}
        num=1
        for col in cols_to_rename:
            self.feature_rename_map[col] = "var"+str(num)
            num=num+1
        

    def build_model(self, use_pmml_pipeline, scale_features, descriptor_names=None, cv=None):
        """
        builds the model_obj
        Note: is_binary is set when model is instantiated so dont need to reset here
        
        """
        
        logging.debug('enter build model')


        t1 = time.time()
        
        self.use_pmml = use_pmml_pipeline
        self.scale_features = scale_features

        # Call prepare_instances without removing correlated descriptors

        if descriptor_names is None:
            
            if self.regressor_name == 'gcm':
                train_ids, train_labels, train_features, train_column_names, _ = \
                    DFU.prepare_instances_with_preselected_descriptors_gcm(
                        self.df_training,
                        "training",
                        logp_columns=self.logp_columns,
                    )
                # print(len(train_column_names))
            else:
                train_ids, train_labels, train_features, train_column_names, _ = \
                    DFU.prepare_instances(self.df_training, "training", remove_logp=self.remove_log_p_descriptors, remove_corr=True)
                # Use columns selected by prepare_instances (in case logp descriptors were removed)
                if train_column_names is None or len(train_column_names) == 0:
                    train_ids, train_labels, train_features, train_column_names, _ = \
                        DFU.prepare_instances(self.df_training, "training", remove_logp=self.remove_log_p_descriptors, remove_corr=False)
                if train_column_names is None or len(train_column_names) == 0:
                    raise ValueError("No descriptors available for training after filtering. Check your descriptor set and filtering options.")
            self.embedding = train_column_names
            logging.debug(f"Embedding: {', '.join(train_column_names)}")
            # print(self.embedding)
        else:
            self.embedding = descriptor_names
            train_ids, train_labels, train_features, train_column_names, _ = \
                DFU.prepare_instances_with_preselected_descriptors(self.df_training, "training", self.embedding)
            # print("train_ids", train_ids)
            # Use columns selected by prepare_instances (in case logp descriptors were removed)            

        # print(train_features.head(5))

        if self.regressor_name =="xgb":
            self.xgb_make_feature_map()
            train_features = train_features.rename(columns=self.feature_rename_map)

        # print(self.feature_rename_map)
        # print(train_features.shape)


        # TODO: see if commenting this line out suppresses feature name warnings and remove/add back if needed
        # if use_pmml_pipeline and scale_features is False:  # need to handle scaling outside of pipeline
        #     ss = StandardScaler()
        #     train_features = pd.DataFrame(ss.fit_transform(train_features), columns=train_features.columns)
        #     self.training_descriptor_means = ss.mean_.tolist()
        #     self.training_descriptor_std_devs = (ss.var_ ** 0.5).tolist()

        # print(train_features)

        # Instantiate model from the registry
        # self.instantiate_model() # already called in mwsutility instantiatemodel

        # Tune hyperparameters
        # TMM: optimizer made local so won't get stored in the database
        # self.fix_hyperparameter_grid()

        if self.regressor_name == 'svm':
            if len(train_labels) > 20000:
                self.c_space = [100]
                self.gamma_space = ['auto']
                self.hyperparameter_grid = {"estimator__C": self.c_space, "estimator__gamma": self.gamma_space}
                print('using single set of hyperparameters for SVM due to large data set')

        logging.debug('hyperparameter_grid %s', self.hyperparameter_grid)

        if self.has_hyperparameter_grid():
            logging.debug('Hyperparameter grid has multiple sets of parameters, running grid search')

            if cv is None:
                if self.is_binary==True:
                    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                else:
                    cv = KFold(n_splits=5, shuffle=True, random_state=42)      
                # print('in build model, cv was null now cv=',cv)

            optimizer = GridSearchCV(self.model_obj, self.hyperparameter_grid, n_jobs=self.n_jobs,
                                     scoring=scoring_strategy_defaults(self.is_binary), cv=cv) #TODO instead use PredefinedSplit
            # optimizer = GridSearchCV(self.model_obj, self.hyperparameter_grid, n_jobs=self.n_jobs,
            #                              scoring=scoring_strategy_defaults(self.is_categorical))
            optimizer.fit(train_features, train_labels)
            self.model_obj.set_params(**optimizer.best_params_)
            self.hyperparameters = optimizer.best_params_

        else:
            logging.debug('Hyperparameter grid only has a single set of parameters, skipping grid search')
            self.hyperparameters = self.get_single_parameters()
            self.model_obj.set_params(**self.hyperparameters)

        # self.generate_cv_predictions(kfold_splitter,train_ids, train_features, train_labels)

        # Train the model on training data

        self.model_obj.fit(train_features, train_labels)
        
        # print(self.getOriginalRegressionCoefficients())
        

        # training_score = self.model_obj.score(train_features, train_labels)
        # self.training_stats['training_score'] = training_score
        # df_results=pd.DataFrame(results.cv_results_)
        # self.training_stats['training_cv_score'] = optimizer.best_score_
        # cv_score = cross_val_score(self.model_obj, train_features, train_labels, cv=kfold_splitter)
        # self.training_stats['cross_val_score'] = list(cv_score)
        # self.training_stats['oob_score'] = self.model_obj.oob_score_  #only for RF
        # print(self.training_stats)

        # Save space in database:
        self.df_training = None

        t2 = time.time()
        training_time = t2 - t1

        logging.debug('\n******************************************************************************************')
        logging.debug(f"Regressor{self.regressor_name}")
        logging.debug(f"Best model params{self.hyperparameters}")
        # print('training_cv_r2',self.training_stats['training_cv_r2'])
        # print('training_cv_q2', self.training_stats['training_cv_q2'])

        # print(r'Score for Training data = {score}'.format(score=training_score))
        logging.debug(f"Time to train model  = {training_time:.0f} seconds")
        logging.debug(f"modelDescription = {self.get_model_description()}")
        logging.debug('******************************************************************************************\n')

        self.training_stats['training_time'] = t2 - t1
        return self

    def build_cv_model(self, use_pmml_pipeline, descriptor_names=None, params={}):
        t1 = time.time()

        self.embedding = descriptor_names

        # Call prepare_instances without removing correlated descriptors
        if self.embedding is None:
            train_ids, train_labels, train_features, train_column_names, self.is_binary = \
                DFU.prepare_instances(self.df_training, "training", self.remove_log_p_descriptors, True)
            # Use columns selected by prepare_instances (in case logp descriptors were removed)
            self.embedding = train_column_names
        else:
            train_ids, train_labels, train_features, train_column_names, self.is_binary = \
                DFU.prepare_instances_with_preselected_descriptors(self.df_training, "training", self.embedding)
            # Use columns selected by prepare_instances (in case logp descriptors were removed)
            self.embedding = train_column_names

        # TODO: see if commenting out fixes the feature scaling warnings and remove/add back in if necessary
        if use_pmml_pipeline:  # do scaling here since not part of pipeline
            ss = StandardScaler()
            train_features = pd.DataFrame(ss.fit_transform(train_features), columns=train_features.columns)
            self.training_descriptor_means = ss.mean_.tolist()
            self.training_descriptor_std_devs = (
                    ss.var_ ** 0.5).tolist()  # TODO should it instead use the overall training set stdev instead of the CV training set stdev? Sometimes the CV will have a zero stddev during CV

        self.model_obj.set_params(**params)

        # Train the model on training data
        self.model_obj.fit(train_features, train_labels)

    # def generate_cv_predictions(self, kfold_splitter, train_ids, train_features, train_labels):
    #     """
    #     @author Todd Martin
    #     Does 5 fold CV of training set using final params and splitting
    #     Reports stats and the experimental and predicted values
    #
    #     This method currently doesnt not generate the same CV split every time. It has been replaced by running build_cv_modell
    #
    #     training_cv_r2  = Squared Pearson coeff = coefficient of determination
    #     training_cv_q2  = Q2_F3 see eqn 2 of Consonni et al, 2019 (https://onlinelibrary.wiley.com/doi/full/10.1002/minf.201800029)
    #
    #     training_cv_q2 = average value of Q2_F3 for the 5 folds
    #
    #     From OPERA paper:
    #     Different ways of calculating Q2 are available in the literature [50, 61, 62]. However, because RMSEP (and RMSE)
    #     depends on the scale reference, Q2 must fulfill the ability of R2 to be independent of the response scale [51].
    #     Also, to be a subjective representative of the true predictivity of a model, Q2 must be invariant for a fixed
    #     RMSEP value, be invariant to the splitting of the external data into subsets (ergodic principle), and correlate
    #     perfectly with RMSEP. This study used the Q2 formula below demonstrated by Todeschini et al. [51] because it is
    #     the only formula that fulfils all these requirements.
    #
    #     :param train_ids: smiles or DTXCIDs for training set
    #     :param kfold_splitter: splitter used to split into 5 folds
    #     :param train_features: X matrix for training set as dataframe
    #     :param train_labels: Experimental values for training set as list
    #     :return:
    #     """
    #     df_results_cv = pd.DataFrame()
    #
    #     q2 = 0  # initialize average q2
    #
    #     for i, (train_index, test_index) in enumerate(kfold_splitter.split(train_features)):
    #         df_exp = pd.DataFrame(train_labels, columns=['exp'])
    #         df_exp_train = df_exp.filter(items=train_index, axis=0)
    #         df_exp_test = df_exp.filter(items=test_index, axis=0)
    #
    #         df_ids = pd.DataFrame(train_ids, columns=['id'])
    #         df_ids_test = df_ids.filter(items=test_index, axis=0)
    #
    #         X_training = train_features.filter(items=train_index, axis=0)
    #         X_prediction = train_features.filter(items=test_index, axis=0)
    #
    #         self.model_obj.fit(X_training, df_exp_train)
    #         pred = self.model_obj.predict(X_prediction)
    #
    #         df_pred = pd.DataFrame(pred, columns=['pred'])
    #         df_exp_test.reset_index(drop=True, inplace=True)  # need to reset index otherwise it wont line up rows correctly
    #         df_pred.reset_index(drop=True, inplace=True)
    #         df_ids_test.reset_index(drop=True, inplace=True)
    #
    #         Ybar_tr = df_exp_train['exp'].sum()/df_exp_train.shape[0]
    #         sumN = ((df_exp_test['exp'] - df_pred['pred']) ** 2).sum() / df_pred.shape[0]
    #         sumD = ((df_exp_train['exp'] - Ybar_tr) ** 2).sum() / df_exp_train.shape[0]
    #
    #         q2i = 1 - sumN / sumD
    #
    #         q2 = q2 + q2i
    #
    #         colId = list(df_ids_test['id'])
    #         colExp = list(df_exp_test['exp'])
    #         colPred = list(df_pred['pred'])
    #         df_results = pd.DataFrame(list(zip(colId, colExp, colPred)), columns=['id', 'exp', 'pred'])
    #         df_results['split'] = i + 1
    #         r = df_results['exp'].corr(df_results['pred'])
    #
    #         r2 = r**2
    #         # print('r2 fold' + str(i), r2)
    #
    #         df_results_cv = df_results_cv.append(df_results)
    #
    #     # print(df_results_cv)
    #
    #     q2 = q2 / 5 # average value over 5 folds
    #     r = df_results_cv['exp'].corr(df_results_cv['pred'])
    #     self.training_stats['training_cv_q2'] = q2
    #     self.training_stats['training_cv_r2'] = r**2
    #     self.training_stats['training_cv_predictions'] = df_results_cv.to_dict('records')

    # print(df_results_cv.to_csv(index=False))

    # def fix_hyperparameter_grid(self):
    #
    #     if 'estimator__max_features' in self.hyperparameter_grid:
    #
    #         for max_features in self.hyperparameter_grid['estimator__max_features']:
    #             if max_features == 4 or max_features == 8:
    #                 if max_features > len(self.embedding):
    #                     self.hyperparameter_grid['estimator__max_features'].remove(max_features)
    #
    #     print(self.hyperparameter_grid)



    def create_plot(self, df_training, df_prediction, model_name, plot_type):

        train_ids, train_labels, train_features = DFU.prepare_prediction_instances(df_training, self.embedding) #only uses model descriptors
        pred_ids, pred_labels, pred_features = DFU.prepare_prediction_instances(df_prediction, self.embedding)

        # train_ids, train_labels, train_features,train_columns,train_is_binary = DFU.prepare_instances(df_training, 'training', remove_logp=False, remove_corr=False, remove_constant=False)
        # pred_ids, pred_labels, pred_features,pred_columns,pred_is_binary = DFU.prepare_instances(df_prediction, 'training', remove_logp=False, remove_corr=False, remove_constant=False)

        print('running the fit...')

        if plot_type == 'PCA':
            from sklearn.decomposition import PCA
            # Initialize PCA
            pca = PCA(n_components=2)
            # Fit PCA on the training data
            X_train = pca.fit_transform(train_features)
            # Transform the test data
            X_test = pca.transform(pred_features)

        elif plot_type == 'UMAP':
            import umap
            umap_model = umap.UMAP(n_components=2, random_state=42, n_neighbors=15,min_dist=0.1)
            # Fit and transform the training data
            X_train = umap_model.fit_transform(train_features)
            # Transform the test data
            X_test = umap_model.transform(pred_features)

        elif plot_type =='UMAP3d':
            # Fit UMAP to the training set
            import umap
            umap_3d = umap.UMAP(n_components=3, random_state=42)

            X_train = umap_3d.fit_transform(train_features)

            # Transform the prediction set using the fitted UMAP
            X_test = umap_3d.transform(pred_features)


        elif plot_type == 't-SNE':
            from sklearn.manifold import TSNE

            perplexity = 10
            # perplexity = 30
            # if df_prediction.shape[0] < perplexity:
            #     perplexity = df_prediction.shape[0] / 2
            # Initialize t-SNE
            tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)

            print('running the tsne fit')
            # Fit and transform the data
            X_train = tsne.fit_transform(train_features)

            # Separate Transformations: t-SNE is typically not used to transform new data after fitting because
            # it doesn't maintain an internal model for further transformations. However, for visualization, you can
            # fit-transform separately to compare sets

            X_test = tsne.fit_transform(pred_features)

        print('done')

        # Create a scatter plot
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 10))

        fontsize = 16
        # Add legend, labels, and title
        plt.legend(fontsize=fontsize)

        title = plot_type + ' Plot for ' + model_name
        plt.title(title, fontsize=fontsize)


        useLogScale = False

        if useLogScale:
            plt.xscale('log')
            plt.yscale('log')

        if '3d' in plot_type:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')

            # Plot training data
            ax.scatter(X_train[:, 0], X_train[:, 1], X_train[:, 2], c=train_labels, cmap='viridis', alpha=0.7,
                        label='Training Set')
            # Plot test data
            ax.scatter(X_test[:, 0], X_test[:, 1], X_test[:, 2], c=pred_labels, cmap='plasma', alpha=1.0, marker='x',
                        label='Prediction Set')

        else:
            # Plot training data
            plt.scatter(X_train[:, 0], X_train[:, 1], c=train_labels, cmap='viridis', alpha=0.7, label='Training Set')

            # Plot test data
            plt.scatter(X_test[:, 0], X_test[:, 1], c=pred_labels, cmap='plasma', alpha=1.0, marker='x',
                        label='Test Set')

        output_folder = 'datasets_v1_modeling/plots '+plot_type

        if plot_type == 'PCA':
            plt.xlabel('Principal Component 1', fontsize=fontsize)
            plt.ylabel('Principal Component 2', fontsize=fontsize)
        elif plot_type == 'UMAP':
            plt.xlabel('UMAP Component 1', fontsize=fontsize)
            plt.ylabel('UMAP Component 2', fontsize=fontsize)

        elif plot_type == 'UMAP3d':
            ax.set_xlabel('UMAP Component 1', fontsize=fontsize)
            ax.set_ylabel('UMAP Component 2', fontsize=fontsize)
            ax.set_zlabel('UMAP Component 3', fontsize=fontsize)
            ax.set_title(title, fontsize=fontsize)
            ax.legend()

        elif plot_type == 't-SNE':
            plt.xlabel('UMAP Component 1', fontsize=fontsize)
            plt.ylabel('UMAP Component 2', fontsize=fontsize)


        import os
        os.makedirs(output_folder, exist_ok=True)
        output_path = os.path.join(output_folder, title + '.png')
        plt.savefig(output_path, format='png', dpi=300, bbox_inches='tight')

        if 'All But' in model_name:
            plt.show()
        # Show the plot

        return "ok"


    def do_predictions(self, df_prediction, return_score=False):
        """Makes predictions using the trained model"""
        score = None
        # Prepare prediction instances using columns from training data
        pred_ids, pred_labels, pred_features = DFU.prepare_prediction_instances(df_prediction, self.embedding)

        def get_model_input(features):
            model_input = features
            if isinstance(self.model_obj, Pipeline) or _is_pmml_pipeline(self.model_obj):
                pipeline_steps = getattr(self.model_obj, 'steps', None) or []
                if pipeline_steps:
                    first_step = pipeline_steps[0][1]
                    if isinstance(first_step, StandardScaler) and not hasattr(first_step, 'feature_names_in_'):
                        model_input = features.to_numpy()
            return model_input

        def get_numeric_series(values):
            return pd.to_numeric(pd.Series(values), errors='coerce')


        # print("pred_features", pred_features)
        model_input = get_model_input(pred_features)
        
        feature_rename_map = getattr(self, "feature_rename_map", None)
        if feature_rename_map is not None:
            model_input = model_input.rename(columns=feature_rename_map)
            
        # print("model_input", model_input)
        # print('pred_labels',pred_labels)

        # print('Enter model.do_predictions')
        # print('Model description = ',self.get_model_description())
        # print('Model type = ', type(self.model_obj))

        # print(len(self.training_descriptor_means), len(self.training_descriptor_stds))

        # Perform scaling

        if hasattr(self, 'training_descriptor_means') and self.training_descriptor_means:
            print('normalizing prediction set using means and stdevs')

            # print(self.training_descriptor_means)
            # print(self.training_descriptor_std_devs)

            pred_features = pd.DataFrame(
                (np.array(pred_features) - self.training_descriptor_means) / self.training_descriptor_std_devs,
                columns=self.embedding)
            model_input = get_model_input(pred_features)

        # print('pred_features after scaling')
        # print(pred_features)
        # print(predictions)
        # print('is_categorical', self.is_binary)
        
        # print('in do_predictions, is_binary=',self.is_binary)
        
        num_categories = getattr(self, "num_categories", None)
        if self.is_binary and (num_categories is None or num_categories == 2):
        
            if _is_pypmml_model(self.model_obj):
                predictions = self.model_obj.predict(model_input)
                # Probability of class 1
                predictions = np.asarray(predictions[predictions.columns[1]], dtype=float)
                # Threshold at 0.5: >=0.5 -> 1, else 0
                preds = np.rint(predictions)

                y_true = get_numeric_series(pred_labels)
                mask = ~y_true.isna()
                if mask.sum() == 0:
                    # No valid labels; you’re likely running inference only
                    logging.debug("No true labels available; skipping balanced_accuracy_score.")
                    score = None
                else:
                    y_pred = np.asarray(preds, dtype=int)
                    score = balanced_accuracy_score(y_true[mask].astype(int), y_pred[mask])
        
            elif _is_pipeline_or_pmml_model(self.model_obj):
                # Probability of class 1
                predictions = self.model_obj.predict_proba(model_input)[:, 1]
                # Threshold at 0.5
                preds = np.rint(predictions)
                                

                y_true = pd.to_numeric(pd.Series(pred_labels), errors='coerce')
                mask = ~y_true.isna()
                if mask.sum() == 0:
                    # No valid labels; you’re likely running inference only
                    logging.debug("No true labels available; skipping balanced_accuracy_score.")
                    score = None
                else:
                    y_pred = np.asarray(preds, dtype=int)
                    score = balanced_accuracy_score(y_true[mask].astype(int), y_pred[mask])

            else:
                print("Cant handle ", type(self.model_obj))
                

            if score is not None:
                logging.debug(r'Balanced Accuracy for Test data = {score}'.format(score=score))
            else:
                logging.debug("Skipping Balanced Accuracy for Test data because labels are missing")

        
        elif self.is_binary and self.num_categories == 3:
            
            #TODO: do we need to somehow preserve the probabilities?
            #TODO make it work 
            
            probs = self.model_obj.predict_proba(model_input)
            classes = np.asarray(getattr(self.model_obj, "classes_", np.arange(probs.shape[1])))
            predictions = classes[np.argmax(probs, axis=1)]
            y_true = pd.to_numeric(pd.Series(pred_labels), errors="coerce")
            known = y_true.notna()
            if known.any():
                score = balanced_accuracy_score(y_true[known].astype(int), np.asarray(predictions)[known])
            # print(predictions)            
        
        elif not self.is_binary:

            # inputFolder = 'C:/Users/TMARTI02/OneDrive - Environmental Protection Agency (EPA)/000 Papers/2024 tetko challenge/modeling/'
            # pred_features.to_csv(inputFolder+'predfeatures.csv')

            predictions = self.model_obj.predict(model_input)
            # print([predictions])
            # print(type(self.model_obj).__name__)

            if _is_pypmml_model(self.model_obj):
                predictions = np.array(
                    predictions[predictions.columns[0]])  # TODO this might not work directly with kNN
            elif _is_pipeline_or_pmml_model(self.model_obj):
                predictions = np.array(predictions)
            else:
                print("Cant handle ", type(self.model_obj))

            # print(predictions)
            # print(pred_labels)

            if df_prediction.shape[0] > 1:
                pred_series = get_numeric_series(predictions)
                label_series = get_numeric_series(pred_labels)
                if pred_series.notna().all() and label_series.notna().all() and pred_series.nunique(dropna=True) > 1 and label_series.nunique(dropna=True) > 1:
                    score = stats.pearsonr(pred_series, label_series)[0]
                    score = score * score
                    logging.debug(r'R2 for Test data = {score}'.format(score=score))
                else:
                    logging.debug(
                        "Skipping R2 for Test data because predictions/labels are missing or constant"
                    )

        else:
            print("is_categorical is null")  # does this happen?
            pass

        # df = pd.DataFrame()
        # df['exp'] = pred_labels
        # df['pred'] = predictions
        # print(df.to_csv(index=False))

        # print(predictions)

        # Return predictions
        if not return_score:
            return predictions
        elif return_score:
            return score

    def do_predictions_RMSE(self, df_prediction):
        """Makes predictions using the trained model"""
        # Prepare prediction instances using columns from training data
        pred_ids, pred_labels, pred_features = DFU.prepare_prediction_instances(df_prediction, self.embedding)
        # print ('pred version 1.4')

        predictions = self.model_obj.predict(pred_features)

        RMSE = 0
        for index, pred in enumerate(predictions):
            exp = pred_labels[index]
            error = (exp - pred) * (exp - pred)
            RMSE = RMSE + error
            # print(exp,pred)

        RMSE = math.sqrt(RMSE / len(predictions))
        return RMSE


class KNN(Model):
    def __init__(self, df_training=None, remove_log_p_descriptors=False, n_jobs=1):
        Model.__init__(self, df_training, remove_log_p_descriptors, n_jobs=n_jobs)

        self.regressor_name = 'knn'
        self.qsar_method_version = '1.2'

        # self.hyperparameter_grid = {'estimator__n_neighbors': [5],
        #                         'estimator__weights': ['uniform', 'distance']}
        self.hyperparameter_grid = {'estimator__n_neighbors': [5], 'estimator__weights': [
            'distance']}  # keep it consistent between endpoints, match OPERA

        self.description = 'sklearn implementation of k-nearest neighbors'
        self.description_url = 'https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html'


class REG(Model):
    def __init__(self, df_training=None, remove_log_p_descriptors=False, n_jobs=1):
        Model.__init__(self, df_training, remove_log_p_descriptors, n_jobs=n_jobs)
        self.regressor_name = 'reg'
        self.version = '1.0'
        self.hyperparameter_grid = {}  
        self.description = 'python implementation of regression'
        self.description_url = 'https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html'




class GCM(Model):
    def __init__(self, df_training=None, remove_log_p_descriptors=False, n_jobs=1):
        Model.__init__(self, df_training, remove_log_p_descriptors, n_jobs=n_jobs)
        self.regressor_name = 'gcm'
        self.version = '1.0'
        self.hyperparameter_grid = {}  
        self.description = 'group contribution model multilinear regression model with frag descriptors >= min_count'
        self.description_url = 'https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html'


class HUBER(Model):
    def __init__(self, df_training=None, remove_log_p_descriptors=False, n_jobs=1):
        Model.__init__(self, df_training, remove_log_p_descriptors, n_jobs=n_jobs)
        self.regressor_name = 'huber'
        self.version = '1.0'
        self.hyperparameter_grid = {}
        self.description = 'group contribution model trained using Huber regression to improve robustness to outliers with frag descriptors >= min_count'
        self.description_url = 'https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.HuberRegressor.html'


class RANSAC(Model):
    def __init__(self, df_training=None, remove_log_p_descriptors=False, n_jobs=1):
        Model.__init__(self, df_training, remove_log_p_descriptors, n_jobs=n_jobs)
        self.regressor_name = "ransac"
        self.version = "1.0"
        self.hyperparameter_grid = {}
        self.description = "group contribution model trained using RANSAC (RANdom SAmple Consensus) to improve robustness to outliers with frag descriptors >= min_count"
        self.description_url = "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RANSACRegressor.html#sklearn.linear_model.RANSACRegressor"


class THEIL_SEN(Model):
    def __init__(self, df_training=None, remove_log_p_descriptors=False, n_jobs=1):
        Model.__init__(self, df_training, remove_log_p_descriptors, n_jobs=n_jobs)
        self.regressor_name = "theil_sen"
        self.version = "1.0"
        self.hyperparameter_grid = {}
        self.description = "group contribution model trained using a Theil-Sen estimator to improve robustness to outliers with frag descriptors >= min_count"
        self.description_url = "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.TheilSenRegressor.html#sklearn.linear_model.TheilSenRegressor"


class LAS(Model):
    def __init__(self, df_training=None, remove_log_p_descriptors=False, n_jobs=1):
        Model.__init__(self, df_training, remove_log_p_descriptors, n_jobs=n_jobs)
        self.regressor_name = 'las'
        self.qsar_method_version = '1.0'
        # self.hyperparameter_grid = {'estimator__alpha': [np.round(i, 5) for i in np.logspace(-5, 0, num=26)],'estimator__max_iter': [1000000]}
        self.hyperparameter_grid = {'estimator__alpha': [np.round(i, 5) for i in np.logspace(-4, 0, num=20)],
                                    'estimator__max_iter': [1000000]}
        # self.hyperparameter_grid = {'estimator__alpha': [np.round(i, 4) for i in np.linspace(0,1,10000)],'estimator__max_iter': [1000000]}
        # self.hyperparameter_grid = {'estimator__alpha': [np.round(i, 5) for i in np.logspace(-4, 0, num=50)],
        #                            'estimator__max_iter': [1000000], 'estimator__tol': [1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3]}
        # self.hyperparameter_grid = {}

        # print(self.hyperparameter_grid)

        self.description = 'python implementation of lasso'
        self.description_url = 'https://scikit-learn.org/stable/modules/classes.html#module-sklearn.linear_model'
       

class XGB(Model):
    def __init__(self, df_training=None, remove_log_p_descriptors=False, n_jobs=1):
        Model.__init__(self, df_training, remove_log_p_descriptors, n_jobs=n_jobs)
        self.regressor_name = 'xgb'

        # self.hyperparameter_grid = {'estimator__booster':['gbtree', 'gblinear','dart']}  #other two make it run a lot slower

        self.version = '1.3'
        self.hyperparameter_grid = {'estimator__booster': ['gbtree']}

        # self.version = '1.4'
        # self.hyperparameter_grid = {'estimator__n_estimators': [50, 100], 'estimator__eta': [0.1, 0.2, 0.3],
        #                             'estimator__gamma': [0, 1, 10], 'estimator__max_depth': [3, 6, 9, 12],
        #                             'estimator__min_child_weight': [1, 3, 5], 'estimator__subsample': [0.5, 1]}

        self.description = 'python implementation of extreme gradient boosting'
        self.description_url = 'https://xgboost.readthedocs.io/en/stable/tutorials/model.html'


class LGB(Model):
    def __init__(self, df_training=None, remove_log_p_descriptors=False, n_jobs=1):
        Model.__init__(self, df_training, remove_log_p_descriptors, n_jobs=n_jobs)
        self.regressor_name = 'lgb'

        # self.hyperparameter_grid = {'estimator__booster':['gbtree', 'gblinear','dart']}  #other two make it run a lot slower

        self.qsar_method_version = '1.0'

        # 'weight': The default for , this represents the number of times a feature is used to split data across all trees.
        # 'gain': The default for the scikit-learn API's attribute, this is the average gain across all splits where the feature is used. Gain is the improvement in accuracy from a feature on its branches.
        # 'cover': Represents the average coverage across all splits where the feature is used. Coverage is the number of samples affected by the split.
        # 'total_gain': The total gain across all splits where the feature is used. It's the sum of gain across all splits in all trees.
        # 'total_cover': The total coverage across all splits where the feature is used. It's the sum of cover across all splits in all trees.

        # print('importance_type',importance_type)
        self.hyperparameter_grid = {}
        self.description = 'python implementation of lgb'
        self.description_url = 'https://lightgbm.readthedocs.io/en/latest/index.html'


class SVM(Model):
    def __init__(self, df_training=None, remove_log_p_descriptors=False, n_jobs=20):
        Model.__init__(self, df_training, remove_log_p_descriptors, n_jobs=n_jobs)
        self.regressor_name = "svm"

        # Following grid takes way too long:
        # self.c_space = list([10 ** x for x in range(-3, 3)])
        # self.gamma_space = [np.power(2, i) / 1000.0 for i in range(0, 10, 2)]
        # self.gamma_space.append('scale')
        # self.gamma_space.append('auto')

        # self.hyperparameter_grid = {"estimator__C": [10 ** n for n in range(-3, 4)],
        #                         "estimator__kernel": ["linear", "poly", "rbf"],
        #                         "estimator__gamma": [10 ** n for n in range(-3, 4)]}

        self.qsar_method_version = '1.4'
        self.c_space = [1, 10, 100]
        self.gamma_space = ['scale', 'auto']
        self.hyperparameter_grid = {"estimator__C": self.c_space, "estimator__gamma": self.gamma_space}

        self.description = 'sklearn implementation of SVM using SVR for regression' \
                           ' or SVC for classification'
        self.description_url = 'https://scikit-learn.org/stable/modules/svm.html'


class RF(Model):
    def __init__(self, df_training=None, remove_log_p_descriptors=False, n_jobs=20):
        Model.__init__(self, df_training, remove_log_p_descriptors, n_jobs=n_jobs)
        self.regressor_name = "rf"

        self.version = '1.4'
        self.hyperparameter_grid = {'estimator__max_features': ['sqrt', 'log2'],
                                     'estimator__min_impurity_decrease': [10 ** x for x in range(-5, 0)],
                                     'estimator__n_estimators': [10, 100, 250, 500]}

        # following didnt seem to help at all for predicting PFAS properties:
        # self.hyperparameter_grid = {"estimator__max_features": ["sqrt", "log2"],
        #                         'estimator__n_estimators': [10, 100, 200, 400],
        #                         'estimator__min_samples_leaf': [1, 2, 4, 8]}

        # self.hyperparameter_grid = {'estimator__max_features': ['sqrt', 'log2', 4],
        #                         'estimator__min_impurity_decrease': [10 ** x for x in range(-5, 0)],   append 0!
        #                         'estimator__n_estimators': [10, 100, 250, 500]}

        # self.version = '1.6'
        # self.hyperparameter_grid = {"estimator__max_features": ["sqrt", "log2"]}

        # self.version = '1.7'
        # self.hyperparameter_grid = {"estimator__max_features": ["sqrt", 1],
        #                             "estimator__n_estimators": [50, 100, 150, 300],
        #                             "estimator__max_depth": [50, 100, 200],
        #                             "estimator__min_samples_split": [2, 5, 10],
        #                             "estimator__max_samples": [0.25, 0.50, 1.0]}

        # self.version = '1.8'
        # min_impurity_decrease = [10 ** x for x in range(-5, 0)]
        # min_impurity_decrease.append(0)
        # self.hyperparameter_grid = {"estimator__max_features": ["sqrt", "log2", None],
        #                             "estimator__n_estimators": [50, 100, 150, 300],
        #                             "estimator__min_impurity_decrease": min_impurity_decrease
        #                             }
        
        

        self.description = 'sklearn implementation of random forest'
        self.description_url = 'https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html'


class ModelDescription:
    def __init__(self, model: Model):
        """Describes parameters of the current method"""

        self.modelId = model.modelId
        self.modelName = model.modelName
        self.modelSource = model.modelSource
        
        
        # self.qsar_method = model.regressor_name

        if model.regressor_name:
            self.qsar_method = model.regressor_name
        elif model.qsar_method:
            self.qsar_method = model.qsar_method

        if hasattr(model, "version"):
            self.qsar_method_version = model.version
        if hasattr(model, "qsar_method_version"):
            self.qsar_method_version = model.qsar_method_version


        if model.modelStatistics:
            self.modelStatistics = model.modelStatistics

        self.description = model.description
        self.description_url = model.description_url
        self.datasetName = model.datasetName
        self.datasetDescription = model.datasetDescription
        
        self.embedding = model.embedding
        
        self.unitsModel = model.unitsModel
        self.unitsDisplay = model.unitsDisplay
        
        self.propertyName = model.propertyName
        self.propertyDescription = model.propertyDescription
        
        self.descriptorService = model.descriptorService
        self.splittingName = model.splittingName
        self.applicabilityDomainName = model.applicabilityDomainName
        
        self.numTraining = model.num_training
        self.numPrediction = model.num_prediction
        
        self.omitSalts = model.omitSalts
        self.qsarReadyRuleSet = model.qsarReadyRuleSet
        self.is_binary = model.is_binary
        
        if hasattr(model, "num_categories"):
            self.num_categories = model.num_categories
        
        self.remove_log_p_descriptors = model.remove_log_p_descriptors
        self.hyperparameter_grid = model.hyperparameter_grid
        self.hyperparameters = model.hyperparameters  # final hyperparameters
        self.training_stats = model.training_stats
        self.use_pmml = model.use_pmml

        # New Attributes
        self.externalDatasetName = getattr(model, "external_dataset_name", None)

        self.numExternal = getattr(model, "num_external", None)

        if hasattr(model, "training_descriptor_std_devs"):
            self.scale_features = False
            self.training_descriptor_std_devs = model.training_descriptor_std_devs
            self.training_descriptor_means = model.training_descriptor_means
        else:
            self.scale_features = True
            
                
        if hasattr(model, "self.feature_rename_map"):
            self.feature_rename_map=model.feature_rename_map
            

    def to_json(self):
        """Returns description as a JSON"""
        return json.dumps(self.__dict__) # TODO make dict to put them in custom order


def runExamples():
    import model_ws_utilities

    # %% Test Script
    # opera_path = r"C:\Users\ncharest\OneDrive - Environmental Protection Agency (EPA)\Profile\Documents\data_sets\OPERA_TEST_DataSetsBenchmark\DataSetsBenchmark\Water solubility OPERA\{filename}"
    # training_df = DFU.load_df_from_file(opera_path.format(filename=r"Water solubility OPERA T.E.S.T. 5.1 training.tsv"),
    # pred_df = DFU.load_df_from_file(opera_path.format(filename=r"Water solubility OPERA T.E.S.T. 5.1 prediction.tsv"),

    # mainFolder = "C:/Users/TMARTI02/OneDrive - Environmental Protection Agency (EPA)/0 java/QSAR_Model_Building/data/DataSetsBenchmarkTEST_Toxicity/"
    # endpoint ="LC50"
    # training_tsv_path = mainFolder + endpoint + '/' + endpoint + '_training_set-2d.csv'
    # prediction_tsv_path = mainFolder + endpoint + '/' + endpoint + '_prediction_set-2d.csv'

    mainFolder = "C:/Users/TMARTI02/OneDrive - Environmental Protection Agency (EPA)/0 python/modeling services/pf_python_modelbuilding/datasets_exp_prop/"
    training_tsv_path = mainFolder + 'exp_prop_96HR_FHM_LC50_v1 modeling_WebTEST-default_RND_REPRESENTATIVE_training.tsv'
    prediction_tsv_path = mainFolder + 'exp_prop_96HR_FHM_LC50_v1 modeling_WebTEST-default_RND_REPRESENTATIVE_prediction.tsv'

    training_df = DFU.load_df_from_file(training_tsv_path, sep='\t')
    pred_df = DFU.load_df_from_file(prediction_tsv_path, sep='\t')

    # Demonstrate KNN usage
    print(r"Executing KNN")
    model = model_ws_utilities.instantiateModel(training_df, n_jobs=8, qsar_method='knn', remove_log_p=False,
                                                use_pmml_pipeline=False, scale_features=False)
    model.build_model(False, False,
                      None)  # Note we now handle using an embedding by passing a descriptor_names list. By default it is a None type -- this will use all descriptors in df
    test_score = model.do_predictions(pred_df, return_score=True)

    # Demonstrate RF usage
    print(r"Executing RF")
    model = model_ws_utilities.instantiateModel(training_df, n_jobs=8, qsar_method='rf', remove_log_p=False,
                                                use_pmml_pipeline=False, scale_features=False)
    model.build_model(False, False, None)
    test_score = model.do_predictions(pred_df, return_score=True)

    # Demonstrate SVM usage
    print(r"Executing SVM")
    model = model_ws_utilities.instantiateModel(training_df, n_jobs=8, qsar_method='svm', remove_log_p=False,
                                                use_pmml_pipeline=False, scale_features=False)

    model.build_model(False, False, None)
    test_score = model.do_predictions(pred_df, return_score=True)

    print(r"Executing XGB")
    model = model_ws_utilities.instantiateModel(training_df, n_jobs=8, qsar_method='xgb', remove_log_p=False,
                                                use_pmml_pipeline=False, scale_features=False)
    model.build_model(False, False, None)
    test_score = model.do_predictions(pred_df, return_score=True)


if __name__ == "__main__":
    runExamples()
