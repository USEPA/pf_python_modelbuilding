"""
@author Todd Martin, 2025
This version uses ModelResults as a dict loaded from json string
(cant use code completion but more robust to changes in class structure)
"""

from dominate import document
from dominate.tags import *
import logging
import pandas as pd
import json
import math
from typing import List, Dict, Any, Optional
import traceback
import matplotlib

from utils import print_first_row

matplotlib.use("Agg")  # Use a non-interactive backend
import matplotlib.pyplot as plt

from decimal import Decimal, getcontext, ROUND_HALF_UP, InvalidOperation
from util.chemical_image_utils import resolve_report_image_src
from util import predict_constants as pc

urlChemicalDetails = "https://comptox.epa.gov/dashboard/chemical/details/"
urlExperimentalApi="/api/predictor_models/experimental"


import numpy as np
import base64, io
from urllib.parse import quote

from typing import Final
add_exp_link: Final[bool] = True #could move to environment variable if desired


def createAnalogTile(analog, i, md, align):
    analog_td = td(align=align)

    if "distance" in analog:
        analog_td += b("Distance:"), " " + format2(analog["distance"]), br()
    else:
        analog_td += b("Neighbor:"), " " + str(i + 1), br()

    cid = analog.get("cid")
    dataset_name = md.get("datasetName", "")

    if md["propertyIsBinary"]:
        exp = get_formatted_value(True, analog["exp"], -1)
    else:
        exp = get_formatted_value(False, analog["exp"], 3)

    if add_exp_link:
        exp_url = (
            f"{urlExperimentalApi}?report_format=html"
            f"&identifier={quote(str(cid))}"
            f"&dataset_name={quote(str(dataset_name))}"
        )
        analog_td += b("Measured: "), a(exp, href=exp_url, target="_blank"), br()
    else:
        analog_td += b("Measured: "), exp, br()

    if md["propertyIsBinary"]:
        pred = get_formatted_value(True, analog["pred"], -1)
        analog_td += b("Predicted: "), pred, br()
    else:
        pred = get_formatted_value(False, analog["pred"], 3)
        analog_td += b("Predicted: "), pred, br()

    image_src = resolve_report_image_src(analog, width=150, height=150)
    if image_src:
        imgTitle = "Analog Image for " + analog["name"]
        analog_td += img(
            src=image_src,
            border="1",
            alt=imgTitle,
            title=imgTitle,
            width="150",
            height="150",
        ), br()

    sid = analog.get("sid")
    if isinstance(sid, str) and sid.strip():
        analog_td += a(
            sid,
            href=f"{urlChemicalDetails}{sid}",
            title=f"{sid} on the Chemicals Dashboard",
            target="_blank",
        )
    elif "cid" in analog:
        analog_td += span(analog["cid"])

    return analog_td

def get_formatted_value(format_as_integer: bool, dvalue: float, nsig: int):
    if dvalue is None or (isinstance(dvalue, float) and math.isnan(dvalue)):
        return "N/A"

    try:
        if format_as_integer:
            return format(dvalue, ".2f")

        if dvalue != 0 and (abs(dvalue) < 0.1 or abs(dvalue) > 1e3):
            return format(dvalue, ".2E")

        return set_significant_digits(dvalue, nsig)

    except Exception:
        traceback.print_exc()
        return None


def set_significant_digits(value, significant_digits):
    if significant_digits < 0:
        raise ValueError("Significant digits must be non-negative")

    getcontext().prec = significant_digits

    try:
        if isinstance(value, float):
            value = format(value, ".10g")

        getcontext().prec = significant_digits + 5
        decimal_value = Decimal(value)
        quantized_value = decimal_value.quantize(
            Decimal("1e-{0}".format(significant_digits - 1)),
            rounding=ROUND_HALF_UP,
        )
        return str(quantized_value)
    except (InvalidOperation, ValueError) as e:
        print(e)
        return "error:" + str(value)


def format2(value):
    return f"{value:.2f}" if value is not None else "N/A"


def fmt_val(v: Any, default: str = "—") -> str:
    if v is None:
        return default
    if isinstance(v, float) and math.isnan(v):
        return default
    s = str(v)
    return s if s.strip() != "" else default


def fmt_num(n: Optional[float], precision: int = 6) -> str:
    if n is None or (isinstance(n, float) and math.isnan(n)):
        return "—"
    if isinstance(n, int) or (isinstance(n, float) and n.is_integer()):
        return str(int(n))
    return f"{round(float(n), precision)}"


class ReportCreator:

    class ChemicalIdentifiersSection:
        def create_chemical_identifiers_table(self, chemical):
            chemical = chemical or {}
            with table(border="0", width="100%"):
                with tbody():
                    with tr(bgcolor="black"):
                        with td():
                            font("Chemical Identifiers", color="white")
                    with tr():
                        my_td = td()
                        my_td += b("Preferred name:"), " " + fmt_val(chemical.get("name"), "N/A"), br()
                        my_td += b("DTXSID:"), " " + fmt_val(chemical.get("sid"), "N/A"), br()
                        my_td += b("DTXCID:"), " " + fmt_val(chemical.get("cid"), "N/A"), br()
                        my_td += b("CASRN:"), " " + fmt_val(chemical.get("casrn"), "N/A"), br()

                        average_mass = chemical.get("averageMass")
                        if fmt_val(average_mass, ""):
                            try:
                                mass_text = "{:.2f}".format(float(average_mass))
                            except (TypeError, ValueError):
                                mass_text = fmt_val(average_mass, "N/A")
                            my_td += b("Molecular weight:"), " " + mass_text, br()
                        else:
                            my_td += b("Molecular weight:"), " N/A", br()

    class ModelResultsSection:
        def create_model_results_table(self, report):
            md = report["modelDetails"]
            mr = report["modelResults"]
        
            with table(border="0", width="100%"):
                with tbody():
                    with tr(bgcolor="black"):
                        with td():
                            font("Model Results", color="white")
        
                    with tr():
                        my_td = td()
    
                        # my_td += b("Model name:"), " " + md["modelName"], br()
                        
                        my_td += b("Model name:"), " " + md["modelName"],
                        
                        # link_qmrf = model_file_api + "?modelId="+report["modelDetails"].modelId+"&typeId=1"
                        # link_excel = model_file_api + "?modelId="+report["modelDetails"].modelId+"&typeId=2"
                        links = [(md.get("urlQMRF"), 'QMRF', 'Model summary in QSAR Model Reporting Format'),
                                 (md.get("urlExcelSummary"), 'Excel summary', 'All model details in Excel format')]
                        links = [link for link in links if link[0]]
                        if links:
                            my_td += " ("
                            for index, (url, label, title) in enumerate(links):
                                if index:
                                    my_td += ", "
                                my_td += a(label, href=url, title=title, target="_blank")
                            my_td += ")"
                        my_td += br()
                        
                        my_td += b("Model method:"), a(md["modelMethod"], title=md["modelMethodDescription"], href=md["modelMethodDescriptionURL"], target="_blank"), br()
                        my_td += b("Model source:"), " " + md["modelSource"], br()
        
                        my_td += b("Property name:"), " " + md["propertyName"], br()
                        my_td += b("Property description:"), " " + md["propertyDescription"], br()
        
                        val_model = mr.get("experimentalValueUnitsModel")
                        is_missing = (val_model is None) or (isinstance(val_model, float) and math.isnan(val_model))
        
                        if not is_missing:
                            str_exp_model_units = get_formatted_value(md["propertyIsBinary"], val_model, 3)
        
                            my_td += b("Experimental value:"), " "
        
                            if add_exp_link:
                                cid = report.get("chemicalIdentifiers", {}).get("cid", "")
                                dataset_name = md.get("datasetName", "")
        
                                exp_url = (
                                    f"{urlExperimentalApi}?report_format=html"
                                    f"&identifier={quote(str(cid))}"
                                    f"&dataset_name={quote(str(dataset_name))}"
                                )
                                my_td += a(f"{str_exp_model_units}", href=exp_url, target="_blank")
                            else:
                                my_td += str_exp_model_units
        
                            my_td += f" {md['unitsModel']}"
        
                            if md["unitsDisplay"] != md["unitsModel"]:
                                val_disp = mr.get("experimentalValueUnitsDisplay")
                                is_disp_missing = (val_disp is None) or (isinstance(val_disp, float) and math.isnan(val_disp))
                                if not is_disp_missing:
                                    str_exp_display_units = get_formatted_value(md["propertyIsBinary"], val_disp, 3)
                                    my_td += f" = {str_exp_display_units} {md['unitsDisplay']}"
        
                            exp_set = mr.get("experimentalValueSet")
                            if exp_set:
                                my_td += f" (in {exp_set.lower()} set)"
                            my_td += br()
                        else:
                            my_td += b("Experimental value:"), " N/A", br()
        
                        str_pred_model_units = get_formatted_value(md["propertyIsBinary"], mr["predictionValueUnitsModel"], 3)
        
                        if mr["predictionError"]:
                            my_td += b("Predicted value:"), " N/A", br()
                            my_td += b("Prediction error:"), " "
                            my_td += b(span(mr["predictionError"], style="color:red")), br()
                        else:
                            if md["propertyIsBinary"] and md["unitsModel"] != "Multiclass":
                                binary = int(mr["predictionValueUnitsModel"] >= 0.5)
                                my_td += b("Predicted value:")
                                my_td += f" {str_pred_model_units} \u2794 {binary} {md['unitsModel']}"
                            else:
                                my_td += b("Predicted value:"), " " + str_pred_model_units + " " + md["unitsModel"]
        
                            if md["unitsDisplay"] != md["unitsModel"]:
                                str_pred_display_units = get_formatted_value(md["propertyIsBinary"], mr["predictionValueUnitsDisplay"], 3)
                                my_td += " = " + str_pred_display_units + " " + md["unitsDisplay"], br()
                            else:
                                my_td += br()
        
                            self.addApplicabilityDomains(md, mr, my_td)

        def addApplicabilityDomains(self, md, mr, my_td):
            my_td += b("Applicability domains:")
            my_td += br()

            with my_td:
                with table(style="table-layout: fixed; width: 100%; border: 0; padding: 0; margin: 0; border-collapse: collapse;"):
                    with tr():
                        for ad in mr["adEstimates"]:
                            with td(style="vertical-align: top; padding: 0; margin: 0; padding-left: 20px;"):
                                method = ad["adMethod"]["name"]

                                if method == pc.Applicability_Domain_TEST_Embedding_Euclidean:
                                    self.addAnalogADTable(ad, md)
                                elif method == pc.Applicability_Domain_TEST_Fragment_Counts:
                                    self.addFragmentADTable(ad)
                                else:
                                    print("TODO handle " + method + " in addApplicabilityDomains")

        def add_ad_conclusion(self, ad, container):
            if ad.get("conclusion") == "Inside":
                container.add(span("Inside AD", style="color: green;"))
                container.add(" (" + ad["reasoning"] + ")")
            elif ad.get("conclusion") == "Outside":
                container.add(span("Outside AD", style="color: red;"))
                container.add(" (" + ad["reasoning"] + ")")
            else:
                container.add(span("AD unknown", style="color: #805500;"))
                container.add(" (" + str(ad.get("reasoning") or "Insufficient data to determine applicability") + ")")

        def addAnalogADTable(self, ad, md):
            b("AD measure: "), span("Avg. distance to training set analogs < cutoff value"), br()

            with span() as container:
                container.add(b("AD result: "))
                self.add_ad_conclusion(ad, container)

            br(), br()

            with table():
                cap = caption()
                unitsModel = md["unitsModel"]
                cap += f"Training analogs (values in {unitsModel}, CV predictions)"

                with tbody():
                    tr()
                    analogs = ad.get("analogs") or []
                    for i in range(len(analogs)):
                        createAnalogTile(analogs[i], i, md, "left")

        def addFragmentADTable(self, ad):
            b("AD measure: "), span("If the fragment counts are within the range for the training set"), br()

            with span() as container:
                container.add(b("AD result: "))
                self.add_ad_conclusion(ad, container)

            with table(cellspacing="0", cellpadding="5", border="1"):
                cap = caption()

                with tr(style="background-color: #d3d3d3"):
                    th("Fragment")
                    th("Test Chemical")
                    th("Training Min")
                    th("Training Max")

                with tbody():
                    haveOne = False
                    haveTwo = False
                    for fragment in ad.get("fragment_table") or []:
                        # Retrieve values
            
                        # Determine if the row should be highlighted
                        if "**" in fragment["fragment"]:
                            row_style = "background-color: orange;"
                            haveTwo = True
                        elif "*" in fragment["fragment"]:
                            row_style = "background-color: pink;"
                            haveOne = True
                        else:
                            row_style = "background-color: #E4FAE4;"

                        with tr(style=row_style):
                            td(fragment["fragment"])
                            td(fragment["test_value"], align="center")
                            td(fragment["training_min"], align="center")
                            td(fragment["training_max"], align="center")

                ad_status_text = span()
                cap.add(ad_status_text)
                cap += br()
                cap += "Fragment counts for test chemical"

            if haveOne:
                with div(style="margin-top: 6px;"):
                    span("* fragment is not in training set range")
            if haveTwo:
                with div(style="margin-top: 6px;"):
                    span("** fragment does not appear in the model")

    class ModelPerformanceSection:
        def write_model_performance(self, md):
            with table(border="0", width="100%", cellpadding="10"):
                with tbody():
                    with tr(bgcolor="black"):
                        with td(colspan="3"):
                            font("Model performance", color="white")
                    with tr():
                        if not md["propertyIsBinary"]:
                            with td(align="center"):
                                img(src=md["imgSrcPlotScatter"], alt="Scatter plot for " + md["modelName"], height=400)

                        with td(align="center"):
                            img(src=md["imgSrcPlotHistogram"], alt="Histogram plot for " + md["modelName"], height=400)
                        with td(align="left"):
                            self.addStatsTableTraining(md)
                            br()
                            self.addStatsTableTest(md)

                            with p():
                                span("R")
                                sup("2")
                                span(" = Pearson correlation coefficient, RMSE = root mean squared error, MAE = mean absolute error")
                            br()
                            self.addModelVariablesTable(md)

        def addStatsTableTraining(self, md):
            ms = md["performance"]
            train_size = ms["train"].get("N")
            size_suffix = f", n={train_size}" if train_size is not None else ""
        
            # Detect 3-class mode
            num_categories = getattr(md, "num_categories", None)
            if num_categories is None and isinstance(md, dict):
                num_categories = md.get("num_categories", md.get("numCategories", None))

            is_three_class = md.get("propertyIsBinary", False) and num_categories == 3 if isinstance(md, dict) else getattr(md, "propertyIsBinary", False) and num_categories == 3

            with table(border=1, cellpadding="0", cellspacing="0", width="100%"):
                caption("Model Training Set Statistics")

                with tbody():
                    if md["propertyIsBinary"] and not is_three_class:
                        with tr():
                            td(f"Training (80%{size_suffix})", colspan="3", align="center", style="background-color: #d3d3d3; width: 25%;")
                            td(f"5-fold CV (80%{size_suffix})", colspan="3", align="center", style="background-color: #ccffcc; width: 25%;")
        
                        with tr():
                            for _ in range(2):
                                td("BA", align="center")
                                td("SN", align="center")
                                td("SP", align="center")

                        with tr():
                            td(format2(ms["train"].get("BA")), align="center")
                            td(format2(ms["train"].get("SN")), align="center")
                            td(format2(ms["train"].get("SP")), align="center")

                            td(format2(ms["fiveFoldICV"].get("BA")), align="center")
                            td(format2(ms["fiveFoldICV"].get("SN")), align="center")
                            td(format2(ms["fiveFoldICV"].get("SP")), align="center")

                    elif is_three_class:
                        with tr():
                            td(f"Training (80%{size_suffix})", colspan="4", align="center", style="background-color: #d3d3d3; width: 25%;")
                            td(f"5-fold CV (80%{size_suffix})", colspan="4", align="center", style="background-color: #ccffcc; width: 25%;")
        
                        with tr():
                            for _ in range(2):
                                td("BA", align="center")
                                td("Recall Class 0", align="center")
                                td("Recall Class 1", align="center")
                                td("Recall Class 2", align="center")

                        with tr():
                            td(format2(ms["train"].get("BA")), align="center")
                            td(format2(ms["train"].get("RECALL_CLASS_0")), align="center")
                            td(format2(ms["train"].get("RECALL_CLASS_1")), align="center")
                            td(format2(ms["train"].get("RECALL_CLASS_2")), align="center")

                            td(format2(ms["fiveFoldICV"].get("BA")), align="center")
                            td(format2(ms["fiveFoldICV"].get("RECALL_CLASS_0")), align="center")
                            td(format2(ms["fiveFoldICV"].get("RECALL_CLASS_1")), align="center")
                            td(format2(ms["fiveFoldICV"].get("RECALL_CLASS_2")), align="center")

                    else:
                        with tr():
                            td(f"Training (80%{size_suffix})", colspan="3", align="center", style="background-color: #d3d3d3; width: 25%;")
                            td(f"5-fold CV (80%{size_suffix})", colspan="3", align="center", style="background-color: #ccffcc; width: 25%;")
        
                        with tr():
                            for _ in range(2):
                                td(["R", sup("2")], align="center")
                                td("RMSE", align="center")
                                td("MAE", align="center")

                        with tr():
                            td(format2(ms["train"].get("R2")), align="center")
                            td(format2(ms["train"].get("RMSE")), align="center")
                            td(format2(ms["train"].get("MAE")), align="center")

                            td(format2(ms["fiveFoldICV"].get("R2")), align="center")
                            td(format2(ms["fiveFoldICV"].get("RMSE")), align="center")
                            td(format2(ms["fiveFoldICV"].get("MAE")), align="center")

        def get_variable_definition_df(self):
            from pathlib import Path
            BASE_DIR = Path(__file__).resolve().parent
            RESOURCES_DIR = BASE_DIR / "resources"
            tsv_path = RESOURCES_DIR / "variable definitions.txt"
            df_defs = pd.read_csv(tsv_path, sep="\t", dtype=str)
            return df_defs

        def writeVariablesTable(self, md, showSetColumn=False):
            df_defs = self.get_variable_definition_df()
            
            variables = md["embedding"]
            descriptorService=md["descriptorService"]
        
            # Normalize descriptorService for matching
            target_set = self.get_service_name(descriptorService)
            # Filter by symbol and set
            df_vars = df_defs[
                df_defs["Symbol"].isin(variables) &
                (df_defs["Set"] == target_set)
            ].copy()
        
            # Preserve variable order as passed in
            df_vars["Symbol"] = pd.Categorical(df_vars["Symbol"], categories=variables, ordered=True)
            df_vars = df_vars.sort_values("Symbol").reset_index(drop=True)
        
            # Optionally hide the Set column
            if not showSetColumn and "Set" in df_vars.columns:
                df_vars = df_vars.drop(columns=["Set"])
        
            with table(border=1, cellpadding="5", cellspacing="0", width="100%"):
                caption("Model Variables")
                with thead():
                    with tr():
                        for col in df_vars.columns:
                            th(str(col), style="background-color: #d3d3d3;")
                with tbody():
                    for _, row in df_vars.iterrows():
                        with tr():
                            for val in row:
                                td("" if pd.isna(val) else str(val))


        def get_service_name(self, descriptorService):
            # In model details, descriptor service is stored as webtest rather than WebTEST-default          should we change it so this method isnt needed?"""
            # TODO: change the model metadata so this method isnt needed?
            # TODO: can also look up from descriptor_sets table in the database
             
            service = (descriptorService or "").strip()
            
            if service.lower() == "webtest":
                target_set = "WebTEST-default"
            else:
                target_set = service
                print("handle "+descriptorService+" in get_service_name() method, needed for getting correct descriptor definitions")
            return target_set

        def merge_coefficients_with_definition(self, md, df_defs: pd.DataFrame) -> pd.DataFrame:
            
            model_coefficients = md["modelCoefficients"]
            
            coeff_df = pd.DataFrame(model_coefficients)
            
            if "name" not in coeff_df.columns:
                raise ValueError("Each coefficient dict must have a 'name' key")
            
            descriptorService=md["descriptorService"]
        
            # Normalize descriptorService for matching:
            target_set = self.get_service_name(descriptorService)

            df_defs_filtered = df_defs[df_defs["Set"] == target_set].copy()
            
            merged = coeff_df.merge(
                df_defs_filtered[["Symbol", "Definition", "Category"]],
                left_on="name",
                right_on="Symbol",
                how="left"
            ).drop(columns=["Symbol"])
            return merged

        def writeModelCoefficientsTable(self, md):

            df_defs = self.get_variable_definition_df()
            df_coeffs = self.merge_coefficients_with_definition(md, df_defs)

            with table(border=1, cellpadding="5", cellspacing="0", width="100%"):
                caption("Model Coefficients")
                with thead():
                    with tr():
                        th("Variable", style="background-color: #d3d3d3;")
                        th("Definition", style="background-color: #d3d3d3;")
                        th("Coefficient", style="background-color: #d3d3d3;")
                        th("Standard Error", style="background-color: #d3d3d3;")
                with tbody():
                    for coefficient in df_coeffs.itertuples():
                        with tr():
                            td(coefficient.name)
                            if coefficient.name == "Intercept":
                                td("Model intercept")
                            else:
                                td(coefficient.Definition)
                            td(get_formatted_value(False, coefficient.coefficient, 4))
                            td(get_formatted_value(False, coefficient.std_error, 4))
                            
                            

        def addModelVariablesTable(self, md):
            variables = md["embedding"]
            if len(variables) > 150:
                return
            if "modelCoefficients" in md and md["modelCoefficients"] is not None:
                self.writeModelCoefficientsTable(md)
            else:
                self.writeVariablesTable(md)

        def addStatsTableTest(self, md):
            ms = md["performance"]
            set_name = "external"
            test_size = ms[set_name].get("N")
            size_suffix = f", n={test_size}" if test_size is not None else ""
        
            # Detect 3-class mode
            num_categories = getattr(md, "num_categories", None)
            if num_categories is None and isinstance(md, dict):
                num_categories = md.get("num_categories", md.get("numCategories", None))

            is_three_class = md.get("propertyIsBinary", False) and num_categories == 3 if isinstance(md, dict) else getattr(md, "propertyIsBinary", False) and num_categories == 3

            with table(border=1, cellpadding="0", cellspacing="0", width="100%"):
                caption("Model Test Set Statistics")

                with tbody():
                    if md["propertyIsBinary"] and not is_three_class:
                        with tr():
                            td(f"Test (20%{size_suffix})", colspan="3", align="center", style="background-color: #ccccff; width: 25%;")
                            td("Test Set Applicability Domain Statistics", colspan="3", align="center",
                               style="background-color: #ffffcc; width: 25%;")
        
                        with tr():
                            td("BA", align="center")
                            td("SN", align="center")
                            td("SP", align="center")

                            td("BA Test inside AD", align="center")
                            td("BA Test outside AD", align="center")
                            td("Fraction Inside AD", align="center")

                        with tr():
                            td(format2(ms[set_name].get("BA")), align="center")
                            td(format2(ms[set_name].get("SN")), align="center")
                            td(format2(ms[set_name].get("SP")), align="center")

                            td(format2(ms[set_name + "AD"].get("BA_inside_AD")), align="center")
                            td(format2(ms[set_name + "AD"].get("BA_outside_AD")), align="center")
                            td(format2(ms[set_name + "AD"].get("Fraction_inside_AD")), align="center")

                    elif is_three_class:
                        with tr():
                            td(f"Test (20%{size_suffix})", colspan="4", align="center", style="background-color: #ccccff; width: 25%;")
                            td("Test Set Applicability Domain Statistics", colspan="3", align="center",
                               style="background-color: #ffffcc; width: 25%;")
        
                        with tr():
                            td("BA", align="center")
                            td("Recall Class 0", align="center")
                            td("Recall Class 1", align="center")
                            td("Recall Class 2", align="center")

                            td("BA Test inside AD", align="center")
                            td("BA Test outside AD", align="center")
                            td("Fraction Inside AD", align="center")

                        with tr():
                            td(format2(ms[set_name].get("BA")), align="center")
                            td(format2(ms[set_name].get("RECALL_CLASS_0")), align="center")
                            td(format2(ms[set_name].get("RECALL_CLASS_1")), align="center")
                            td(format2(ms[set_name].get("RECALL_CLASS_2")), align="center")

                            td(format2(ms[set_name + "AD"].get("BA_inside_AD")), align="center")
                            td(format2(ms[set_name + "AD"].get("BA_outside_AD")), align="center")
                            td(format2(ms[set_name + "AD"].get("Fraction_inside_AD")), align="center")

                    else:
                        with tr():
                            td(f"Test (20%{size_suffix})", colspan="3", align="center", style="background-color: #ccccff; width: 25%;")
                            td("Test Set Applicability Domain Statistics", colspan="3", align="center",
                               style="background-color: #ffffcc; width: 25%;")
        
                        with tr():
                            td(["R", sup("2")], align="center")
                            td("RMSE", align="center")
                            td("MAE", align="center")

                            td("MAE Test inside AD", align="center")
                            td("MAE Test outside AD", align="center")
                            td("Fraction Inside AD", align="center")

                        with tr():
                            td(format2(ms[set_name].get("R2")), align="center")
                            td(format2(ms[set_name].get("RMSE")), align="center")
                            td(format2(ms[set_name].get("MAE")), align="center")

                            td(format2(ms[set_name + "AD"].get("MAE_inside_AD")), align="center")
                            td(format2(ms[set_name + "AD"].get("MAE_outside_AD")), align="center")
                            td(format2(ms[set_name + "AD"].get("Fraction_inside_AD")), align="center")

    class RawExpDataSection:
        def safe_text(self, v, placeholder="N/A"):
            if v is None:
                return placeholder
            try:
                if pd.isna(v):
                    return placeholder
            except Exception:
                pass
            if isinstance(v, float) and math.isnan(v):
                return placeholder
            s = str(v)
            return s if s.strip() else placeholder

        def addSource(self, rec, fieldName):
            source = self.safe_text(rec[fieldName + "_name"])

            if source and source != "N/A":
                if fieldName == "literature_source":
                    description = self.safe_text(rec[fieldName + "_citation"])
                    url = self.safe_text(rec[fieldName + "_doi"])
                else:
                    description = self.safe_text(rec[fieldName + "_description"])
                    url = self.safe_text(rec[fieldName + "_url"])

                with li(cls="no-indent"):
                    if url != "N/A" and description != "N/A":
                        a(source, href=url, title=description, target="_blank")
                    elif description != "N/A":
                        span(description)
                    else:
                        span(source)

            return source

        def addParam(self, param):
            try:
                param_name = param["parameter_name"].replace("_", " ")

                with li():
                    if param["value_point_estimate"] is not None:
                        if param["value_qualifier"] is not None:
                            span(param_name + ": " + param["value_qualifier"] + " " + get_formatted_value(param["value_point_estimate"]) + " " + param["value_units"])
                        else:
                            span(param_name + ": " + get_formatted_value(False, param["value_point_estimate"], 3) + " " + param["value_units"])

                    elif param["value_min"] is not None and param["value_max"] is not None:
                        minValue = get_formatted_value(False, param["value_min"], 3)
                        maxValue = get_formatted_value(False, param["value_max"], 3)
                        if param["value_units"] is not None:
                            span(param_name + ": " + minValue + " < " + param_name + " " + param["value_units"] + " < " + maxValue + " ")
                        else:
                            span(param_name + ": " + minValue + " < " + param_name + " < " + maxValue)

                    elif param["value_min"] is not None:
                        minValue = get_formatted_value(False, param["value_min"], 3)
                        if param["value_units"] is not None:
                            span(param_name + ": " + param_name + " > " + minValue + " " + param["value_units"])
                        else:
                            span(param_name + ": " + param_name + " > " + minValue)

                    elif param["value_max"] is not None:
                        maxValue = get_formatted_value(False, param["value_max"], 3)
                        if param["value_units"] is not None:
                            span(param_name + ": " + param_name + " < " + maxValue + " " + param["value_units"])
                        else:
                            span(param_name + ": " + param_name + " < " + maxValue)

                    elif param["value_text"]:
                        span(param_name + ": " + param["value_text"])
                    else:
                        span(param_name + ": TODO")

            except Exception as e:
                print(f"An unexpected error occurred: {e}")

        def addParams(self, rec, param_names):
            with td():
                params = rec["params"]

                if isinstance(params, list):
                    with ul(cls="no-indent"):
                        for param_name in param_names:
                            for param in params:
                                if param_name == param["parameter_name"]:
                                    self.addParam(param)
                else:
                    br()

        def add_property_value_record(self, rec: Dict[str, Any], param_names, is_median_value) -> Any:
            keys = ("source_chemical_name", "source_casrn", "source_smiles", "source_dtxsid", "source_dtxrid")
            identifiers = [self.safe_text(rec.get(k), placeholder=None) for k in keys]
            identifiers = [v for v in identifiers if v]

            with td():
                with ul(cls="no-indent"):
                    for identifier in identifiers:
                        li(identifier, cls="no-indent")

            property_value = float(self.safe_text(rec["prop_value"]))
            str_property_value = get_formatted_value(False, property_value, 3)

            if is_median_value:
                td(str_property_value + "*")
            else:
                td(str_property_value)

            td(self.safe_text(rec["prop_unit"]), cls="compact")

            with td():
                with ul(cls="no-indent"):
                    self.addSource(rec, "public_source")
                    self.addSource(rec, "public_source_original")
                    self.addSource(rec, "literature_source")

                    direct_url = self.safe_text(rec["direct_url"])
                    if direct_url != "N/A":
                        li(a("Direct link", href=direct_url, title="Direct link"), cls="no-indent", target="_blank")

                    brief_citation = self.safe_text(rec["brief_citation"])
                    ls_name = self.safe_text(rec["literature_source_name"])

                    if brief_citation != "N/A" and ls_name == "N/A":
                        li(span(brief_citation, cls="no-indent"))

            self.addParams(rec, param_names)

        def create_experimental_records_table(self, records, param_names):
            with table(cls="compact"):
                with tbody():
                    with tr(style="background-color: #d3d3d3"):
                        th("Source Chemical", cls="compact")
                        th("Property Value*", cls="compact")
                        th("Property Units", cls="compact")
                        th("Source", width="400px", cls="compact")
                        th("Parameters", width="400px", cls="compact")

                    for i, rec in enumerate(records, start=1):
                        qsar_exp_prop_property_values_id = self.safe_text(rec["qsar_exp_prop_property_values_id"])
                        qsar_exp_prop_property_values_ids = qsar_exp_prop_property_values_id.split("|")
                        property_values_id = self.safe_text(rec["prop_value_id"])

                        row_style = "background-color: #dff0d8;" if (property_values_id in qsar_exp_prop_property_values_ids and self.safe_text(rec.get("prop_unit")) not in ["Binary 0/1", "Multiclass"]) else (
                            "background-color: #ffffff;" if i % 2 else "background-color: #f7f7f7;"
                        )

                        with tr(style=row_style):
                            self.add_property_value_record(rec, param_names, property_values_id in qsar_exp_prop_property_values_ids)

                with tfoot():
                    with tr(style="background-color: #f2f2f2"):
                        td(
                            f"* Median property value used in modeling set, Total records: {len(records)}",
                            colspan=5,
                            cls="compact",
                        )

        def getPageStyle(self):
            return """
ul.no-indent {
  list-style: disc;
  list-style-position: outside;
  margin: 5px;
  padding-left: 15px;
}
ul.no-indent li {
  margin: 0;
}

table.compact {
  border-collapse: collapse;
  border: 1px solid #000;
}

table.compact th {
  border-top: 1px solid #000;
  border-bottom: 1px solid #000;
  text-align: center;
  padding: 4px;
}

table.compact td {
  vertical-align: top;
  padding: 4px;
  border-bottom: 1px solid #000;
}
"""

        def create_exp_records_webpage(self, records: List[Dict[str, Any]], param_names, title_text: str = "Experimental Records") -> str:
            doc = document(title=title_text)

            with doc.head:
                style(self.getPageStyle())

            records2 = records.to_dict(orient="records")

            with doc:
                h3(title_text)
                self.create_experimental_records_table(records2, param_names)
            return doc.render()

        def writeExpData(self):
            pass

    class NeighborSection:
        def write_neighbors(self, report, neighborsInSet):
            nset = neighborsInSet["set"]

            mr = report["modelResults"]
            md = report["modelDetails"]
            chemical = report["chemicalIdentifiers"]

            with table(border="0", width="100%"):
                with tbody():
                    with tr(bgcolor="black"):
                        with td(colspan="4"):
                            font(neighborsInSet["title"], color="white")
                    with tr():
                        with td(valign="top", style="padding: 12px 16px;"):
                            br(), br()

                            if md["propertyIsBinary"]:
                                self.build_confusion_matrix_html(neighborsInSet, 0.5)
                            else:
                                plotTitle = "Nearest neighbors from " + nset
                                plot_base64 = self.generateScatterPlot(neighborsInSet["neighbors"], md["unitsModel"], plotTitle, "Exp. vs Pred.")
                                img(src=f"data:image/png;base64,{plot_base64}", alt="Plot of experimental vs. predicted for " + nset + " set", height="400")

                        td_tc = td(valign="top")
                        self.createTestChemicalTile(td_tc, chemical, md, mr, "center")
                        self.addMaeTable(td_tc, md, neighborsInSet)

                        with td():
                            self.addNeighborTileTable(report, neighborsInSet["neighbors"])

        def compute_confusion_counts(self, neighbors: list, pred_threshold: float = 0.5):
            rows = []
            for n in neighbors:
                if "exp" not in n or "pred" not in n:
                    continue
                try:
                    actual = int(float(n["exp"]))
                    predicted_raw = float(n["pred"])
                    rows.append((actual, predicted_raw))
                except (TypeError, ValueError):
                    continue

            if not rows:
                return {"classes": [], "matrix": {}}

            actual_values = [a for a, _ in rows]
            predicted_values = [p for _, p in rows]

            classes = sorted(set(actual_values).union(set(int(round(p)) for p in predicted_values)))

            if set(classes).issubset({0, 1}):
                matrix = {0: {0: 0, 1: 0}, 1: {0: 0, 1: 0}}
                for actual, predicted_raw in rows:
                    actual_class = 1 if actual == 1 else 0
                    predicted_class = 1 if predicted_raw >= pred_threshold else 0
                    matrix[actual_class][predicted_class] += 1
                return {"classes": [0, 1], "matrix": matrix}

            if set(classes).issubset({0, 1, 2}):
                matrix = {
                    0: {0: 0, 1: 0, 2: 0},
                    1: {0: 0, 1: 0, 2: 0},
                    2: {0: 0, 1: 0, 2: 0},
                }
                for actual, predicted_raw in rows:
                    actual_class = actual
                    predicted_class = int(round(predicted_raw))
                    predicted_class = max(0, min(2, predicted_class))
                    if actual_class in matrix:
                        matrix[actual_class][predicted_class] += 1
                return {"classes": [0, 1, 2], "matrix": matrix}

            matrix = {0: {0: 0, 1: 0}, 1: {0: 0, 1: 0}}
            for actual, predicted_raw in rows:
                actual_class = 1 if actual == 1 else 0
                predicted_class = 1 if predicted_raw >= pred_threshold else 0
                matrix[actual_class][predicted_class] += 1
            return {"classes": [0, 1], "matrix": matrix}

        def compute_recall_stats(self, neighbors: list, pred_threshold: float = 0.5):
            result = self.compute_confusion_counts(neighbors, pred_threshold=pred_threshold)
            classes = result.get("classes", [])
            matrix = result.get("matrix", {})

            if not classes:
                return {}

            recalls = {}
            per_class_recalls = []

            for c in classes:
                tp = matrix.get(c, {}).get(c, 0)
                fn = sum(matrix.get(c, {}).get(p, 0) for p in classes if p != c)
                recall = (tp / (tp + fn)) if (tp + fn) else None
                recalls[c] = recall
                if recall is not None:
                    per_class_recalls.append(recall)

            ba = (sum(per_class_recalls) / len(per_class_recalls)) if per_class_recalls else None
            recalls["BA"] = ba
            return recalls

        def build_confusion_matrix_html(self, neighbors_in_set: dict, pred_threshold: float = 0.5) -> str:
            table_style = "border-collapse: collapse; margin-top: 1rem;"
            base_cell = "border:1px solid #ccc; padding:0.6rem 0.8rem; text-align:center;"
            th_cell = base_cell + " background:#f6f6f6; font-weight:bold;"
            row_header = base_cell + " text-align:left; background:#f9fafb; font-weight:bold;"
            pos_cell = base_cell + " background:#e7f7ec;"
            neg_cell = base_cell + " background:#fbeaea;"

            neighbors = neighbors_in_set.get("neighbors", [])
            result = self.compute_confusion_counts(neighbors, pred_threshold=pred_threshold)
            classes = result.get("classes", [])
            matrix = result.get("matrix", {})

            if not classes:
                return "<p>No valid data available for confusion matrix.</p>"

            def cell_style(i, j):
                return pos_cell if i == j else neg_cell

            matrix_title = (
                "3-Class Confusion Matrix for Neighbors"
                if classes == [0, 1, 2]
                else "Binary Confusion Matrix for Neighbors"
            )

            with table(style=table_style):
                caption(matrix_title)
                with thead():
                    with tr():
                        th("", style=th_cell)
                        for c in classes:
                            th(f"Predicted {c}", style=th_cell)
                with tbody():
                    for actual in classes:
                        with tr():
                            th(f"Actual {actual}", style=row_header)
                            for predicted in classes:
                                td(str(matrix.get(actual, {}).get(predicted, 0)), style=cell_style(actual, predicted))

        def createTestChemicalTile(self, td_tc, chemical, md, mr, align):
            td_tc += br(), br()
            td_tc += b("Test chemical"), br()

            exp_float = mr["experimentalValueUnitsModel"]
            pred_float = mr["predictionValueUnitsModel"]

            if md["propertyIsBinary"]:
                exp = get_formatted_value(True, exp_float, -1)
                td_tc += b("Measured: "), exp, br()
            else:
                exp = get_formatted_value(False, exp_float, 3)
                td_tc += b("Measured: "), exp, br()

            if md["propertyIsBinary"]:
                pred = get_formatted_value(True, pred_float, -1)
                td_tc += b("Predicted: "), pred, br()
            else:
                pred = get_formatted_value(False, pred_float, 3)
                td_tc += b("Predicted: "), pred, br()

            image_src = resolve_report_image_src(chemical, width=150, height=150)

            sid = fmt_val(chemical.get("sid"), "N/A")
            chem_id = fmt_val(chemical.get("chemId"), "N/A")

            if sid != "N/A":
                title = "Image for " + fmt_val(chemical.get("name") or chem_id, "chemical")
                if image_src:
                    td_tc += img(src=image_src, border="1", alt=title, title=title, width="150", height="150"), br()
                td_tc += a(chem_id, href=urlChemicalDetails + sid, title=sid + " on the Chemicals Dashboard", target="_blank")
            else:
                title = "Image for " + fmt_val(chemical.get("smiles") or chem_id, "chemical")
                if image_src:
                    td_tc += img(src=image_src, border="1", alt=title, title=title, width="150", height="150"), br()
                td_tc += chem_id

        def addMaeTable(self, td_tc, md, neighborsInSet):
            set_name = neighborsInSet["set"].strip().lower()
            if set_name == "training":
                perf = md["performance"]["fiveFoldICV"]
            elif set_name == "test":
                perf = md["performance"]["external"]

            with td_tc:
                p()
                with table(border=1, cellpadding="5", cellspacing="0"):
                    caption("Results for neighbors compared with entire set")

                    # classes = self.compute_confusion_counts(neighborsInSet.get("neighbors", []))["classes"]

                    if md["propertyIsBinary"] and md["numCategories"] == 3:
                        with tbody():
                            with tr(style="background-color: #d3d3d3"):
                                th("Chemicals")
                                th("BA")
                                th("Recall Class 0")
                                th("Recall Class 1")
                                th("Recall Class 2")

                            analog_stats = self.compute_recall_stats(neighborsInSet["neighbors"], pred_threshold=0.5)

                            with tr():
                                td("Analogs from set")
                                td(get_formatted_value(False, analog_stats.get("BA"), 3))
                                td(get_formatted_value(False, analog_stats.get(0), 3))
                                td(get_formatted_value(False, analog_stats.get(1), 3))
                                td(get_formatted_value(False, analog_stats.get(2), 3))

                            with tr():
                                td("Entire set")
                                td(get_formatted_value(False, perf.get("BA"), 3))
                                td(get_formatted_value(False, perf.get("RECALL_CLASS_0"), 3))
                                td(get_formatted_value(False, perf.get("RECALL_CLASS_1"), 3))
                                td(get_formatted_value(False, perf.get("RECALL_CLASS_2"), 3))

                        p("* BA=Balanced accuracy, Recall Class N = recall for class N")

                    elif md["propertyIsBinary"]:
                        with tbody():
                            with tr(style="background-color: #d3d3d3"):
                                th("Chemicals")
                                th("BA*")
                                th("SN")
                                th("SP")
                            with tr():
                                td("Analogs from set")
                                td(get_formatted_value(False, neighborsInSet.get("BA"), 3))
                                td(get_formatted_value(False, neighborsInSet.get("SN"), 3))
                                td(get_formatted_value(False, neighborsInSet.get("SP"), 3))
        
                            with tr():
                                td("Entire set")                                
                                td(get_formatted_value(False, perf.get("BA"), 3))
                                td(get_formatted_value(False, perf.get("SN"), 3))
                                td(get_formatted_value(False, perf.get("SP"), 3))
        
                        p('* BA=Balanced accuracy, SN=Sensitivity, SP=Specificity')
        
                    else:
                        with tbody():
                            with tr(style="background-color: #d3d3d3"):
                                th("Chemicals")
                                th("MAE*")
                            with tr():
                                td("Analogs from set")
                                td(get_formatted_value(False, neighborsInSet["MAE"], 3))
                            with tr():
                                td("Entire set")
                                td(get_formatted_value(False, perf["MAE"], 3))

                        p("* Mean absolute error in " + md["unitsModel"])

        def addNeighborTileTable(self, report, neighbors):
            md = report["modelDetails"]

            with table(border="0", width="100%", cellpadding=10):
                caption("Neighbor values in " + md["unitsModel"])
                with tr():
                    for i in range(0, 5):
                        analog = neighbors[i]
                        createAnalogTile(analog, i, md, "left")

                with tr():
                    for i in range(5, 10):
                        if i >= len(neighbors):
                            print(report["chemicalIdentifiers"]["chemId"] + " insufficient neighbors")
                        else:
                            analog = neighbors[i]
                            createAnalogTile(analog, i, md, "left")

        def generateScatterPlot(self, modelPredictions, unitName, plotTitle, seriesName):
            x, y = self.getArraysOmitNullPreds(modelPredictions)
            if len(x) == 0 and len(y) == 0:
                return

            fig, ax = plt.subplots(figsize=(5, 5), layout="constrained", dpi=150)

            plt.xlabel("Experimental " + unitName)
            plt.ylabel("Predicted  " + unitName)
            plt.title(plotTitle)

            ax.scatter(x, y, label=seriesName, color="red", edgecolor="black")
            ax.plot(x, x, label="Y=X", color="black")

            self.setScatterplotBounds(unitName, x, y, ax)

            plt.legend(loc="lower right")
            buf = io.BytesIO()
            plt.savefig(buf, format="png")
            plt.close()
            buf.seek(0)
            image_base64 = base64.b64encode(buf.read()).decode("utf-8")
            return image_base64

        def getArraysOmitNullPreds(self, mps):
            exps = []
            preds = []

            for mp in mps:
                if "pred" not in mp:
                    continue
                exps.append(mp["exp"])
                preds.append(mp["pred"])

            exps = np.array(exps)
            preds = np.array(preds)
            return exps, preds

        def setScatterplotBounds(self, unitName, x, y, ax):
            min_value = min(min(x), min(y))
            max_value = max(max(x), max(y))

            if "log" in unitName.lower():
                min_int = int(np.floor(min_value))
                max_int = int(np.ceil(max_value))
                if (min_value - min_int) < 0.25:
                    min_value = min_int - 1
                else:
                    min_value = min_int
                if (max_int - max_value) < 0.25:
                    max_value = max_int + 1
                else:
                    max_value = max_int
                ax.set_xticks(range(min_value, max_value + 1))
                ax.set_yticks(range(min_value, max_value + 1))
            elif unitName == "°C":
                min_value_50 = (np.floor(min_value / 50) * 50)
                max_value_50 = (np.ceil(max_value / 50) * 50)

                if abs(min_value - min_value_50) < 10:
                    min_value = min_value_50 - 50
                else:
                    min_value = min_value_50
                if abs(max_value_50 - max_value) < 10:
                    max_value = max_value_50 + 50
                else:
                    max_value = max_value_50

                ax.set_xticks(range(int(min_value), int(max_value), 50))
                ax.set_yticks(range(int(min_value), int(max_value), 50))

            ax.set_xlim(min_value, max_value)
            ax.set_ylim(min_value, max_value)

    def create_html_report_from_json(self, reportJson):
        modelResults = json.loads(reportJson)
        return self.create_html_report(modelResults)

    def write_first_row(self, report):
        
        # print(json.dumps(report,indent=4))
        
        chemical = report["chemicalIdentifiers"]

        with table(style="table-layout: fixed; width: 100%; border: 0px"):
            with tbody():
                with tr():
                    with td(valign="top", width="150px"):
                        image_src = resolve_report_image_src(chemical, width=150, height=150)

                        if not image_src or image_src == "N/A":
                            div("No structure image", style="border: 2px solid black; padding: 10px;")
                        else:
                            title = "Structural image of " + fmt_val(chemical.get("chemId"), "chemical")
                            img(src=image_src, alt=title, title=title, height=150, width=150, border="2")

                    cis = self.ChemicalIdentifiersSection()

                    with td(valign="top", width="20%"):
                        cis.create_chemical_identifiers_table(chemical)

                    mrs = self.ModelResultsSection()

                    with td(valign="top"):
                        mrs.create_model_results_table(report)

    def create_html_report(self, report):
        try:
            md = report["modelDetails"]
            page_title = md["modelName"] + " Model Calculation Details: " + md["propertyName"]
            doc = document(lang="en", title=page_title)

            with doc.head:
                meta(charset="UTF-8")
                meta(name="viewport", content="width=device-width, initial-scale=1.0")

            with doc:
                h3(page_title)

                with table(border="0", width="100%"):
                    with tbody():
                        with tr():
                            with td():
                                self.write_first_row(report)
                        with tr():
                            with td():
                                mps = self.ModelPerformanceSection()
                                mps.write_model_performance(md)

                        nrs = self.NeighborSection()

                        if report.get("neighborResultsPrediction"):
                            with tr():
                                with td():
                                    nrs.write_neighbors(report, report["neighborResultsPrediction"])

                        if report.get("neighborResultsTraining"):
                            with tr():
                                with td():
                                    nrs.write_neighbors(report, report["neighborResultsTraining"])

            return str(doc)

        except Exception:
            logging.error("Error creating html report")
            traceback.print_exc()
            return None


def create_report_from_json_file():
    import os, json, webbrowser, pathlib

    rc = ReportCreator()

    model_id = 1724
    dtxsid = "DTXSID8021482"

    current_directory = os.getcwd()
    file_path = os.path.join(current_directory, "data", "reports", dtxsid, str(model_id) + ".json")

    print(file_path)
    try:
        with open(file_path, "r") as file:
            report = json.load(file)
            html = rc.create_html_report(report)

            file_path_html = file_path.replace(".json", ".html")
            with open(file_path_html, "w", encoding="utf-8") as f:
                f.write(html)

            htmlPath = pathlib.Path(file_path_html)
            webbrowser.open(htmlPath)

    except FileNotFoundError:
        print(f"File not found: {file_path}")
    except json.JSONDecodeError as e:
        print(f"JSON decode error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


if __name__ == "__main__":
    create_report_from_json_file()
