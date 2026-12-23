import json
from unittest import TestCase

from dominate import document

from report_creator_dict import ReportCreator
from util import predict_constants as pc
from util.report_cache_enrichment import enrich_prediction_report


class TestReportCreatorDict(TestCase):
    @staticmethod
    def _cached_report(is_binary=False, num_categories=None, include_sizes=False):
        # Older cached predictions have the performance metrics but no N field.
        statistics = {
            "R2": 0.85, "RMSE": 0.4, "MAE": 0.3,
            "BA": 0.8, "SN": 0.75, "SP": 0.85,
            "RECALL_CLASS_0": 0.7, "RECALL_CLASS_1": 0.8, "RECALL_CLASS_2": 0.9,
        }
        performance = {name: dict(statistics) for name in ("train", "fiveFoldICV", "external")}
        performance["externalAD"] = {
            "MAE_inside_AD": 0.2, "MAE_outside_AD": 0.5,
            "BA_inside_AD": 0.9, "BA_outside_AD": 0.7, "Fraction_inside_AD": 0.75,
        }
        if include_sizes:
            performance["train"]["N"] = 80
            performance["external"]["N"] = 20
        details = {
            "modelName": "Cached model", "propertyName": "Test property",
            "propertyIsBinary": is_binary, "propertyDescription": "Test description",
            "modelMethod": "reg", "modelMethodDescription": "Regression",
            "modelMethodDescriptionURL": "/method", "modelSource": "Test source",
            "unitsModel": "unit", "unitsDisplay": "unit", "embedding": [],
            "urlQMRF": "/qmrf", "urlExcelSummary": "/excel",
            "imgSrcPlotScatter": "/scatter", "imgSrcPlotHistogram": "/histogram",
            "performance": performance,
        }
        if num_categories is not None:
            details["numCategories"] = num_categories
        return {
            "chemicalIdentifiers": {"name": "Ethanol", "smiles": "CCO"},
            "modelDetails": details,
            "modelResults": {"predictionValueUnitsModel": 0.6, "predictionError": None, "adEstimates": []},
            "neighborResultsPrediction": None, "neighborResultsTraining": None,
        }

    def test_cached_continuous_and_binary_reports_without_set_sizes_still_render(self):
        for is_binary in (False, True):
            with self.subTest(is_binary=is_binary):
                html = ReportCreator().create_html_report_from_json(json.dumps(self._cached_report(is_binary)))

                self.assertIsInstance(html, str)
                self.assertIn("Training (80%)", html)
                self.assertIn("5-fold CV (80%)", html)
                self.assertIn("Test (20%)", html)
                self.assertNotIn("n=None", html)
                self.assertIn("Model Test Set Statistics", html)

    def test_reports_keep_available_set_sizes_for_all_endpoint_types(self):
        for is_binary, num_categories in ((False, None), (True, 2), (True, 3)):
            with self.subTest(is_binary=is_binary, num_categories=num_categories):
                report = self._cached_report(is_binary, num_categories, include_sizes=True)
                html = ReportCreator().create_html_report_from_json(json.dumps(report))

                self.assertIsInstance(html, str)
                self.assertIn("Training (80%, n=80)", html)
                self.assertIn("5-fold CV (80%, n=80)", html)
                self.assertIn("Test (20%, n=20)", html)

    def test_log_koc_report_renders_both_model_and_linear_display_values(self):
        report = self._cached_report()
        report["modelDetails"].update(propertyName=pc.KOC, unitsModel=pc.LOG_L_KG,
                                      unitsDisplay=pc.LOG_L_KG)
        report["modelResults"].update(
            unitsModel=pc.LOG_L_KG, unitsDisplay=pc.LOG_L_KG,
            experimentalValueUnitsModel=0.20, experimentalValueUnitsDisplay=0.20,
            experimentalValueSet="Training",
            predictionValueUnitsModel=0.42, predictionValueUnitsDisplay=0.42,
        )
        repaired, _ = enrich_prediction_report(report, report["modelDetails"])
        html = ReportCreator().create_html_report_from_json(json.dumps(repaired))

        self.assertRegex(html, r"0\.200 log10\(L/kg\)\s*=\s*1\.585 L/kg")
        self.assertRegex(html, r"0\.420 log10\(L/kg\)\s*=\s*2\.630 L/kg")

    def test_main_format_binary_cached_report_with_neighbors_renders_unknown_binary_metrics(self):
        report = self._cached_report(is_binary=True)
        report["chemicalIdentifiers"]["chemId"] = "Ethanol"
        report["modelResults"]["experimentalValueUnitsModel"] = 0.0
        for statistics in report["modelDetails"]["performance"].values():
            for key in ("BA", "SN", "SP", "BA_inside_AD", "BA_outside_AD", "RECALL_CLASS_0", "RECALL_CLASS_1", "RECALL_CLASS_2"):
                statistics.pop(key, None)
        # main cached binary predictions used the same regression metrics as
        # continuous endpoints, including MAE for each neighbor collection.
        for key, set_name in (("neighborResultsTraining", "Training"), ("neighborResultsPrediction", "Test")):
            report[key] = {
                "set": set_name, "title": f"Nearest neighbors from {set_name}", "MAE": 0.3,
                "neighbors": [
                    {"exp": i % 2, "pred": 0.1 if i % 2 == 0 else 0.9, "name": f"Neighbor {i}", "distance": 0.1}
                    for i in range(10)
                ],
            }

        html = ReportCreator().create_html_report_from_json(json.dumps(report))

        self.assertIsInstance(html, str)
        self.assertEqual(html.count("Binary Confusion Matrix for Neighbors"), 2)
        self.assertEqual(html.count("Results for neighbors compared with entire set"), 2)
        for label in ("Analogs from set", "Entire set"):
            self.assertRegex(html, label + r"</td>\s*<td>N/A</td>\s*<td>N/A</td>\s*<td>N/A</td>")

    def test_chemical_identifiers_table_handles_null_identifier_values(self):
        doc = document()

        with doc:
            ReportCreator.ChemicalIdentifiersSection().create_chemical_identifiers_table(
                {
                    "name": None,
                    "sid": None,
                    "cid": None,
                    "casrn": None,
                    "averageMass": None,
                }
            )

        html = str(doc)

        self.assertIn("Preferred name:", html)
        self.assertIn("DTXSID:", html)
        self.assertIn("DTXCID:", html)
        self.assertIn("CASRN:", html)
        self.assertIn("Molecular weight:", html)
        self.assertNotIn("None", html)
        self.assertGreaterEqual(html.count("N/A"), 5)
