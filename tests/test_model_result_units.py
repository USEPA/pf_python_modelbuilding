from unittest import TestCase

from util import predict_constants as pc
from util.model_result_units import get_display_units, normalize_model_details
from util.units_converter import UnitsConverter


class LogKocResultUnitsTests(TestCase):
    def test_uses_linear_display_units_for_log_koc(self):
        for property_name in (pc.KOC, pc.LOG_KOC):
            for display_units in (None, pc.LOG_L_KG, pc.L_KG):
                with self.subTest(property_name=property_name, display_units=display_units):
                    self.assertEqual(
                        pc.L_KG, get_display_units(property_name, pc.LOG_L_KG, display_units)
                    )

    def test_standard_converter_handles_both_koc_property_names(self):
        converter = UnitsConverter()
        for property_name in (pc.KOC, pc.LOG_KOC):
            for model_value, display_value in ((2.0, 100.0), (0.0, 1.0), (-2.0, 0.01)):
                with self.subTest(property_name=property_name, model_value=model_value):
                    self.assertEqual(
                        display_value,
                        converter.convert_units(property_name, model_value, pc.LOG_L_KG, pc.L_KG, None),
                    )

    def test_nonfinite_or_unrepresentable_values_do_not_raise_during_conversion(self):
        converter = UnitsConverter()
        for value in (None, True, '2', float('nan'), float('inf'), 1000.0):
            with self.subTest(value=value):
                self.assertIsNone(converter.convert_units(pc.KOC, value, pc.LOG_L_KG, pc.L_KG, None))

    def test_normalizes_log_koc_model_details_without_mutating_input(self):
        # Newly published models must work without adding their IDs to a list.
        for model_id in (1754, 1961, 99999):
            with self.subTest(model_id=model_id):
                model_details = {
                    "modelId": model_id,
                    "propertyName": pc.KOC,
                    "unitsModel": pc.LOG_L_KG,
                    "unitsDisplay": pc.LOG_L_KG,
                    "unitsLinear": pc.L_KG,
                }
                normalized = normalize_model_details(model_details)

                self.assertEqual(pc.LOG_L_KG, normalized["unitsModel"])
                self.assertEqual(pc.L_KG, normalized["unitsDisplay"])
                self.assertNotIn("unitsLinear", normalized)
                self.assertEqual(pc.LOG_L_KG, model_details["unitsDisplay"])
                self.assertEqual(pc.L_KG, model_details["unitsLinear"])
                self.assertEqual(normalized, normalize_model_details(normalized))

    def test_leaves_other_properties_unchanged(self):
        for property_name, model_units, display_units in (
            (pc.WATER_SOLUBILITY, pc.NEG_LOG_M, pc.MG_L),
            (pc.HENRYS_LAW_CONSTANT, pc.NEG_LOG_ATM_M3_MOL, pc.ATM_M3_MOL),
            (pc.BCF, pc.LOG_L_KG, pc.LOG_L_KG),
            (pc.KOC, pc.L_KG, pc.L_KG),
        ):
            with self.subTest(property_name=property_name):
                model_details = {
                    "modelId": 1754,
                    "propertyName": property_name,
                    "unitsModel": model_units,
                    "unitsDisplay": display_units,
                }
                self.assertEqual(display_units, get_display_units(property_name, model_units, display_units))
                self.assertEqual(model_details, normalize_model_details(model_details))

    def test_missing_cached_model_details_remain_missing(self):
        self.assertIsNone(normalize_model_details(None))
