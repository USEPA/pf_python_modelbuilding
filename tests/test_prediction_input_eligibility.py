"""Pre-cache policy distinguishes generalized inputs from ordinary CX metadata."""
import unittest
from unittest.mock import Mock
from util.prediction_input_eligibility import has_repeating_unit_annotation,prediction_input_refusal


class Atom:
    def __init__(self,number):self.number=number
    def atomicNumber(self):
        if self.number is None:raise ValueError('Pseudoatom')
        return self.number


class Molecule:
    def __init__(self,numbers=(6,6),repeating=0):self.numbers=numbers;self.repeating=repeating
    def iterateAtoms(self):return iter(Atom(number) for number in self.numbers)
    def countRepeatingUnits(self):return self.repeating


class PredictionInputEligibilityTests(unittest.TestCase):
    def test_repeating_units_are_rejected_before_any_cache_or_graph_lookup(self):
        loader=Mock(side_effect=AssertionError('No graph lookup needed'))
        for value in (
            '[H]C(F)(F)C(O)=O |lp:2:3,3:3,5:2,6:2,Sg:n:2,3,1::ht|',
            'CO[Si](CCC(F)(F)F)(OC)OC |lp:1:2,6:3,7:3,8:3,9:2,11:2,Sg:n:6,7,5: n:ht|',
            'CC |Sg:n:0,1::ht|',
        ):
            with self.subTest(value=value):
                self.assertTrue(has_repeating_unit_annotation(value))
                self.assertEqual(prediction_input_refusal(value,load_molecule=loader)['details']['reason'],'polymer_repeating_unit')
        loader.assert_not_called()

    def test_harmless_cx_labels_coordinates_and_stereo_are_not_blanket_rejected(self):
        for value in ('CC |(0,0,;1,0,)|','CC |$α;β$|','CC |$Sg:n:;label$|','CC |c:0|'):
            with self.subTest(value=value):
                self.assertFalse(has_repeating_unit_annotation(value))
                self.assertIsNone(prediction_input_refusal(value,'webtest',load_molecule=lambda _:Molecule()))

    def test_generalized_atoms_rgroups_and_query_bonds_have_explicit_refusals(self):
        loader=Mock(side_effect=AssertionError('No graph lookup needed'))
        for value in ('C*','C[*:1]','C~C','C[R1]','C[R0]','CC |RG:_R1={O*}|'):
            with self.subTest(value=value):
                self.assertEqual(prediction_input_refusal(value,load_molecule=loader)['details']['reason'],'generalized_atom_or_query')
        loader.assert_not_called()

    def test_parser_pseudoatoms_and_repeating_groups_are_checked_even_without_lexical_hints(self):
        refusal=prediction_input_refusal('CC',load_molecule=lambda _:Molecule((6,None)))
        self.assertEqual(refusal['details']['reason'],'generalized_atom_or_query')
        refusal=prediction_input_refusal('CC',load_molecule=lambda _:Molecule(repeating=1))
        self.assertEqual(refusal['details']['reason'],'polymer_repeating_unit')

    def test_webtest_single_heavy_atom_rule_is_independent_of_explicit_hydrogens(self):
        for service in ('webtest','WebTEST-default','T.E.S.T. 5.1'):
            for numbers in ((6,),(7,),(8,),(1,6,1,1,1),(1,1)):
                with self.subTest(service=service,numbers=numbers):
                    refusal=prediction_input_refusal('C',service,load_molecule=lambda _:Molecule(numbers))
                    self.assertEqual(refusal['details']['reason'],'single_heavy_atom_webtest')
        self.assertIsNone(prediction_input_refusal('C','mordred',load_molecule=lambda _:Molecule((6,))))
        self.assertIsNone(prediction_input_refusal('C',None,load_molecule=lambda _:Molecule((6,))))

    def test_invalid_types_unicode_and_unclosed_metadata_never_raise(self):
        loader=Mock(side_effect=AssertionError('Invalid input does not reach parser'))
        for value in (None,1,True,{},[],b'CC','','  ','C\ud800','C\x00','C\u200b','CC |$open'):
            with self.subTest(value=repr(value)):
                self.assertEqual(prediction_input_refusal(value,load_molecule=loader)['code'],'invalid_structure')
        loader.assert_not_called()
        self.assertIsNone(prediction_input_refusal('CC',{},load_molecule=lambda _:Molecule()))

    def test_parser_failure_is_an_explicit_per_item_error(self):
        refusal=prediction_input_refusal('XX',load_molecule=Mock(side_effect=ValueError('private parser detail')))
        self.assertEqual(refusal['code'],'invalid_structure')
        self.assertNotIn('private parser detail',str(refusal))

    def test_actual_indigo_accepts_concrete_cx_and_rejects_single_atom_webtest_inputs(self):
        for value in ('CC','CCO','CCO |(0,0,;1,0,;2,0,)|','CCO |$α;β;γ$|'):
            with self.subTest(value=value):self.assertIsNone(prediction_input_refusal(value,'webtest'))
        for value in ('C','N','O','[H]C([H])([H])[H]'):
            with self.subTest(value=value):
                self.assertEqual(prediction_input_refusal(value,'webtest')['details']['reason'],'single_heavy_atom_webtest')


if __name__=='__main__':unittest.main()
