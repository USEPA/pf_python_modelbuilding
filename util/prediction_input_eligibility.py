"""Reject generalized structures before prediction-cache lookup.

This is a representation policy, not a claim of chemical invalidity. CXSMILES
coordinates, atom labels and stereo metadata are allowed for concrete molecules.
No HTTP, database, descriptors or model calls are made here.
"""
import re

_CX_LABELS = re.compile(r'\$(?:\\.|[^$])*\$')
_REPEATING_UNIT = re.compile(r'(?:^|[,;])\s*Sg\s*:\s*n\s*:')
_RGROUP = re.compile(r'(?:^|[,;])\s*RG\s*:')
_RSITE = re.compile(r'\[(?:\d+)?R(?:#|\d+)?\]')


def _error(reason, message, code="unsupported_structure"):
    return {"code": code, "message": message, "details": {"reason": reason}}


def _cx_extension(smiles):
    if not isinstance(smiles, str) or "|" not in smiles:
        return ""
    extension = smiles.split("|", 1)[1].rsplit("|", 1)[0]
    # A label containing the literal text Sg:n: is not an S-group declaration.
    return _CX_LABELS.sub("", extension)


def has_repeating_unit_annotation(smiles):
    return bool(_REPEATING_UNIT.search(_cx_extension(smiles)))


def _webtest_service(value):
    if not isinstance(value, str):
        return False
    return re.sub(r"[\s._-]+", "", value.casefold()) in {
        "webtest", "webtestdefault", "test", "testfragments", "test50", "test51",
    }


def prediction_input_refusal(smiles, descriptor_service=None, *, load_molecule=None):
    """Return an explicit refusal dict, or None for an eligible representation.

    Call before generating any cache key. Pass an existing thread-owned Indigo
    ``loadMolecule`` callable to avoid allocating a new Indigo session per call.
    Parser/atom-analysis errors remain refusals, never an implicit cache bypass.
    The WebTEST single-heavy-atom rule applies only to that descriptor service.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return _error("invalid_structure", "A non-empty SMILES string is required.", "invalid_structure")
    try:
        smiles.encode("utf-8")
    except UnicodeError:
        return _error("invalid_structure", "SMILES contains invalid Unicode.", "invalid_structure")
    if "\x00" in smiles:
        return _error("invalid_structure", "SMILES contains an invalid control character.", "invalid_structure")
    structure = smiles.split("|", 1)[0].strip()
    if not structure or not structure.isascii():
        return _error("invalid_structure", "Invalid SMILES before CXSMILES metadata.", "invalid_structure")
    if "|" in smiles and smiles.count("|") < 2:
        return _error("invalid_structure", "CXSMILES metadata is not closed.", "invalid_structure")
    if has_repeating_unit_annotation(smiles):
        return _error("polymer_repeating_unit", "Repeating-unit polymers require an explicit polymer prediction policy; a finite-graph prediction is not supported.")
    extension = _cx_extension(smiles)
    if "*" in structure or "~" in structure or _RSITE.search(structure) or _RGROUP.search(extension):
        return _error("generalized_atom_or_query", "Predictions require a concrete molecule; wildcard, query and R-group structures are not supported.")
    if load_molecule is None:
        from indigo import Indigo
        engine = Indigo()
        load_molecule = engine.loadMolecule
    try:
        molecule = load_molecule(smiles)
    except Exception:
        return _error("invalid_structure", "The SMILES representation could not be parsed.", "invalid_structure")
    try:
        if hasattr(molecule, "countRepeatingUnits") and molecule.countRepeatingUnits():
            return _error("polymer_repeating_unit", "Repeating-unit polymers require an explicit polymer prediction policy; a finite-graph prediction is not supported.")
        heavy_atoms = 0
        for atom in molecule.iterateAtoms():
            try:
                atomic_number = atom.atomicNumber()
            except Exception:
                return _error("generalized_atom_or_query", "Predictions require a concrete molecule; pseudo-atoms and R-sites are not supported.")
            if not isinstance(atomic_number, int) or atomic_number <= 0:
                return _error("generalized_atom_or_query", "Predictions require a concrete molecule; pseudo-atoms and R-sites are not supported.")
            heavy_atoms += int(atomic_number > 1)
        if _webtest_service(descriptor_service) and heavy_atoms <= 1:
            return _error("single_heavy_atom_webtest", "WebTEST predictions require a structure with more than one heavy atom.")
    except Exception:
        return _error("unsupported_representation", "The structure could not be verified as a concrete molecule.")
    return None
