"""Fallback chemical identities, available without database dependencies."""

import json
import logging
import os
from pathlib import Path


# These records were bundled in model_ws_db_utilities before resource loading
# was introduced. Keep them available in deployed images without local exports.
_BUNDLED_RECORDS = {
    "DTXCID201784601": {"smiles": "CC[C@@H]1CCC[C@H]1C", "sid": "DTXSID2075055", "casrn": "930-90-5", "name": "trans-1-Methyl-2-ethylcyclopentane"},
    "DTXCID401783809": {"smiles": "[H][C@]12CO[S@](=O)OC[C@@]1([H])[C@@]1(Cl)C(Cl)=C(Cl)[C@]2(Cl)C1(Cl)Cl", "sid": "DTXSID8037540", "casrn": "33213-65-9", "name": "Endosulfan II"},
    "DTXCID501782911": {"smiles": "CN1C[C@@]2(C=C)[C@@H]3C[C@H]4OC[C@@H]3[C@@H]1[C@@H]2[C@@]41C(=O)NC2=CC=CC=C12", "sid": "DTXSID40878487", "casrn": "509-15-9", "name": "Gelsemine"},
    "DTXCID501782985": {"smiles": "[H][C@]12CC(Cl)(Cl)[C@](CCl)([C@@H](Cl)[C@@H]1Cl)C2(CCl)CCl", "sid": "DTXSID80874069", "casrn": "51775-36-1", "name": "2,2,5-endo,6-exo,8,9,10-Heptachlorobornane"},
    "DTXCID501783733": {"smiles": "[H][C@]12O[C@@]1([H])[C@@]1([H])[C@@]([H])([C@H]2Cl)[C@@]2(Cl)C(Cl)=C(Cl)[C@]1(Cl)C2(Cl)Cl", "sid": "DTXSID1024126", "casrn": "1024-57-3", "name": "Heptachlor epoxide B"},
    "DTXCID601783831": {"smiles": "[H][C@]12CO[S@@](=O)OC[C@@]1([H])[C@@]1(Cl)C(Cl)=C(Cl)[C@]2(Cl)C1(Cl)Cl", "sid": "DTXSID9037539", "casrn": "959-98-8", "name": "Endosulfan I"},
    "DTXCID701521422": {"smiles": "[H][C@@]12CCCC[C@@]1([H])CCCC2", "sid": "DTXSID90883405", "casrn": "493-02-7", "name": "trans-Decahydronaphthalene"},
}


def _load_missing_dsstox_records_from_resources():
    """Merge an optional local resource export over the bundled identities.

    PROJECT_ROOT can select an exported resource directory; otherwise resolve it
    relative to this module so API startup does not depend on the working directory.
    Missing or invalid exports retain the identities shipped with the application.
    """
    records = {cid: dict(record) for cid, record in _BUNDLED_RECORDS.items()}
    project_root = Path(os.getenv("PROJECT_ROOT") or Path(__file__).resolve().parents[1])
    json_path = project_root / "resources" / "dict_missing_dsstox_records.json"
    try:
        with json_path.open(encoding="utf-8") as resource:
            exported = json.load(resource)
        if not isinstance(exported, dict) or any(not isinstance(record, dict) for record in exported.values()):
            raise ValueError("Expected a dictionary of chemical records")
    except FileNotFoundError:
        return records
    except (OSError, ValueError) as exc:
        logging.warning("Could not load %s; using bundled chemical identities: %s", json_path, exc)
        return records
    records.update(exported)
    return records
