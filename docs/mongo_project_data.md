# Mongo project data

MongoDB is the default source for model building and experimental reports
(`PREDICTOR_DATA_BACKEND=mongo`). PostgreSQL is needed for the initial import or
explicit legacy administration, rather than normal training.

## Stored data and readers

The importer copies every field of the reviewed source tables into permanent
`pf_project_` collections. For the selected `qsar_2026_05_06` source, the import
scope contains 45 tables in `qsar_datasets`, `qsar_descriptors`, `qsar_models`
and `exp_prop`.
The code's allowlist also recognizes optional tables from other project database
revisions; the import manifest records the exact tables actually present.
Unknown tables require allowlist review before an import can start.

Four derived output tables are excluded:

- `qsar_models.qsar_predicted_neighbors`
- `qsar_models.qsar_predicted_ad_estimates`
- `qsar_models.prediction_reports`
- `qsar_models.predictions_dashboard`

Source rows retain their IDs, foreign keys and original fields. Collections are
named `pf_project_<schema>__<table>`; documents contain `version`, stable `ordinal`
and the encoded `row`. Native Python readers implement dataset, descriptor,
splitting, contributor, source, parameter and DSSTox joins. They preserve SQL
join multiplicity, target values, descriptor order and the original five CV
splits. Primary-CID chemical mapping and contributor mapping remain separate.

SQL-ordered readers also preserve the source column's collation. PostgreSQL
`en_US.utf8`, for example, orders SMILES punctuation and case differently from
Python's lexical sort. The importer captures distinct canonical SMILES in the
actual SQL `ASC NULLS LAST` order and assigns consecutive ranks. Native training,
CV, external-set and data-point lookup readers use those stored ranks, with
stable ordering inside ties. This requires no PostgreSQL connection or matching
operating-system locale at runtime.

`pf_project_sort_keys` stores the versioned ranks. A verified
`pf_project_collation_mappings` record binds each mapping to its data version,
original exported source snapshot, database, host and port. It records the
database/column collation, exact count and ordered SHA-256 hash. The project
manifest's `canonical_order` reference identifies the attached mapping.

`RunDataset` and `run_model_building_db.run_dataset` use the repository for
training/test/external data, CV and report metadata. Feature selection,
importance, GA, RFE/SFS, outlier filtering and applicability-domain calculations
consume those DataFrames. Optional LOGP features load their pretrained model
from the same repository version. Excel generation and experimental JSON/HTML
use native Mongo readers.

Stored embeddings can be read by model ID from Mongo, or passed as an explicit
descriptor list. The optional `folder_embedding` argument continues to load a
local `data/models/.../results.json`; locally generated files are outside the
PostgreSQL import.

New models use `pf_project_models`, `pf_project_model_chunks` and
`pf_project_counters`. Publication allocates an ID, builds the Excel file, writes
model/artifact chunks, then makes a complete publication visible. Model snapshots
carry `_project_data_version` and `_project_split_revision` so subsequent reports
load the same source version and generated assignments used for fitting. Imported
models always retain the original imported assignments. Published snapshots retain
the actual fitted training/test/external frames, including outlier filtering. Prediction and model artifact caches retain their existing collections;
they are derived data and are separate from the permanent source store.

`write_to_db=False` is the training default. It still reads a verified source
repository and writes local CSV/plots/JSON/Excel, but skips model ID allocation
and Mongo publication. Pass `write_to_db=True` to publish the completed model.

## Configuration

Supply connection settings through the process environment. The migration CLI
does not read credential files or print credentials.
For a local Python session, load the checkout's `.env` before importing the
training code; Docker/deployment environments supply the same variables directly.
Mongo mode requires no `POSTGRES_*` settings.

| Variable | Purpose/default |
| --- | --- |
| `PREDICTOR_DATA_BACKEND` | `mongo` by default; `postgres` selects legacy SQL paths |
| `PREDICTOR_DATA_VERSION` | Optional immutable import version; otherwise use the active version |
| `PREDICTOR_SPLIT_REVISION` | Optional generated split revision; default `active`, `base` selects imported assignments |
| `MONGO_HOST`, `MONGO_PORT` | Mongo host(s), default `localhost:27017` |
| `MONGO_DATABASE` | Database, default `predictor` |
| `MONGO_USER`, `MONGO_PASSWORD` | Optional authentication; set both together |
| `MONGO_AUTH_SOURCE` | Authentication database, default `admin` |
| `MONGO_PROJECT_COMPRESSORS` | Negotiated wire compression, default `zlib`; empty disables it |
| `PROJECT_ROOT` | Checkout/output root used by model-building scripts |
| `POSTGRES_HOST`, `POSTGRES_USER`, `POSTGRES_DB` | Required for source inventory/import only |
| `POSTGRES_PORT` | Source port, default `5432` |
| `POSTGRES_PASSWORD`, `POSTGRES_SSLMODE` | Optional source connection settings |
| `POSTGRES_MIGRATION_LOCK_TIMEOUT_MS` | Source lock timeout, default `5000` |
| `POSTGRES_MIGRATION_STATEMENT_TIMEOUT_MS` | Source statement timeout, default `600000` |

Permanent source access is independent of model artifact/prediction cache flags.
Disabling a cache does not disable the project repository. Mongo mode does not
silently fall back to PostgreSQL when project data are unavailable.

## Import, verify and activate

Run in the project runtime with `pymongo` and `psycopg2` installed, after supplying
the source and Mongo environment settings. The selected source database is
`qsar_2026_05_06`; verify it through the inventory before writing.

```sh
# Inventory only: source reads, no Mongo writes.
python scripts/migrate_project_data_to_mongo.py

# Stage a new immutable version. Existing active data remain selected.
python scripts/migrate_project_data_to_mongo.py --write --version project-20261030 --batch-size 10000

# Verify every staged row and blob against the captured source count/hash.
python scripts/migrate_project_data_to_mongo.py --verify --version project-20261030 --progress

# Select the verified version for new repository instances.
python scripts/migrate_project_data_to_mongo.py --activate --version project-20261030
```

Verification and activation of an existing version require only Mongo access.
`--write --verify --activate` can combine these steps, but activation still
requires successful verification. `--batch-size` controls streaming batches;
large model bytes/files use one source row at a time.

The source connection uses a read-only repeatable-read transaction and server
cursors. The current CLI automatically captures and verifies the canonical-order
mapping in that same transaction, then attaches its metadata before copying the
raw tables. Each table is read in deterministic order within that snapshot. Import
computes exact counts and ordered SHA-256 content hashes while streaming rows;
verification rereads Mongo, validates blob checksums and compares those counts
and hashes with the captured source manifest. Verification also rereads every
canonical rank, checks consecutive rank numbers and compares the mapping's exact
count/hash. No SQL data are written.

The one-time live migration started with the earlier exporter captures its
mapping separately while the original exported snapshot remains alive. Its
verified auxiliary metadata is attached after raw staging finishes, before
verification and activation, so the running exporter cannot overwrite it.
That operator handoff is separate from the normal CLI workflow; an interrupted
import still requires a new version and snapshot.

## Versions and lossless values

`pf_project_imports` tracks `importing` and `verified` versions.
`pf_project_active` contains the active-version pointer. Incomplete versions
cannot serve training or reports. Activation updates one pointer atomically;
already-open repositories remain pinned to their original version. A prior
verified version can be selected again with `--activate --version <previous>`.
Confirmed corruption on re-verification marks a version `invalid`, preventing
activation and new readers; a temporary connection error does not invalidate it.
Real snapshot-backed imports containing data points require a verified, attached
source-order mapping. Missing, unverified or mismatched mappings block
verification/activation and ordered reads; production does not silently substitute
Python sorting.

An interrupted import is restarted under a **new** version and source snapshot.
Existing version names cannot be reused, preventing partial data from different
snapshots being mixed. The importer does not remove existing versions or caches.

Tagged encoding preserves `Decimal`, microsecond timestamps/time zones,
dates/times/intervals, UUIDs, nested JSON, binary values and nonfinite floats.
Encoded values larger than 4 MiB are stored through 8 MiB chunks with length and SHA-256
checks; large documents are split before Mongo's document-size limit. Readers
decode source values automatically, rather than exposing storage tags to model
code.

`SCHEMA_VERSION` remains `1`: the collation reference is additive metadata, and
the source row format, lossless encoding and per-table hashes are unchanged.
Earlier snapshot-backed imports need their matching verified order mapping
attached before use with the new ordering checks. Legacy/synthetic repositories
without source snapshot metadata retain lexical ordering for compatibility;
this fallback is not used for real snapshot-backed imports. Existing prediction
and model artifact cache formats are unchanged.

For a pinned training run:

```python
from dotenv import load_dotenv
load_dotenv(".env")

from db.project_data_store import get_project_repository
from models.RunDataset import RunDataset

repository = get_project_repository(version="project-20261030")
try:
    model = RunDataset(
        dataset_name="<existing dataset name>",
        qsar_method="reg",
        repository=repository,
        write_to_db=True,
    ).run()
finally:
    repository.close()
```

## Generated splitting revisions

`models.db_utilities.splitting_generator_db` accepts a Mongo `repository` and
supports representative outer splits, inner CV, dry runs, dataset cloning and
assignment deletion. Splitting IDs are resolved from their names. Generated
assignments are separate from the verified import, in `pf_project_split_rows`,
`pf_project_split_revisions` and `pf_project_split_heads`.

A publication validates its dataset/point/splitting scope, stores immutable rows,
verifies hashes and advances one version-scoped head with compare-and-swap. A
concurrent stale writer fails without replacing newer assignments. Deletion
publishes empty groups. The original imported rows and verification hashes never
change. Repository instances pin the head once; existing readers retain their
revision. A writing repository advances to its own successful revision.

```python
from db.project_data_store import get_project_repository
from models.db_utilities.splitting_generator_db import make_inner_cv_splits

repository = get_project_repository()
try:
    summary = make_inner_cv_splits(
        "<existing dataset name>", "WebTEST-default",
        n_inner_splits=5, write_to_db=True, repository=repository,
    )
finally:
    repository.close()
```

## Mongo-only functional regression checks

Install the optional training dependencies from `requirements_app_flask.txt`,
then run `python scripts/verify_mongo_workflows.py`. It runs each suite in a clean
process, blocks network access and fails on errors, skipped tests or zero tests.
No database credentials are required. The fixtures exercise real estimators
(REG/RF/KNN/XGB), continuous/binary/three-class targets, source CV splits,
two-stage GA, importance/RFE/SFS, outlier filters, AD/consensus, LOGP enrichment,
Excel, publication, split revisions and Flask upload/predict/report workflows.
SQL connection attempt counters also detect exceptions swallowed by legacy code.
The existing ESD outlier option remains a robust-z proxy; this work does not change
its statistical definition. CV uses the retained training-row multiset after
outlier filtering, keeps duplicate IDs in the same held-out fold and rejects
classification folds missing a target class before fitting.

The production dependency/startup gate remains
`python regression_tests/run.py > regression-local.xml`.
Live checks against the selected Mongo import are recorded separately in
`docs/mongo_validation_20261101.json`; the SQL source is never contacted by those
checks. Older `tests/test_models_predict.py` cannot run from this checkout because
its six historical pickle fixtures are absent; the optional runtime-fixture test
also skips for that reason. The old df_utilities load/prepare/remove suites retain
10 failures and 3 errors on both the unchanged baseline and this change (outdated
signatures/defaults and incomplete fixtures). They are recorded as pre-existing,
not counted as passing checks. Native checks use current imported models and
bounded real estimators instead.

## Compatibility and source-specific checks

The representative/inner-CV splitting generator, case-study model discovery and
comparison helpers, public ModelInitializer readers and pickle exports use native
Mongo access. Both session factories default to a pinned Mongo repository; an
inherited SQL engine is never reused in Mongo mode. Generic DatabaseUtilities
reads support Mongo; imported source tables remain immutable. Derived model and
split changes use their domain-specific publication APIs.

Direct SQL repair scripts and old plot/file/statistics administration remain
explicit PostgreSQL compatibility utilities, outside the normal training/report
pipeline. The obsolete ModelToExcelRefactor interface rejects Mongo before any
SQL access; use models.ModelToExcel for Mongo reports. New model publication and
Excel/statistics updates use the permanent Mongo model store.

New KOC training automatically matches dataset versions: `KOC v1 modeling` uses
`KOC v1 external`, and v2 uses `KOC v2 external`. Both training entry points
accept `external_dataset_name="auto"` (default), an explicit dataset name, or
`None` to disable external validation. A missing selected dataset raises a clear
error before fitting a model.

The May 6 source contains `KOC v1 external` and lacks `KOC v2 external`.
Five existing model records nevertheless reference the absent v2 set. Import
preserves these source references; it does not silently retarget already-built
models to v1. Each of the five API models retains 643 external descriptor rows,
582 stored predictions and 635 chemical-identity rows in its serialized model.
Mongo loading preserves those frames when the raw dataset is absent. Reports
retain the available vectors and predictions and identify the primary experimental
records as unavailable. Importing those primary records from the separate source
database is deferred to the next migration step.

Migration validation should compare native SQL/Mongo training/test/CV/external
frames with the source database's actual collation. Check descriptor column order,
dtypes, exact targets/descriptors and the canonical-rank sequence; do not use
Python lexical sorting to normalize away a collation difference. For repeated
canonical SMILES, compare the tied rows as multisets and check stable native tie
ordering: SQL's single-column `ORDER BY` does not define their relative order.
Also compare experimental record multisets and verify the mapping's source
identity/count/hash. Then run training and Excel generation with PostgreSQL
connection creation disabled. The repository tests include
continuous, binary and ternary targets, duplicate rows, missing descriptor
vectors, primary/contributor identity distinctions, both CV modes and publication
ordering, plus punctuation-sensitive source collation, stable ties, null ordering
and rejection of missing or corrupt rank mappings.
