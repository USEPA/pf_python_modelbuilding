Offline cross-project regression gate

Run from the repository root with its application Python dependencies installed:
  python regression_tests/run.py > regression-local.xml

The runner blocks socket connections, sends diagnostics to stderr, emits JUnit
XML on stdout, and fails on failures, import errors, skips, or zero tests.
Jenkins also uses --network none and a bounded stage before publication.
No production database, credentials, model download, or live API is required.
The gate also starts the ASGI application with the production dependencies and
checks version, OpenAPI, and invalid prediction requests without external services.
Legacy report cache tests also verify additive metadata/neighbor enrichment,
repeated reads, unavailable sources, and conditional writes with fake stores.

chemicals.json is a versioned reference fixture shared with EPA/core,
AMOS, CHET, predictor Models, and GenRA. Keep copies identical when updating
it. ChemExpo tests document identities rather than molecular identity.
Reference IDs: ethanol DTXSID9020584; formaldehyde DTXSID7020637.
Reference keys use Standard InChI; FixedH is intentionally a separate contract.

This small gate does not replace broader application suites or deployment smoke
tests. It does not measure full-project coverage or numerical model accuracy.
