# predictor_models model API

This repository owns the Connexion ASGI service in [app.py](app.py), its model
artifacts and build pipeline. Use Python 3.12, matching [Dockerfile](Dockerfile),
and [requirements.txt](requirements.txt). Initialize the shared helper submodule
and fetch real Git LFS objects before building.

```sh
git submodule update --init --recursive
git lfs pull
docker build -t predictor_models:local .
```

The Dockerfile starts the API on `8080` and a separate internal monitoring server
on `9090`. Swagger is `/api/predictor_models/swagger`, and the contract is
`/api/predictor_models/swagger.yaml`. Use the contract's model IDs and request formats;
metadata success does not establish that a fresh model calculation succeeds.

The predictor API enables model-artifact and response caches by default and
disables PostgreSQL artifact fallback by default in `app.py`. Review `config.py`
and `util/get_model_file.py` before changing artifact storage or cache behavior.


The local Jenkinsfile defines the build/test/publication stages. Shared namespace
manifests, promotion and STG Terraform ownership are in
[the models deployment guide](../k8s/README.md). Resolver, MongoDB/cache and any
PostgreSQL connection settings must match the selected environment. Do not reuse
production credentials or mutable cache data for isolated regression tests.

See [backfill/recovery operations](../scripts/cache_backfill/README.md) before
resuming prediction jobs or replacing cached artifacts.
