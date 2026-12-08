# HTS pipeline: single entry point and API

Copy `hts_pipeline_one_run.py` and `predict_core.py` into your existing GitHub `hts_pipeline/` directory. Keep your existing `data_prep.py`, `train_model.py`, and `run_pipeline.py` unchanged.

## Colab

```bash
python /content/HTS-Model-/hts_pipeline/hts_pipeline_one_run.py --mode inference --smoke-test
python /content/HTS-Model-/hts_pipeline/hts_pipeline_one_run.py --mode prep
python /content/HTS-Model-/hts_pipeline/hts_pipeline_one_run.py --mode train
python /content/HTS-Model-/hts_pipeline/hts_pipeline_one_run.py --mode all --smoke-test
```

`--mode all` runs prep, then train, then inference. Each existing stage must work as a standalone script and save the artifacts in the expected Drive location. Training may not automatically refresh `inference_artifacts`; verify before using `all`. For yesterday's trained model, use `--mode inference --smoke-test`.

The `--smoke-test` switch reproduces yesterday's categorical conversion, which is not confirmed to match the original training categories. Do not use it for clinical decisions or accuracy estimates. For validated inference, omit the switch and resolve feature type compatibility first.

## Docker API (development only)

Place Dockerfile, requirements.txt at repository root; place api.py and predict_core.py in hts_pipeline. Pin the exact package versions from the training environment before production.

```bash
docker build -t hts-inference:dev .
docker run --rm -p 127.0.0.1:8000:8000 -e HTS_API_KEY=replace-with-long-secret -v /absolute/path/to/inference_artifacts:/models:ro hts-inference:dev
```

Test health: `curl http://127.0.0.1:8000/health`

Example API request (must include all 42 real model feature names and correctly typed values):

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -H 'x-api-key: replace-with-long-secret' -d '{"records":[{"PopulationType":"General Population"}]}'
```

The example is deliberately incomplete and returns 422 until all model fields are supplied. Never send real patient records to an unsecured endpoint. API does not enable smoke-test casting. Model/encoder must be trusted, version-compatible joblib files. The `/health` endpoint only checks process liveness, not model readiness.
