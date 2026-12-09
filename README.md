# HTS pipeline: single entry point and API

Copy `hts_pipeline_one_run.py` and `predict_core.py` into your existing GitHub `hts_pipeline/` directory. Keep your existing `data_prep.py`, `train_model.py`, and `run_pipeline.py` unchanged.

## Colab

```bash
python /content/HTS-Model-/hts_pipeline/hts_pipeline_one_run.py --mode inference --smoke-test
python /content/HTS-Model-/hts_pipeline/hts_pipeline_one_run.py --mode prep
python /content/HTS-Model-/hts_pipeline/hts_pipeline_one_run.py --mode train
python /content/HTS-Model-/hts_pipeline/hts_pipeline_one_run.py --mode all --smoke-test
```

## Docker API 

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
