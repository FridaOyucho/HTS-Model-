# HTS modular pipeline

## What is included
- `data_prep/get_data.py` reads input CSV/XLSX from mounted Google Drive.
- `data_prep/run_data_prep.py` and `model/run_model.py` delegate to the existing standalone scripts. These must be checked against the repository's actual interfaces before execution.
- `run_all.py` uses the **previously successful** `hts_pipeline/run_pipeline.py` for combined preparation/training, then invokes `inference/run_inference.py`. It does not assume the standalone scripts work.
- `inference/predict_core.py` loads saved XGBoost artifacts; `inference/api.py` implements the supplied API request style (`ppk`, `sc`, date range) and a batch endpoint.
- `setup_from_github.py` copies the original `Data Preparations` and `Model` Python modules from the user's local GitHub checkout. Their implementations are not recreated or changed here.

## Colab
Mount Google Drive and clone/pull the GitHub repository first. Place this package at `/content/HTS-Modular/`.

```bash
python /content/HTS-Modular/setup_from_github.py
python /content/HTS-Modular/run_all.py --mode inference --smoke-test
python /content/HTS-Modular/run_all.py --mode training
python /content/HTS-Modular/run_all.py --mode all --smoke-test
```

`--mode all` retrains using the original proven run_pipeline.py, but **requires the newly trained artifacts to be exported into `pipeline_output/inference_artifacts`**. The script does not automatically rebuild this artifact bridge. Do not assume the inference results use the newly trained model unless artifact versions are checked.

For a new inference input, use `--input '/content/drive/MyDrive/HTS-Model/pipeline_output/HTS Data.xlsx'`.

## API and Docker
Build: `docker build -t hts-api:dev .`
Run locally with an authorized artifact mount:

```bash
docker run --rm -p 127.0.0.1:8000:8000 -e HTS_API_KEY=change-me -v /absolute/path/to/inference_artifacts:/models:ro hts-api:dev
```

- `POST /inference` accepts `ppk`, `sc`, `start_date`, `end_date` following the attached API's shape, but returns 501 until a secure patient-record lookup connector is configured. This is intentional.
- `POST /predict` accepts a `records` array with all 42 model features; requires `x-api-key`. No smoke-test type casting is enabled in the API.
- `/health` checks only process availability.
- Before production: pin exact training dependencies, validate category encoding, enable TLS, secrets management, authentication/authorization, monitoring and audit logging.

**Synthetic records and smoke-test category casting are only for technical testing. Do not use outputs for clinical decisions or county performance assessment.**
