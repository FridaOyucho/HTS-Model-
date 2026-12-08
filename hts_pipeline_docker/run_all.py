import subprocess
import sys
import hashlib
from pathlib import Path

base = Path("/content/HTS-Model-/hts_pipeline_docker")
drive = Path("/content/drive/MyDrive/HTS-Model/pipeline_output")

# 1. Data preparation
print("STEP 1: DATA PREPARATION", flush=True)

subprocess.run(
    [sys.executable, str(base / "data_prep/run_data_prep.py")],
    check=True
)

# 2. Model training
print("STEP 2: MODEL TRAINING", flush=True)

subprocess.run(
    [sys.executable, str(base / "model/run_model.py")],
    check=True
)

# 3. Verify model artifacts
print("STEP 3: VERIFY MODEL ARTIFACTS", flush=True)

pairs = [
    ("models/best_model.pkl",
     "inference_artifacts/best_model.pkl"),
    ("models/encoder.pkl",
     "inference_artifacts/feature_encoder.pkl")
]

for trained, inference in pairs:
    a = drive / trained
    b = drive / inference

    if not a.exists() or not b.exists():
        raise FileNotFoundError(f"Missing artifact: {a} or {b}")

    if hashlib.sha256(a.read_bytes()).digest() != hashlib.sha256(b.read_bytes()).digest():
        raise ValueError(f"Artifacts do not match: {a.name}")

print("Model artifacts verified!", flush=True)

# 4. Inference
print("STEP 4: INFERENCE", flush=True)

subprocess.run(
    [
        sys.executable,
        str(base / "inference/run_inference.py"),
        "--input",
        str(drive / "HTS Data.xlsx"),
        "--base",
        str(drive),
        "--smoke-test"
    ],
    check=True
)

print("FULL HTS PIPELINE COMPLETED SUCCESSFULLY!")
