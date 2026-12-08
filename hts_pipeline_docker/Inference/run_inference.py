from pathlib import Path
import pandas as pd
from predict_core import load_bundle, score_dataframe

# Google Drive
base = Path("/content/drive/MyDrive/HTS-Model/pipeline_output")

# Load HTS data
df = pd.read_excel(base / "HTS Data.xlsx", sheet_name="Inference Data")

# Load trained model and generate predictions
model = load_bundle(base / "inference_artifacts")

results = score_dataframe(
    df,
    model,
    allow_smoke_cast=True
)

# Save predictions
output = base / "mode2/new_hts_scored.csv"
output.parent.mkdir(parents=True, exist_ok=True)

results.to_csv(output, index=False)

print("Inference completed successfully!")
print("Records scored:", len(results))
print("Records flagged:", results["SelectedForHTS"].sum())
print("Saved to:", output)
