"""Command-line entry point for batch HTS scoring."""
import argparse
from .inference_pipeline import run_inference


def main():
    parser = argparse.ArgumentParser(description="Generate HTS XGBoost probabilities.")
    parser.add_argument("--input", required=True, help="CSV containing new HTS records")
    parser.add_argument("--artifacts", required=True, help="Artifact directory")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--locations", help="Optional facility/GIS CSV")
    parser.add_argument("--threshold-name", default="sensitivity_90")
    args = parser.parse_args()
    _, report = run_inference(args.input, args.artifacts, args.output, args.locations,
                              args.threshold_name)
    print(report)

if __name__ == "__main__":
    main()
