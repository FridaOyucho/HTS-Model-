"""End-to-end orchestration for HTS batch inference."""
from pathlib import Path
from .artifacts import load_inference_artifacts
from .config import DEFAULT_THRESHOLD_NAME, ID_COLUMNS
from .generate_inference import (
    build_inference_output, generate_predictions, resolve_threshold, transform_features,
)
from .get_inference_data import load_inference_data, validate_record_keys
from .prepare_inference_data import prepare_model_features


def run_inference(source, artifact_dir, output_path=None,
                  threshold_name=DEFAULT_THRESHOLD_NAME, threshold=None,
                  input_is_engineered=False, strict_schema=False):
    """Score raw or already-engineered HTS records.

    The incoming data must already contain the GIS variables created from the GIS
    dataset during the upstream data-preparation process. No location variables are
    generated or joined inside inference.
    """
    data = load_inference_data(source)
    key_report = validate_record_keys(data, ID_COLUMNS)
    model, encoder, metadata = load_inference_artifacts(artifact_dir)
    raw_columns = metadata.get("raw_feature_columns")
    if not raw_columns:
        raise ValueError("model_metadata.json does not contain raw_feature_columns.")
    features, schema_report = prepare_model_features(
        data, raw_columns, input_is_engineered=input_is_engineered, strict=strict_schema
    )
    encoded_features = transform_features(features, encoder)
    operating_threshold = resolve_threshold(metadata, threshold_name, threshold)
    probabilities, selected = generate_predictions(model, encoded_features, operating_threshold)
    output = build_inference_output(
        data, probabilities, selected, operating_threshold,
        metadata.get("model_version", "unknown"), ID_COLUMNS,
    )
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(output_path, index=False)
    report = {
        "keys": key_report, "schema": schema_report,
        "records_scored": len(output),
        "records_selected": int(output["SelectedForHTS"].sum()),
        "threshold_name": threshold_name,
        "threshold": operating_threshold,
        "model_version": metadata.get("model_version", "unknown"),
        "input_is_engineered": input_is_engineered,
    }
    return output, report
