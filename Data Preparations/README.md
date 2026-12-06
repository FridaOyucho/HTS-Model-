# hts data prep without GIS join

These modules expose functions from `_hts_core.py`, the revised consolidated HTS implementation. Keep all files together. The GIS-feature join is removed; the original Stage 1 facility crosswalk remains.

In Colab, clone or upload this folder, ensure input CSVs in `_hts_core.PATHS` are accessible, then run `!python "hts data prep without GIS join/run_hts_data_prep.py"` from the input data directory.

Stage 3 uses HTS directly, seed 2231, and 60/20/20 stratified splits. No actual dataset execution has been verified. These are modular wrappers, not independently rewritten original modules.
