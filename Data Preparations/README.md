# HTS data preparation scripts

The original monolithic function file has been separated by responsibility.

Suggested execution order:
1. `get_data.py` - load, filter, merge source data
2. `dem_features.py` - age, sex, marital status, population features
3. `hiv_testing_history.py` - target availability and testing history
4. `clinical_features.py` - pregnancy, TB, PrEP/services, family/traditional features
5. `behaviour_features.py` - sexual/behavioural risk features
6. `partner_features.py` - partner HIV/risk features
7. `gbv_features.py` - violence and GBV features
8. `time_features.py` - day/month and positivity-over-time features
9. `finalize_data.py` - final drops and data-quality reports
10. `imputation_split.py` - GIS join, 60/20/20 split, sparse/simple imputation outputs

Each script retains the corresponding functions from the supplied source. A future refactor can move duplicated configuration/helpers into `config.py` and `helpers.py` once imports/package execution are established in your repository.
