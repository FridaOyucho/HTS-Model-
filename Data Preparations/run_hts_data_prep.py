from get_data import run_stage1_combine_and_filter
from finalize_data import run_stage2_clean_and_engineer
from imputation_split import run_stage3_impute_and_split

if __name__ == "__main__":
    run_stage1_combine_and_filter()
    run_stage2_clean_and_engineer()
    run_stage3_impute_and_split()
    print("Data preparation complete")
