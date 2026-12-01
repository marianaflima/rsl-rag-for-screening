from pathlib import Path

import pandas as pd

from src.config import load_config

cfg = load_config()

SLR_1_FILE = Path(__file__).resolve().parent.parent.parent / cfg["evaluation"]["baseline"]["slr_1"]
SLR_2_FILE = Path(__file__).resolve().parent.parent.parent / cfg["evaluation"]["baseline"]["slr_2"]

def obtain_expected_articles_from_slr_1():
    with open(SLR_1_FILE, "r", encoding="utf-8") as f:
        slr_1_baseline = pd.read_csv(f)

    excluded_at_title_and_abstract_filter = (slr_1_baseline['final_status'] == 'excluded at title/abstract')

    expected_excluded_at_title_and_abstract = slr_1_baseline[excluded_at_title_and_abstract_filter]
    expected_not_excluded_at_title_and_abstract = slr_1_baseline[~excluded_at_title_and_abstract_filter]

    return expected_not_excluded_at_title_and_abstract, expected_excluded_at_title_and_abstract

def obtain_expected_articles_from_slr_2():

    with open(SLR_2_FILE, "r", encoding="utf-8") as f:
        slr_2_baseline = pd.read_csv(f)

    excluded_at_title_and_abstract_filter = (slr_2_baseline['Decision'] == 'Exclude at title-abstract')

    expected_excluded_at_title_and_abstract = slr_2_baseline[excluded_at_title_and_abstract_filter]
    expected_not_excluded_at_title_and_abstract = slr_2_baseline[~excluded_at_title_and_abstract_filter]

    return expected_not_excluded_at_title_and_abstract, expected_excluded_at_title_and_abstract

