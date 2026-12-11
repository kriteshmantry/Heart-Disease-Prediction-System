import pandas as pd
import pytest

from src.load_data import RAW_CSV, load, read_raw

pytestmark = pytest.mark.skipif(not RAW_CSV.exists(), reason="raw CSV not downloaded")


def _same_nulls(df):
    # Postgres returns missing booleans as None, the CSV as NaN; both mean "missing".
    return df.astype(object).where(df.notna(), None)


def test_db_round_trip_matches_csv():
    load()
    pd.testing.assert_frame_equal(_same_nulls(read_raw()), _same_nulls(pd.read_csv(RAW_CSV)))
