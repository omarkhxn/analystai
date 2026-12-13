import pandas as pd

from aai import clean
from aai.loadfile import file_sha256
from aai.profile import profile
from conftest import N_DUPLICATES


def do_clean(df):
    kept, removed = clean.drop_exact_duplicates(df)
    label_map = clean.build_label_map(kept, profile(kept))
    clean_df, changes = clean.apply_label_map(kept, label_map)
    return clean_df, changes, removed


def test_duplicates_are_dropped_and_first_copy_kept(bad_df):
    clean_df, _, removed = do_clean(bad_df)
    assert len(removed) == N_DUPLICATES
    assert len(clean_df) == len(bad_df) - N_DUPLICATES
    assert not clean_df.duplicated().any()


def test_labels_are_made_consistent(bad_df):
    clean_df, changes, _ = do_clean(bad_df)
    assert set(clean_df["channel"]) == {"online", "store"}
    assert len(changes) == 3


def test_wrong_totals_are_NOT_changed(bad_df):
    """The tool must not guess a fix for a wrong total."""
    clean_df, _, _ = do_clean(bad_df)
    assert (clean_df.loc[[10, 20, 30, 40], "total"] == bad_df.loc[[10, 20, 30, 40], "total"]).all()


def test_cleaning_is_reversible(bad_df):
    clean_df, changes, removed = do_clean(bad_df)
    rebuilt = clean.reverse(clean_df, changes, removed)
    pd.testing.assert_frame_equal(rebuilt, bad_df)


def test_input_dataframe_is_not_modified(bad_df):
    before = bad_df.copy()
    do_clean(bad_df)
    pd.testing.assert_frame_equal(bad_df, before)


def test_raw_file_is_never_overwritten(sample_csv, tmp_path):
    from aai import pipeline
    before = file_sha256(sample_csv)
    pipeline.run(sample_csv, "Do online orders differ from store orders in total?", out=tmp_path / "run")
    assert file_sha256(sample_csv) == before
