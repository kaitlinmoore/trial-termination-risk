"""Path helper tests: DATA_DIR set, unset and blank."""

from pathlib import Path

from trial_termination_risk import paths


def test_data_dir_uses_env_value(tmp_path):
    assert paths.data_dir({"DATA_DIR": str(tmp_path)}) == tmp_path


def test_data_dir_accepts_forward_slash_windows_form():
    assert paths.data_dir({"DATA_DIR": "C:/dev/data/x"}) == Path("C:/dev/data/x")


def test_data_dir_falls_back_to_repo_data_when_unset():
    assert paths.data_dir({}) == paths.REPO_ROOT / "data"


def test_data_dir_blank_value_counts_as_unset():
    assert paths.data_dir({"DATA_DIR": "  "}) == paths.REPO_ROOT / "data"


def test_subfolders_hang_off_data_dir(tmp_path):
    env = {"DATA_DIR": str(tmp_path)}
    assert paths.aact_dir("2026-11-01", env) == tmp_path / "aact" / "2026-11-01"
    assert paths.history_dir(env) == tmp_path / "history"
    assert paths.derived_dir(env) == tmp_path / "derived"


def test_env_file_is_read_when_no_mapping_given(monkeypatch, tmp_path):
    # Shell value wins over .env (override=False), so setting it here must be honoured.
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert paths.data_dir() == tmp_path
