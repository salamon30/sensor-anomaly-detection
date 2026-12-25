"""Tests for the sensor anomaly detection pipeline.

They run on the same simulated data as the script, so no download is needed.
"""

import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sensor_project as sp  # noqa: E402

N_NORMAL, N_FAULTS, SEED = 200, 20, 42


@pytest.fixture(scope="module")
def data():
    return sp.generate_sensor_data(N_NORMAL, N_FAULTS, SEED)


@pytest.fixture(scope="module")
def result(data):
    df, _ = data
    out, _model = sp.detect_anomalies(df, contamination=0.09, seed=SEED)
    return out


def test_data_shape_and_labels(data):
    df, truth = data
    assert list(df.columns) == ["temperature", "vibration", "pressure"]
    assert len(df) == len(truth) == N_NORMAL + N_FAULTS
    assert (truth[:N_NORMAL] == "Normal").all()
    assert (truth[N_NORMAL:] == "FAULT").all()
    assert not df.isna().any().any()


def test_faults_run_hotter_and_shake_more(data):
    df, truth = data
    normal, fault = df[truth == "Normal"], df[truth == "FAULT"]
    for col in df.columns:
        assert fault[col].mean() > normal[col].mean()


def test_same_seed_gives_same_data():
    a, _ = sp.generate_sensor_data(N_NORMAL, N_FAULTS, SEED)
    b, _ = sp.generate_sensor_data(N_NORMAL, N_FAULTS, SEED)
    pd.testing.assert_frame_equal(a, b)


def test_detector_output_columns(result):
    assert set(result["status"]) <= {"Normal", "FAULT"}
    assert np.isfinite(result["anomaly_score"]).all()


def test_faults_score_lower_than_normals(result):
    # Isolation Forest: lower score means easier to isolate, i.e. more anomalous.
    normal = result["anomaly_score"].iloc[:N_NORMAL]
    fault = result["anomaly_score"].iloc[N_NORMAL:]
    assert fault.mean() < normal.mean()


def test_readme_results(result):
    """The numbers in the README's Results table."""
    m = sp.compute_metrics(result, N_FAULTS)
    assert (result["status"] == "FAULT").sum() == 20
    assert m["tp"] == 19 and m["fp"] == 1 and m["fn"] == 1
    assert m["precision"] == pytest.approx(0.95)
    assert m["recall"] == pytest.approx(0.95)
    assert m["f1"] == pytest.approx(0.95)


def test_metrics_on_a_hand_made_case():
    df = pd.DataFrame({"status": ["Normal", "FAULT", "Normal", "FAULT", "FAULT"]})
    # True faults are the last 2 rows (3 and 4), both flagged; row 1 is a false alarm.
    m = sp.compute_metrics(df, n_faults=2)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 0)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(1.0)


def test_metrics_when_nothing_is_flagged():
    df = pd.DataFrame({"status": ["Normal"] * 5})
    m = sp.compute_metrics(df, n_faults=2)
    assert m["precision"] == m["recall"] == m["f1"] == 0


def test_command_line_run_writes_the_dashboard(tmp_path):
    out = tmp_path / "chart.png"
    run = subprocess.run(
        [sys.executable, str(ROOT / "sensor_project.py"),
         "--n-normal", "100", "--n-faults", "10", "--output", str(out)],
        capture_output=True, text=True, env={**os.environ, "MPLBACKEND": "Agg"},
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert "F1 Score" in run.stdout
    assert out.exists() and out.stat().st_size > 10_000
