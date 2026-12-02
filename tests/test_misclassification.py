"""Tests for src/misclassification.py and the explain.py analysis workflow."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import pytest

import misclassification as mc

THRESHOLDS = [0.5, 1.5, 2.5, 3.5]


def toy_predictions() -> pd.DataFrame:
    raw = np.array([0.1, 1.6, 1.2, 3.0, 0.4, 2.45])
    return pd.DataFrame({
        "image": [f"{i}_left" for i in range(6)],
        "processed_path": [f"p{i}.jpg" for i in range(6)],
        "actual": [0, 1, 2, 3, 4, 2],
        "raw": raw,
        "predicted": np.digitize(raw, THRESHOLDS),
    })


def write_outputs(tmp_path, df, with_paths=True):
    test = df[["image", "actual"]].rename(columns={"actual": "level"})
    if with_paths:
        test["processed_path"] = df["processed_path"]
    test.to_csv(tmp_path / "test.csv", index=False)
    df[["actual", "raw", "predicted"]].to_csv(tmp_path / "preds.csv", index=False)
    df[["image", "processed_path"]].to_csv(tmp_path / "meta.csv", index=False)


def test_load_evaluation_outputs_joins_by_row_order(tmp_path):
    df = toy_predictions()
    write_outputs(tmp_path, df, with_paths=False)
    loaded = mc.load_evaluation_outputs(tmp_path / "preds.csv", tmp_path / "test.csv", tmp_path / "meta.csv")
    assert loaded["image"].tolist() == df["image"].tolist()
    assert loaded["processed_path"].tolist() == df["processed_path"].tolist()


def test_load_evaluation_outputs_rejects_misaligned_files(tmp_path):
    df = toy_predictions()
    write_outputs(tmp_path, df)
    shuffled = df.iloc[::-1][["actual", "raw", "predicted"]]
    shuffled.to_csv(tmp_path / "preds.csv", index=False)
    with pytest.raises(ValueError, match="do not match"):
        mc.load_evaluation_outputs(tmp_path / "preds.csv", tmp_path / "test.csv")

    df.iloc[:3][["actual", "raw", "predicted"]].to_csv(tmp_path / "preds.csv", index=False)
    with pytest.raises(ValueError, match="Row count"):
        mc.load_evaluation_outputs(tmp_path / "preds.csv", tmp_path / "test.csv")


def test_threshold_mismatch_is_detected():
    df = toy_predictions()
    mc.check_thresholds_match(df, THRESHOLDS)
    with pytest.raises(ValueError):
        mc.check_thresholds_match(df, [1.0, 2.0, 3.0, 4.0])


def test_analysis_columns():
    out = mc.add_analysis_columns(toy_predictions(), THRESHOLDS, temperature=0.4, referable_grade=2)
    # predicted: [0, 2, 1, 3, 0, 2]
    assert out["error"].tolist() == [0, 1, -1, 0, -4, 0]
    assert out["adjacent_error"].tolist() == [False, True, True, False, False, False]
    assert out["false_positive"].tolist() == [False, True, False, False, False, False]
    assert out["false_negative"].tolist() == [False, False, True, False, True, False]
    assert out["direction"].tolist()[:3] == ["correct", "over-graded", "under-graded"]
    np.testing.assert_allclose(out[[f"prob_{g}" for g in range(5)]].sum(axis=1), 1.0)
    # Raw 2.45 is 0.05 from a threshold, so it is low confidence.
    assert out.loc[5, "low_confidence"]
    # Input frame is not modified.
    assert "error" not in toy_predictions().columns


def test_summary_and_example_selection():
    out = mc.add_analysis_columns(toy_predictions(), THRESHOLDS, temperature=None)
    summary = mc.summarize(out)
    overview = summary["overview"].set_index("category")["count"]
    assert overview["Images"] == 6 and overview["Misclassified"] == 3
    assert overview["False negatives (referable)"] == 2
    assert int(summary["confusion_matrix"].to_numpy().sum()) == 6

    examples = mc.select_examples(out, per_category=2, seed=0)
    assert set(examples) == {"correct", "false_negative", "false_positive", "adjacent", "low_confidence"}
    assert examples["false_negative"].iloc[0]["abs_error"] == 4  # worst error first
    assert examples["correct"]["correct"].all()
    pd.testing.assert_frame_equal(examples["correct"], mc.select_examples(out, 2, 0)["correct"])


def test_flag_misleading_attention():
    stats = pd.DataFrame({"outside_retina_fraction": [0.05, 0.4, 0.0],
                          "retina_rim_fraction": [0.1, 0.0, 0.8]})
    assert mc.flag_misleading_attention(stats, 0.2, 0.5).tolist() == [False, True, True]


@pytest.mark.slow
def test_end_to_end_calibrate_and_analyze_on_synthetic_project(tmp_path, monkeypatch):
    """Runs the real CLI functions against a synthetic project (untrained model)."""
    import explain
    import explainability as xai
    from synthetic_project import create_synthetic_project

    create_synthetic_project(tmp_path, "resnet18", images_per_split=6)
    monkeypatch.setenv("DR_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(explain, "NUM_WORKERS", 0)
    config = xai.load_config()
    config["analysis"]["examples_per_category"] = 1

    explain.calibrate(argparse.Namespace(model="resnet18"), config)
    calibration = xai.load_calibration(xai.calibration_path(config, "resnet18"),
                                       tmp_path / "models" / "resnet18" / "best_model.pth")
    assert calibration["fitted_on"] == "validation" and calibration["temperature"] > 0

    explain.analyze(argparse.Namespace(model="resnet18", device="cpu", max_attention_images=2), config)
    out_dir = tmp_path / "reports" / "explainability" / "resnet18"
    analysis = pd.read_csv(out_dir / "test_analysis.csv")
    assert len(analysis) == 6 and "prob_0" in analysis.columns
    assert (out_dir / "summary_overview.csv").is_file()
    assert any((out_dir / "figures").glob("grid_*.png"))
    assert (out_dir / "misclassified_attention.csv").is_file()
