"""Misclassification analysis built on the existing evaluation outputs.

This module does not run a new evaluation. It reads the files written by
``src/evaluate.py``:

* ``reports/<model>_test_predictions.csv`` with columns ``actual, raw, predicted``,
  in the same row order as ``data/splits/test.csv`` (the test loader uses
  ``shuffle=False``).

It attaches image IDs from ``test.csv`` and checks that the two files really
line up. It then labels each prediction (correct, over-graded, under-graded,
adjacent-grade confusion, false positive or false negative for "referable"
grades, low confidence).

Educational analysis only. "False positive" and "false negative" refer to the
model's agreement with dataset labels, not to clinical outcomes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from explainability import NUM_GRADES, ordinal_probabilities, threshold_margin

PREDICTION_COLUMNS = {"actual", "raw", "predicted"}


def load_evaluation_outputs(
    predictions_csv: str | Path,
    test_csv: str | Path,
    processed_metadata_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Join existing test predictions with the test split, row by row.

    Raises:
        FileNotFoundError: if a required file is missing.
        ValueError: if the files do not line up (different lengths or labels),
            which would mean the predictions belong to a different split.
    """
    predictions_csv, test_csv = Path(predictions_csv), Path(test_csv)
    for path in (predictions_csv, test_csv):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    predictions = pd.read_csv(predictions_csv)
    missing = PREDICTION_COLUMNS - set(predictions.columns)
    if missing:
        raise ValueError(f"{predictions_csv.name} is missing columns: {sorted(missing)}")

    test = pd.read_csv(test_csv)
    if len(test) != len(predictions):
        raise ValueError(
            f"Row count mismatch: {len(test)} rows in {test_csv.name} vs "
            f"{len(predictions)} in {predictions_csv.name}."
        )
    if not np.array_equal(test["level"].to_numpy(int), predictions["actual"].to_numpy(int)):
        raise ValueError(
            "Labels in the predictions file do not match test.csv row by row. "
            "The predictions were probably produced from a different split."
        )

    if "processed_path" not in test.columns:
        if processed_metadata_csv is None or not Path(processed_metadata_csv).is_file():
            raise ValueError(
                "test.csv has no processed_path column and processed_metadata.csv was not found."
            )
        metadata = pd.read_csv(processed_metadata_csv, usecols=["image", "processed_path"])
        test = test.merge(metadata, on="image", how="left", validate="one_to_one")
        if test["processed_path"].isna().any():
            raise ValueError("Some test images have no processed_path in processed_metadata.csv.")

    columns = ["image", "processed_path"] + [c for c in ["patient_id"] if c in test.columns]
    result = test[columns].reset_index(drop=True).copy()
    result["actual"] = predictions["actual"].astype(int).to_numpy()
    result["raw"] = predictions["raw"].astype(float).to_numpy()
    result["predicted"] = predictions["predicted"].astype(int).to_numpy()
    return result


def check_thresholds_match(df: pd.DataFrame, thresholds: Sequence[float]) -> None:
    """Ensure the saved predictions were made with these thresholds.

    A mismatch means the predictions file and the checkpoint do not belong
    together.
    """
    recomputed = np.digitize(df["raw"].to_numpy(), list(thresholds))
    mismatches = int((recomputed != df["predicted"].to_numpy()).sum())
    if mismatches:
        raise ValueError(
            f"{mismatches} saved predictions disagree with the checkpoint thresholds. "
            "The predictions file and checkpoint may not belong together."
        )


def add_analysis_columns(
    df: pd.DataFrame,
    thresholds: Sequence[float],
    temperature: float | None = None,
    referable_grade: int = 2,
    low_margin: float = 0.15,
    low_probability: float = 0.5,
) -> pd.DataFrame:
    """Return a copy of ``df`` with error-analysis columns added.

    * ``error``: predicted minus actual grade. Positive means over-graded.
    * ``adjacent_error``: wrong by exactly one grade.
    * ``false_positive`` / ``false_negative``: relative to
      ``grade >= referable_grade``.
    * ``margin``: distance from the raw score to the nearest threshold.
    * ``prob_<k>`` and ``max_probability``: ordinal pseudo-probabilities,
      only when a validation-fitted ``temperature`` is given.
    * ``low_confidence``: small margin, or low maximum probability.
    """
    if not 0 < referable_grade < NUM_GRADES:
        raise ValueError("referable_grade must be between 1 and 4.")

    out = df.copy()
    out["error"] = out["predicted"] - out["actual"]
    out["abs_error"] = out["error"].abs()
    out["correct"] = out["error"] == 0
    out["direction"] = np.select(
        [out["error"] > 0, out["error"] < 0], ["over-graded", "under-graded"], "correct"
    )
    out["adjacent_error"] = out["abs_error"] == 1

    actual_positive = out["actual"] >= referable_grade
    predicted_positive = out["predicted"] >= referable_grade
    out["false_positive"] = predicted_positive & ~actual_positive
    out["false_negative"] = actual_positive & ~predicted_positive

    out["margin"] = threshold_margin(out["raw"].to_numpy(), thresholds)
    low_confidence = out["margin"] < low_margin

    if temperature is not None:
        probabilities = ordinal_probabilities(out["raw"].to_numpy(), thresholds, temperature)
        for grade in range(NUM_GRADES):
            out[f"prob_{grade}"] = probabilities[:, grade]
        out["max_probability"] = probabilities.max(axis=1)
        low_confidence |= out["max_probability"] < low_probability

    out["low_confidence"] = low_confidence
    return out


def summarize(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Count tables for the analysis. Every number is computed from ``df``."""
    total = len(df)
    errors = df[~df["correct"]]

    def share(count: int) -> float:
        return count / total if total else float("nan")

    rows = [
        ("Images", total),
        ("Correct", int(df["correct"].sum())),
        ("Misclassified", len(errors)),
        ("Adjacent-grade errors (|error| = 1)", int(df["adjacent_error"].sum())),
        ("Errors of 2+ grades", int((df["abs_error"] >= 2).sum())),
        ("Over-graded", int((df["error"] > 0).sum())),
        ("Under-graded", int((df["error"] < 0).sum())),
        ("False positives (referable)", int(df["false_positive"].sum())),
        ("False negatives (referable)", int(df["false_negative"].sum())),
        ("Low confidence", int(df["low_confidence"].sum())),
        ("Low confidence and misclassified", int((df["low_confidence"] & ~df["correct"]).sum())),
    ]
    overview = pd.DataFrame(rows, columns=["category", "count"])
    overview["fraction_of_images"] = overview["count"].map(share)

    adjacent = (
        errors[errors["adjacent_error"]]
        .groupby(["actual", "predicted"]).size()
        .rename("count").reset_index()
        .sort_values("count", ascending=False, ignore_index=True)
    )
    confusion = pd.crosstab(df["actual"], df["predicted"]).reindex(
        index=range(NUM_GRADES), columns=range(NUM_GRADES), fill_value=0
    )
    confusion.index.name, confusion.columns.name = "actual", "predicted"

    low_confidence_accuracy = (
        df.groupby("low_confidence")["correct"].agg(["count", "mean"])
        .rename(columns={"mean": "accuracy"}).reset_index()
    )
    return {
        "overview": overview,
        "adjacent_confusions": adjacent,
        "confusion_matrix": confusion,
        "low_confidence_accuracy": low_confidence_accuracy,
    }


def select_examples(df: pd.DataFrame, per_category: int = 4, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Pick representative examples for visual inspection.

    The selection is deterministic for a given ``seed``:

    * ``correct``: random correct examples, spread across grades.
    * ``false_negative`` / ``false_positive``: the largest grade errors first.
    * ``adjacent``: one-grade errors that are furthest from a threshold, so
      the model was "sure" but wrong.
    * ``low_confidence``: smallest margin to a threshold.
    """
    if per_category <= 0:
        raise ValueError("per_category must be positive.")

    correct = df[df["correct"]]
    per_grade = max(1, int(np.ceil(per_category / NUM_GRADES)))
    correct_examples = (
        correct.sample(frac=1.0, random_state=seed)
        .groupby("actual").head(per_grade)
        .sort_values("actual", ascending=False)
        .head(per_category)
    )

    def worst(subset: pd.DataFrame) -> pd.DataFrame:
        return subset.sort_values(["abs_error", "margin"], ascending=[False, False]).head(per_category)

    return {
        "correct": correct_examples,
        "false_negative": worst(df[df["false_negative"]]),
        "false_positive": worst(df[df["false_positive"]]),
        "adjacent": df[df["adjacent_error"]].sort_values("margin", ascending=False).head(per_category),
        "low_confidence": df[df["low_confidence"]].sort_values("margin").head(per_category),
    }


def flag_misleading_attention(
    stats: pd.DataFrame, outside_retina: float = 0.2, rim: float = 0.5
) -> pd.Series:
    """Heuristic flag for attention concentrated off the retina or on its rim.

    ``stats`` needs ``outside_retina_fraction`` and ``retina_rim_fraction``
    columns (see ``explainability.attention_statistics``). A flagged image is
    a candidate for manual review; the flag does not prove the explanation
    is wrong.
    """
    return (stats["outside_retina_fraction"] > outside_retina) | (stats["retina_rim_fraction"] > rim)
