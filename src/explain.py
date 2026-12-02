"""Command-line tool for Grad-CAM explanations and misclassification analysis.

Run from the repository root (educational use only):

    # 1. Fit ordinal pseudo-probability temperature on the VALIDATION set
    python src/explain.py calibrate --model efficientnet_b0

    # 2. Explain one processed image
    python src/explain.py image --model efficientnet_b0 --image <path-to-processed.jpg>

    # 3. Analyse misclassifications using reports/<model>_test_predictions.csv
    python src/explain.py analyze --model efficientnet_b0

Outputs go to ``reports/explainability/`` (configured in
``configs/explainability.json``). Image pixels and per-image predictions are
written only to local, Git-ignored report files, never to the console log.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without opening windows

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader

import explainability as xai
import misclassification as mc
from dataset import TEST_TRANSFORM, RetinopathyDataset
from train import DEVICE, NUM_WORKERS, predict_raw

MODEL_CHOICES = ["resnet18", "efficientnet_b0"]


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(text))


def _checkpoint_path(config: dict, model_name: str) -> Path:
    return xai.resolve_path(config, "models_dir") / model_name / "best_model.pth"


def _target_layer(model: torch.nn.Module, config: dict, model_name: str) -> torch.nn.Module:
    override = config.get("target_layer_overrides", {}).get(model_name)
    return xai.get_target_layer(model, model_name, override)


def _split_csv_with_paths(config: dict, split: str, output_dir: Path) -> Path:
    """Return a split CSV that has ``processed_path``.

    The original split file is never modified. If it lacks the column, a
    joined copy is written to the output directory (split membership and order
    unchanged).
    """
    split_csv = xai.resolve_path(config, "splits_dir") / f"{split}.csv"
    if not split_csv.is_file():
        raise FileNotFoundError(f"Split file not found: {split_csv}")
    df = pd.read_csv(split_csv)
    if "processed_path" in df.columns:
        return split_csv

    metadata_csv = xai.resolve_path(config, "processed_metadata")
    if not metadata_csv.is_file():
        raise FileNotFoundError(f"{split_csv.name} lacks processed_path and {metadata_csv} is missing.")
    metadata = pd.read_csv(metadata_csv, usecols=["image", "processed_path"])
    joined = df.merge(metadata, on="image", how="left", validate="one_to_one")
    if joined["processed_path"].isna().any() or len(joined) != len(df):
        raise ValueError(f"Could not resolve processed_path for every row of {split_csv.name}.")
    output_dir.mkdir(parents=True, exist_ok=True)
    joined_csv = output_dir / f"{split}_with_processed_path.csv"
    joined.to_csv(joined_csv, index=False)
    return joined_csv


def _load_optional_calibration(config: dict, model_name: str, checkpoint: Path) -> dict | None:
    try:
        return xai.load_calibration(xai.calibration_path(config, model_name), checkpoint)
    except (FileNotFoundError, ValueError) as error:
        print(f"Warning: {error}\nContinuing without ordinal pseudo-probabilities.")
        return None


# --------------------------------------------------
# Sub-commands
# --------------------------------------------------

def calibrate(args: argparse.Namespace, config: dict) -> None:
    """Fit the ordinal temperature on validation predictions (never on test)."""
    checkpoint_path = _checkpoint_path(config, args.model)
    # predict_raw sends batches to train.DEVICE, so the model must live there too.
    model, checkpoint = xai.load_trained_model(checkpoint_path, DEVICE)
    thresholds = xai.checkpoint_thresholds(checkpoint)
    output_dir = xai.resolve_path(config, "output_dir")

    validation_csv = _split_csv_with_paths(config, "validation", output_dir)
    loader = DataLoader(
        RetinopathyDataset(validation_csv, TEST_TRANSFORM),
        batch_size=config["batch_size"], shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda",
    )
    print(f"Predicting validation set with {args.model} (TTA={config['tta']}) ...")
    raw, labels = predict_raw(model, loader, tta=config["tta"])

    temperature, nll = xai.fit_temperature(raw, labels, thresholds)
    calibration = {
        "model_name": args.model,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": xai.file_sha256(checkpoint_path),
        "thresholds": thresholds,
        "temperature": temperature,
        "validation_mean_nll": nll,
        "validation_images": int(len(labels)),
        "tta": bool(config["tta"]),
        "fitted_on": "validation",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Approximate ordinal pseudo-probabilities derived from a regression score.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = xai.calibration_path(config, args.model)
    path.write_text(json.dumps(calibration, indent=4), encoding="utf-8")
    pd.DataFrame({"actual": labels, "raw": raw}).to_csv(
        output_dir / f"{args.model}_validation_predictions.csv", index=False
    )
    print(f"Temperature: {temperature:.4f} (validation mean NLL {nll:.4f}, n={len(labels)})")
    print(f"Saved: {path}")


def explain_single(args: argparse.Namespace, config: dict) -> None:
    """Explain one image and save a four-panel figure."""
    checkpoint_path = _checkpoint_path(config, args.model)
    model, checkpoint = xai.load_trained_model(checkpoint_path, args.device)
    thresholds = xai.checkpoint_thresholds(checkpoint)
    calibration = _load_optional_calibration(config, args.model, checkpoint_path)
    temperature = calibration["temperature"] if calibration else None

    explanation = xai.explain_image(
        model, args.image, _target_layer(model, config, args.model), thresholds,
        temperature=temperature, target_class=args.target_class,
        tta=config["tta"] and not args.no_tta,
        alpha=config["overlay"]["alpha"], colormap=config["overlay"]["colormap"],
    )
    names = config["class_names"]
    fig = xai.plot_explanation(
        explanation, names,
        title=f"{args.model}: predicted {names[explanation.predicted_class]} | "
              f"explaining {explanation.target_description}",
        colormap=config["overlay"]["colormap"],
    )
    output = Path(args.output) if args.output else (
        xai.resolve_path(config, "output_dir") / args.model / "single"
        / f"{_safe_name(Path(args.image).stem)}_gradcam.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=120)
    plt.close(fig)
    print(f"Saved: {output}")


def analyze(args: argparse.Namespace, config: dict) -> None:
    """Misclassification analysis with Grad-CAM examples."""
    reports_dir = xai.resolve_path(config, "reports_dir")
    out_dir = xai.resolve_path(config, "output_dir") / args.model
    figure_dir = out_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = _checkpoint_path(config, args.model)
    model, checkpoint = xai.load_trained_model(checkpoint_path, args.device)
    thresholds = xai.checkpoint_thresholds(checkpoint)
    calibration = _load_optional_calibration(config, args.model, checkpoint_path)
    temperature = calibration["temperature"] if calibration else None
    settings = config["analysis"]

    df = mc.load_evaluation_outputs(
        reports_dir / f"{args.model}_test_predictions.csv",
        xai.resolve_path(config, "splits_dir") / "test.csv",
        xai.resolve_path(config, "processed_metadata"),
    )
    mc.check_thresholds_match(df, thresholds)
    df = mc.add_analysis_columns(
        df, thresholds, temperature,
        referable_grade=settings["referable_grade"],
        low_margin=settings["low_margin"], low_probability=settings["low_probability"],
    )
    df.to_csv(out_dir / "test_analysis.csv", index=False)

    summary = mc.summarize(df)
    for name, table in summary.items():
        table.to_csv(out_dir / f"summary_{name}.csv", index=name == "confusion_matrix")
    print(summary["overview"].to_string(index=False))

    names = config["class_names"]
    layer = _target_layer(model, config, args.model)
    common = dict(tta=config["tta"], alpha=config["overlay"]["alpha"],
                  colormap=config["overlay"]["colormap"])

    def run(row: pd.Series) -> xai.ImageExplanation:
        return xai.explain_image(model, row["processed_path"], layer, thresholds, temperature, **common)

    # Representative examples per category.
    attention_rows = []
    examples = mc.select_examples(df, settings["examples_per_category"], settings["random_seed"])
    for category, rows in examples.items():
        explanations, titles = [], []
        for _, row in rows.iterrows():
            explanation = run(row)
            title = (f"{row['image']}: true {names[row['actual']]}, "
                     f"predicted {names[row['predicted']]} (score {row['raw']:.2f})")
            fig = xai.plot_explanation(explanation, names, title, true_class=int(row["actual"]),
                                       colormap=config["overlay"]["colormap"])
            fig.savefig(figure_dir / f"{category}_{_safe_name(row['image'])}.png", dpi=110)
            plt.close(fig)
            explanations.append(explanation)
            titles.append(f"{row['image']}\ntrue {row['actual']} / pred {row['predicted']}")
            stats = xai.attention_statistics(explanation.heatmap, explanation.display_image,
                                             settings["retina_intensity_threshold"],
                                             settings["edge_band_fraction"])
            attention_rows.append({"category": category, "image": row["image"], **stats})
        if explanations:
            fig = xai.plot_comparison_grid(explanations, titles)
            fig.savefig(figure_dir / f"grid_{category}.png", dpi=100)
            plt.close(fig)
        print(f"{category}: {len(explanations)} example(s)")

    # Attention statistics for the worst misclassifications.
    errors = df[~df["correct"]].sort_values(["abs_error", "margin"], ascending=[False, False])
    errors = errors.head(args.max_attention_images)
    misleading_rows = []
    for _, row in errors.iterrows():
        explanation = run(row)
        stats = xai.attention_statistics(explanation.heatmap, explanation.display_image,
                                         settings["retina_intensity_threshold"],
                                         settings["edge_band_fraction"])
        misleading_rows.append({"image": row["image"], "actual": row["actual"],
                                "predicted": row["predicted"], **stats})

    pd.DataFrame(attention_rows).to_csv(out_dir / "example_attention.csv", index=False)
    if misleading_rows:
        attention = pd.DataFrame(misleading_rows)
        attention["possibly_misleading"] = mc.flag_misleading_attention(
            attention, settings["outside_retina_attention"], settings["edge_attention"]
        )
        attention.to_csv(out_dir / "misclassified_attention.csv", index=False)
        flagged = attention[attention["possibly_misleading"]].head(settings["examples_per_category"])
        print(f"Attention checked for {len(attention)} misclassified image(s); "
              f"{int(attention['possibly_misleading'].sum())} flagged for review.")
        if len(flagged):
            lookup = df.set_index("image", drop=False)
            explanations = [run(lookup.loc[image]) for image in flagged["image"]]
            titles = [f"{r.image}\ntrue {r.actual} / pred {r.predicted}\n"
                      f"outside {r.outside_retina_fraction:.0%}, rim {r.retina_rim_fraction:.0%}"
                      for r in flagged.itertuples()]
            fig = xai.plot_comparison_grid(explanations, titles)
            fig.savefig(figure_dir / "grid_possibly_misleading_attention.png", dpi=100)
            plt.close(fig)

    print(f"Outputs saved to: {out_dir}")


# --------------------------------------------------
# Entry point
# --------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(xai.CONFIG_PATH), help="Explainability config JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    cal = sub.add_parser("calibrate", help="Fit ordinal temperature on the validation set")
    cal.add_argument("--model", required=True, choices=MODEL_CHOICES)

    img = sub.add_parser("image", help="Explain one processed image")
    img.add_argument("--model", required=True, choices=MODEL_CHOICES)
    img.add_argument("--image", required=True, help="Path to a processed (640x640) image")
    img.add_argument("--target-class", type=int, default=None,
                     help="Grade 0-4 to explain (default: the severity score)")
    img.add_argument("--no-tta", action="store_true", help="Explain a single view only")
    img.add_argument("--device", default=None, help="cpu or cuda (default: auto)")
    img.add_argument("--output", default=None, help="Output PNG path")

    ana = sub.add_parser("analyze", help="Misclassification analysis with Grad-CAM")
    ana.add_argument("--model", required=True, choices=MODEL_CHOICES)
    ana.add_argument("--device", default=None, help="cpu or cuda (default: auto)")
    ana.add_argument("--max-attention-images", type=int, default=100,
                     help="Worst misclassified images to check for misleading attention")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = xai.load_config(args.config)
    {"calibrate": calibrate, "image": explain_single, "analyze": analyze}[args.command](args, config)


if __name__ == "__main__":
    main()
