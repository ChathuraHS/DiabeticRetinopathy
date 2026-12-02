import json
import os
from pathlib import Path

import pandas as pd
from PIL import Image


PROJECT = Path(os.environ.get("DR_PROJECT_ROOT", Path(__file__).resolve().parents[1]))

REPORT_DIR = PROJECT / "reports"
SPLIT_DIR = PROJECT / "data" / "splits"
CONFIG_FILE = Path(__file__).resolve().parents[1] / "preprocessing_config.json"


def expected_image_size(config_path: Path = CONFIG_FILE) -> tuple[int, int]:
    """Read target (width, height) from preprocessing_config.json, defaulting to (640, 640)."""
    if config_path.is_file():
        data = json.loads(config_path.read_text(encoding="utf-8"))
        size = data.get("image_size")
        if isinstance(size, list) and len(size) == 2:
            return (int(size[0]), int(size[1]))
    return (640, 640)


def validate_dataset(project_root: Path = PROJECT, target_size: tuple[int, int] | None = None) -> None:
    """Validate processed images, labels, split coverage, and patient isolation."""
    report_dir = project_root / "reports"
    split_dir = project_root / "data" / "splits"
    image_size = target_size or expected_image_size(project_root / "preprocessing_config.json")

    metadata = pd.read_csv(report_dir / "processed_metadata.csv")
    failures = pd.read_csv(report_dir / "preprocessing_failures.csv")

    # 1. Check duplicate image IDs.
    if not metadata["image"].is_unique:
        raise ValueError("Duplicate image IDs found")

    # 2. Check valid labels.
    if not metadata["level"].isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Invalid label values found outside 0-4")

    # 3. Check valid split names.
    if not metadata["split"].isin(["train", "validation", "test"]).all():
        raise ValueError("Invalid split names found")

    # 4. Check that every processed image exists and is valid.
    for _, row in metadata.iterrows():
        path = Path(row["processed_path"])
        if not path.is_file():
            fallback = project_root / "data" / "processed" / "images" / f"{row['image']}.jpg"
            if fallback.is_file():
                path = fallback
            else:
                raise FileNotFoundError(f"Missing image: {path}")

        with Image.open(path) as image:
            if image.size != image_size:
                raise ValueError(f"Unexpected size {image.size} for {path}; expected {image_size}")
            if image.mode != "RGB":
                raise ValueError(f"Unexpected mode {image.mode} for {path}; expected RGB")
            image.verify()

    # 5. Check patient isolation.
    train = set(metadata.loc[metadata["split"] == "train", "patient_id"].astype(str))
    validation = set(metadata.loc[metadata["split"] == "validation", "patient_id"].astype(str))
    test = set(metadata.loc[metadata["split"] == "test", "patient_id"].astype(str))

    if not train.isdisjoint(validation) or not train.isdisjoint(test) or not validation.isdisjoint(test):
        raise ValueError("Patient overlap detected across dataset splits")

    # 6. Check that every split CSV row is accounted for.
    for split_name in ["train", "validation", "test"]:
        original_split = pd.read_csv(split_dir / f"{split_name}.csv")
        processed_split = metadata[metadata["split"] == split_name]

        expected_ids = set(original_split["image"])
        successful_ids = set(processed_split["image"])
        failed_ids = set(failures.loc[failures["split"] == split_name, "image"])

        if expected_ids != successful_ids.union(failed_ids):
            raise ValueError(f"Unaccounted images in {split_name}")
        if not successful_ids.isdisjoint(failed_ids):
            raise ValueError(f"Images marked both successful and failed in {split_name}")

    # 7. Display summary.
    print("\nDATASET VALIDATION COMPLETE")
    print(f"Target image size: {image_size}")
    print("\nImages by split:")
    print(metadata["split"].value_counts())

    print("\nClass distribution:")
    print(metadata.groupby(["split", "level"]).size().unstack(fill_value=0))

    original_size = metadata["source_size_bytes"].sum()
    processed_size = metadata["processed_size_bytes"].sum()

    print("\nStorage comparison:")
    print(f"Original: {original_size / (1024**3):.2f} GB")
    print(f"Processed: {processed_size / (1024**3):.2f} GB")

    if original_size > 0:
        reduction = (1 - processed_size / original_size) * 100
        print(f"Size reduction: {reduction:.2f}%")

    print("\nSuccessful images:", len(metadata))
    print("Preprocessing failures:", len(failures))


def main() -> None:
    validate_dataset()


if __name__ == "__main__":
    main()
