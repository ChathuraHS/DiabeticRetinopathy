import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_SIZE = 640
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# --------------------------------------------------
# Retina-specific preprocessing
# --------------------------------------------------

def crop_retina(img, threshold=15):
    """Crop black borders/padding, pad back to a square, resize."""
    mask = img.mean(axis=2) > threshold

    if mask.sum() > 100:
        ys, xs = np.where(mask)
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = img.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    left = (side - w) // 2
    img = cv2.copyMakeBorder(
        img, top, side - h - top, left, side - w - left,
        cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )

    return cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE),
                      interpolation=cv2.INTER_AREA)


def ben_graham(img, sigma=None):
    """Subtract local average colour to highlight lesions."""
    sigma = sigma or IMAGE_SIZE / 50
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    img = cv2.addWeighted(img, 4, blurred, -4, 128)

    # Grey out everything outside the circular retina.
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    c = IMAGE_SIZE // 2
    cv2.circle(mask, (c, c), int(c * 0.95), 1, -1)
    img[mask == 0] = 128
    return img


def load_image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = crop_retina(img)
    img = ben_graham(img)
    return Image.fromarray(img)


# --------------------------------------------------
# Transforms (applied after Ben Graham, so no ColorJitter)
# --------------------------------------------------

TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomAffine(
        degrees=180,
        scale=(0.9, 1.1),
        fill=(128, 128, 128)
    ),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

TEST_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


def _resolve_processed_paths(df: pd.DataFrame, csv_path: Path) -> list[str]:
    """Resolve processed image paths, handling missing or relocated processed_path columns."""
    default_root = Path(os.environ.get("DR_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
    inferred_root = csv_path.resolve().parents[2] if len(csv_path.resolve().parents) >= 3 else default_root
    processed_dir = inferred_root / "data" / "processed" / "images"
    if not processed_dir.is_dir():
        processed_dir = default_root / "data" / "processed" / "images"

    if "processed_path" in df.columns:
        resolved = []
        for image_id, raw_path in zip(df["image"].astype(str), df["processed_path"].astype(str)):
            candidate = Path(raw_path)
            if candidate.is_file():
                resolved.append(str(candidate))
            else:
                local_fallback = processed_dir / f"{image_id}.jpg"
                resolved.append(str(local_fallback) if local_fallback.is_file() else raw_path)
        return resolved

    for root in (inferred_root, default_root):
        metadata_csv = root / "reports" / "processed_metadata.csv"
        if metadata_csv.is_file():
            metadata = pd.read_csv(metadata_csv, usecols=["image", "processed_path"])
            lookup = dict(zip(metadata["image"].astype(str), metadata["processed_path"].astype(str)))
            resolved = []
            for image_id in df["image"].astype(str):
                if image_id in lookup:
                    candidate = Path(lookup[image_id])
                    if candidate.is_file():
                        resolved.append(str(candidate))
                        continue
                resolved.append(str(processed_dir / f"{image_id}.jpg"))
            return resolved

    if "image" not in df.columns:
        raise KeyError("Split CSV must contain either 'processed_path' or 'image' column.")
    return [str(processed_dir / f"{image_id}.jpg") for image_id in df["image"].astype(str)]


class RetinopathyDataset(Dataset):

    def __init__(self, csv_path, transform=None):
        csv_file = Path(csv_path)
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.paths = _resolve_processed_paths(self.df, csv_file)
        self.labels = self.df["level"].astype(int).tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        image = load_image(self.paths[index])

        if self.transform:
            image = self.transform(image)

        return image, self.labels[index]