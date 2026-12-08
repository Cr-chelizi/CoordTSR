"""Portable manifest, image loaders and text inputs for the study model."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch

IMAGE_SIZE = 256


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"image_path", "mask_path", "split"} <= set(reader.fieldnames or ()):
            raise ValueError("Expected image_path, mask_path and split columns")
        rows = list(reader)
    for n, row in enumerate(rows, 1):
        for key in ("image_path", "mask_path"):
            file = Path(row[key])
            row[key] = path.parent / file
        row["sample_id"] = (row.get("sample_id") or "").strip() or str(n)
        row["text"] = (row.get("text") or "").strip()
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate sample_id")
    return rows


def image_tensor(path):
    with Image.open(path) as source:
        image = source.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
    return torch.from_numpy(array)


def mask_tensor(path):
    with Image.open(path) as source:
        mask = source.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
        array = np.asarray(mask)
        if not np.isin(array, [0, 1, 255]).all():
            raise ValueError("Masks must have binary pixel values (0 and 1 or 0 and 255)")
        return torch.from_numpy((array > 0).astype(np.float32))[None]


def prepare_tokens(texts, assets, visual_only=False):
    if visual_only:
        return torch.zeros(len(texts), 1, 768), torch.zeros(len(texts), 1, dtype=torch.bool)
    if assets is None:
        raise ValueError("Text embeddings require --text-assets")
    from .text import TextEncoder

    encoder = TextEncoder(assets)
    unique = sorted(set(texts))
    tokens, valid = encoder.encode(unique)
    lookup = {text: index for index, text in enumerate(unique)}
    indices = [lookup[text] for text in texts]
    return tokens[indices], valid[indices]


class ManifestDataset:
    def __init__(self, rows, tokens, valid):
        self.rows, self.tokens, self.valid = rows, tokens, valid

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return (
            image_tensor(row["image_path"]), mask_tensor(row["mask_path"]),
            self.tokens[index], self.valid[index], row["sample_id"],
        )
