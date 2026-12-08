"""Evaluate a checkpoint on a user-supplied manifest."""
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
import csv
import json
from math import hypot

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoints import load_state
from .data import IMAGE_SIZE, ManifestDataset, prepare_tokens, read_manifest
from .extent import transform
from .metrics import binary_metrics
from .model import CoordTSR


def cyclic_mismatch(texts):
    """Group identical descriptions, then rotate by the maximum frequency."""
    ordered = sorted(range(len(texts)), key=texts.__getitem__)
    shift = max(Counter(texts).values())
    rotated = ordered[shift:] + ordered[:shift]
    output = [""] * len(texts)
    for source, target in zip(ordered, rotated):
        output[source] = texts[target]
    return output


def evaluation_text(rows, mode, dataset=None, prompt=None):
    texts = [row["text"] for row in rows]
    if mode == "case":
        return texts
    if mode == "uniform":
        if not prompt:
            raise ValueError("Uniform mode requires a nonempty --prompt")
        return [prompt] * len(rows)
    if mode == "cyclic":
        return cyclic_mismatch(texts)
    if mode in ("empty", "visual"):
        return [""] * len(rows)
    if dataset is None:
        raise ValueError("Extent edits require --dataset")
    field = {"extent-only": 0, "extent-stripped": 1, "wrong-extent": 2}[mode]
    return [transform(dataset, text)[field] for text in texts]


@torch.inference_mode()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path, help="New per-image CSV")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--mode", choices=("case", "uniform", "visual", "empty", "cyclic",
                                          "extent-only", "extent-stripped", "wrong-extent"), default="case")
    parser.add_argument("--dataset", choices=("qata", "busi", "kvasir"))
    parser.add_argument("--prompt")
    parser.add_argument("--text-assets", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    rows = sorted((r for r in read_manifest(args.manifest) if r["split"] == args.split),
                  key=lambda r: r["sample_id"])
    if not rows:
        parser.error("manifest has no records for that split")
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    texts = evaluation_text(rows, args.mode, args.dataset, args.prompt)
    if args.mode == "cyclic":
        print(json.dumps({"changed_texts": sum(x != r["text"] for x, r in zip(texts, rows)),
                          "records": len(rows)}))
    tokens, valid = prepare_tokens(texts, args.text_assets, args.mode in ("visual", "empty"))
    model = CoordTSR(use_text=args.mode != "visual")
    model.load_state_dict(load_state(args.checkpoint), strict=True)
    model.to(args.device).eval()

    scores = []
    for x, target, t, v, ids in DataLoader(ManifestDataset(rows, tokens, valid), batch_size=args.batch_size):
        logits = model(x.to(args.device), t.to(args.device), v.to(args.device))["logits"]
        for name, probability, truth in zip(ids, logits.sigmoid().cpu().numpy(), target.numpy()):
            row = dict(sample_id=name, **binary_metrics(probability[0], truth[0]))
            row["penalized_hd95_pixels"] = (hypot(IMAGE_SIZE, IMAGE_SIZE)
                                            if row["hd95_pixels"] is None else row["hd95_pixels"])
            scores.append(row)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    print(json.dumps({"records": len(scores),
                      **{key: float(np.mean([row[key] for row in scores])) for key in
                         ("dice", "iou", "boundary_f1", "penalized_hd95_pixels")},
                      "undefined_hd95": sum(row["hd95_pixels"] is None for row in scores)}))


if __name__ == "__main__":
    main()
