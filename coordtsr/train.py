"""Train CoordTSR on manifest-defined training and validation partitions."""
from argparse import ArgumentParser
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoints import load_pretrained_encoder
from .data import ManifestDataset, prepare_tokens, read_manifest
from .model import CoordTSR


def parameter_groups(model):
    by_group = {"visual": [], "spline": [], "text": []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        group = ("text" if name.startswith(("coarse.", "middle.")) else
                 "spline" if ("spline_" in name or name.endswith("base_weight"))
                 else "visual")
        by_group[group].append(parameter)
    return [
        {"params": by_group[key], "lr": rate, "weight_decay": decay}
        for key, rate, decay in (("visual", 0.0001, 0.0001), ("spline", 0.001, 0.0001),
                                 ("text", 0.0003, 0.0))
        if by_group[key]
    ]


def save_latest(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


@torch.inference_mode()
def validation_score(model, loader, device):
    dice = []
    for x, target, t, v, _ in loader:
        prob = model(x.to(device), t.to(device), v.to(device))["logits"].sigmoid().cpu().numpy()
        for a, b in zip(prob, target.numpy()):
            prediction = a >= 0.5
            truth = b > 0.5
            n = int(prediction.sum() + truth.sum())
            dice.append(2 * int((prediction & truth).sum()) / n if n else 1.0)
    return float(np.mean(dice))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path, help="New run directory")
    p.add_argument("--mode", choices=("case", "uniform", "visual"), default="case")
    p.add_argument("--prompt")
    p.add_argument("--text-assets", type=Path)
    p.add_argument("--encoder-weights", type=Path)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        p.error("positive epochs and batch size are required")
    if args.output.exists():
        p.error("output already exists")
    if args.mode == "uniform" and not args.prompt:
        p.error("uniform training requires a nonempty --prompt")
    rows = read_manifest(args.manifest)
    parts = [[row for row in rows if row["split"] == split] for split in ("train", "val")]
    if not all(parts):
        p.error("the manifest must contain both train and val rows")
    if args.mode == "case" and any(not row["text"] for part in parts for row in part):
        p.error("case training requires nonempty descriptions")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.use_deterministic_algorithms(True, warn_only=True)

    texts = [args.prompt if args.mode == "uniform" else row["text"] for part in parts for row in part]
    tokens, valid = prepare_tokens(texts, args.text_assets, visual_only=args.mode == "visual")
    n = len(parts[0])
    train = ManifestDataset(parts[0], tokens[:n], valid[:n])
    val = ManifestDataset(parts[1], tokens[n:], valid[n:])
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val, batch_size=args.batch_size)
    model = CoordTSR(use_text=args.mode != "visual")
    if args.encoder_weights:
        load_pretrained_encoder(model, args.encoder_weights)
    model.to(args.device)
    optimizer = torch.optim.AdamW(parameter_groups(model))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-6)
    args.output.mkdir(parents=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y, t, v, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(x.to(args.device), t.to(args.device), v.to(args.device))
            loss, _ = model.objective(output, y.to(args.device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        score = validation_score(model, val_loader, args.device)
        if score > best:
            best = score
            save_latest({"model_state": model.state_dict(), "epoch": epoch, "validation_dice": score},
                        args.output / "best.pt")
        print(json.dumps({"epoch": epoch, "validation_dice": score}), flush=True)


if __name__ == "__main__":
    main()
