import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import Pair, Patches
from .images import PREPROCESSING
from .model import ARCHITECTURE, ResidualUNet


def get_device(value: str) -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if value == "auto" else torch.device(value)


def _metric(pred, target, valid):
    return ((pred - target).abs() * valid).sum()


def train(args) -> None:
    if args.patch % 8 or min(args.epochs, args.steps, args.batch, args.width, args.patch, args.val_patches) < 1:
        raise ValueError("training sizes must be positive and --patch must be divisible by 8")
    train_dirs = [p.resolve() for p in args.train]
    val_dirs = [p.resolve() for p in (args.val or [])]
    if set(train_dirs) & set(val_dirs):
        raise ValueError("the same prepared pair cannot be in both train and validation")
    fit = [Pair(p, args.patch, True) for p in train_dirs]
    holdout = [Pair(p, args.patch, False) for p in val_dirs]
    overlap = {p.field for p in fit} & {p.field for p in holdout}
    if overlap:
        raise ValueError(f"sky-field leakage between train and validation: {', '.join(sorted(overlap))}")
    device = get_device(args.device)
    torch.manual_seed(args.seed)
    model = ResidualUNet(args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    training = Patches(fit, args.patch, args.steps * args.batch, args.seed, True)
    train_loader = DataLoader(training, batch_size=args.batch)
    val_loader = DataLoader(Patches(holdout, args.patch, args.val_patches, args.seed, False), batch_size=args.batch) if holdout else ()
    args.run.mkdir(parents=True)
    best = float("inf")
    with (args.run / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
        for epoch in range(args.epochs):
            training.epoch = epoch
            model.train()
            accumulated = count = 0.0
            for inputs, target, valid in train_loader:
                inputs, target, valid = inputs.to(device), target.to(device), valid.to(device)
                pixels = valid.sum() * 3
                optimizer.zero_grad(set_to_none=True)
                error = _metric(model(inputs), target, valid)
                (error / pixels).backward()
                optimizer.step()
                accumulated += float(error.detach())
                count += int(pixels)
            record = {"epoch": epoch + 1, "train_mae": accumulated / count}
            if holdout:
                model.eval()
                with torch.inference_mode():
                    error = baseline = count = 0
                    for inputs, target, valid in val_loader:
                        inputs, target, valid = inputs.to(device), target.to(device), valid.to(device)
                        error += float(_metric(model(inputs).clamp(0, 1), target, valid))
                        baseline += float(_metric(inputs[:, 3:6], target, valid))
                        count += int(valid.sum()) * 3
                record.update(val_mae=error / count, baseline_val_mae=baseline / count)
            msg = json.dumps(record, allow_nan=False)
            print(msg, flush=True)
            metrics.write(msg + "\n")
            metrics.flush()
            checkpoint = {"architecture": ARCHITECTURE, "preprocessing": PREPROCESSING, "width": args.width,
                          "epoch": epoch + 1, "weights": model.state_dict(), "metrics": record}
            torch.save(checkpoint, args.run / "last.pt")
            if holdout and record["val_mae"] < best:
                best = record["val_mae"]
                torch.save(checkpoint, args.run / "best.pt")
