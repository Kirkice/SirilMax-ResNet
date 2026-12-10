import argparse
import json
from pathlib import Path

import torch

from .data import prepare_pair
from .images import PREPROCESSING, preprocess, read_linear, write_finished
from .model import ARCHITECTURE, check_tile, load_model, predict_tiled
from .stack import stack_rgb
from .training import get_device, train


def _stack(args) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stack_rgb(args.lights, args.calibration, args.output, args.bin)


def _prepare(args) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)
    prepare_pair(args.source, args.target, args.output, args.field, args.align, args.max_side)


def _infer(args) -> None:
    device = get_device(args.device)
    model = load_model(args.checkpoint, device)
    inputs, valid = preprocess(read_linear(args.source))
    result = predict_tiled(model, inputs, device, args.tile, args.halo)
    result[~valid] = 0
    write_finished(args.output, result)
    if args.baseline:
        write_finished(args.baseline, inputs[..., 3:])


def _export(args) -> None:
    check_tile(args.tile, args.halo)
    if args.output.suffix.lower() != ".onnx":
        raise ValueError("ONNX output path must end in .onnx")
    import onnx
    device = torch.device("cpu")
    model = load_model(args.checkpoint, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (torch.zeros((1, 6, args.tile, args.tile)),), str(args.output), input_names=["image"],
                      output_names=["enhanced"], opset_version=17, dynamo=False)
    onnx.checker.check_model(str(args.output))
    meta = {"architecture": ARCHITECTURE, "preprocessing": PREPROCESSING, "layout": "NCHW float32",
            "input": {"name": "image", "shape": [1, 6, args.tile, args.tile], "channels": ["log_R", "log_G", "log_B", "sRGB_R", "sRGB_G", "sRGB_B"]},
            "output": {"name": "enhanced", "shape": [1, 3, args.tile, args.tile], "space": "sRGB", "range": [0, 1]},
            "tiling": {"tile": args.tile, "halo": args.halo, "core_stride": args.tile - 2 * args.halo, "image_border_padding": "edge"}}
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _tile_flags(parser) -> None:
    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--halo", type=int, default=96)


def main() -> None:
    cli = argparse.ArgumentParser(prog="sirlimax", description="Paired residual U-Net for deep-sky post-processing")
    cmds = cli.add_subparsers(dest="command", required=True)

    stack = cmds.add_parser("stack-rgb", help="make a linear RGB FITS from mono RGB lights and matching master calibration ZIPs")
    stack.add_argument("--lights", type=Path, required=True)
    stack.add_argument("--calibration", type=Path, required=True)
    stack.add_argument("--output", type=Path, required=True)
    stack.add_argument("--bin", type=int, default=1, help="downsample calibrated subframes by an integer factor before registration")
    stack.set_defaults(run_command=_stack)

    prep = cmds.add_parser("prepare", help="prepare a linear FITS and its finished sRGB target as one training pair")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--target", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--field", required=True, help="same sky field must have the same ID even across different nights and instruments")
    prep.add_argument("--align", action="store_true", help="match stars and warp the linear source into the target pixel grid")
    prep.add_argument("--max-side", type=int, help="optionally downsample the target grid to this longest side")
    prep.set_defaults(run_command=_prepare)

    fit = cmds.add_parser("train", help="train on prepared pairs and compare to the fixed baseline on held-out fields")
    fit.add_argument("--train", nargs="+", type=Path, required=True, metavar="PAIR")
    split = fit.add_mutually_exclusive_group(required=True)
    split.add_argument("--val", nargs="+", type=Path, metavar="PAIR")
    split.add_argument("--train-only", action="store_true", help="explicitly run without validation; produces last.pt only")
    fit.add_argument("--run", type=Path, required=True, help="new directory for weights and metrics")
    fit.add_argument("--epochs", type=int, default=30)
    fit.add_argument("--steps", type=int, default=100, help="batches per epoch")
    fit.add_argument("--batch", type=int, default=4)
    fit.add_argument("--patch", type=int, default=256)
    fit.add_argument("--val-patches", type=int, default=16, help="maximum deterministic evaluation crops per field")
    fit.add_argument("--width", type=int, default=32, help="base number of U-Net channels")
    fit.add_argument("--seed", type=int, default=44)
    fit.add_argument("--lr", type=float, default=3e-4)
    fit.add_argument("--device", default="auto")
    fit.set_defaults(run_command=train)

    infer = cmds.add_parser("infer", help="enhance a linear FITS and save lossless 16-bit sRGB")
    infer.add_argument("--source", type=Path, required=True)
    infer.add_argument("--checkpoint", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--baseline", type=Path, help="also save the deterministic tone-mapped baseline")
    infer.add_argument("--device", default="auto")
    _tile_flags(infer)
    infer.set_defaults(run_command=_infer)

    export = cmds.add_parser("export-onnx", help="export fixed-size tiles for a downstream inference runtime")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    _tile_flags(export)
    export.set_defaults(run_command=_export)

    args = cli.parse_args()
    try:
        args.run_command(args)
    except (ValueError, OSError, KeyError) as exc:
        cli.exit(2, f"{cli.prog}: {exc}\n")
