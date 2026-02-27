#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def make_local_data_yaml(source_yaml: Path, target_yaml: Path) -> Path:
    data = yaml.safe_load(source_yaml.read_text())
    data["train"] = "train/images"
    data["val"] = "valid/images"
    data["test"] = "test/images"
    target_yaml.write_text(yaml.safe_dump(data, sort_keys=False))
    return target_yaml


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train YOLOv8 on this dataset.")
    p.add_argument("--data", default="data.yaml", help="Input dataset YAML file.")
    p.add_argument("--local-data", default="data.local.yaml", help="Output dataset YAML with local paths.")
    p.add_argument("--model", default="yolov8n.yaml", help="Model config or weights.")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument(
        "--device",
        default="auto",
        help="Device: auto, cpu, or GPU id like 0.",
    )
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="swim_drown_gpu_v1")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--exist-ok", action="store_true")
    p.add_argument(
        "--amp",
        action="store_true",
        help="Enable mixed precision AMP. Leave off if internet/check downloads are unreliable.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent

    src_yaml = root / args.data
    out_yaml = root / args.local_data
    if not src_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {src_yaml}")

    train_yaml = make_local_data_yaml(src_yaml, out_yaml)

    if args.device == "auto":
        # Prefer GPU when available, otherwise run on CPU.
        import torch

        resolved_device = "0" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = args.device

    model = YOLO(args.model)
    model.train(
        data=str(train_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=resolved_device,
        amp=args.amp,
        project=args.project,
        name=args.name,
        workers=args.workers,
        exist_ok=args.exist_ok,
    )


if __name__ == "__main__":
    main()
