#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune YOLO on two datasets using an existing model.")
    p.add_argument("--dataset-a", default=".", help="Path to first dataset root.")
    p.add_argument("--dataset-b", default="../Swimming-Drowning 2.v1i.yolov8", help="Path to second dataset root.")
    p.add_argument("--data-out", default="data.combined.yaml", help="Combined YAML output path.")
    p.add_argument(
        "--model",
        default="runs/detect/runs/swim_drown_gpu_v1/weights/best.pt",
        help="Base model/weights to fine-tune from.",
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="auto", help="Device: auto, cpu, or GPU id like 0.")
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="swim_drown_finetune_combined")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--exist-ok", action="store_true")
    p.add_argument("--amp", action="store_true", help="Enable AMP.")
    return p.parse_args()


def load_dataset_meta(dataset_root: Path) -> dict:
    data_yaml = dataset_root / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing data.yaml: {data_yaml}")
    return yaml.safe_load(data_yaml.read_text())


def build_combined_yaml(dataset_a: Path, dataset_b: Path, output_yaml: Path) -> dict:
    a = load_dataset_meta(dataset_a)
    b = load_dataset_meta(dataset_b)

    if a.get("nc") != b.get("nc") or a.get("names") != b.get("names"):
        raise ValueError("Datasets have different class mappings. Align classes before combining.")

    combined = {
        "train": [
            str((dataset_a / "train" / "images").resolve()),
            str((dataset_b / "train" / "images").resolve()),
        ],
        "val": [
            str((dataset_a / "valid" / "images").resolve()),
            str((dataset_b / "valid" / "images").resolve()),
        ],
        "test": [
            str((dataset_a / "test" / "images").resolve()),
            str((dataset_b / "test" / "images").resolve()),
        ],
        "nc": a["nc"],
        "names": a["names"],
    }
    output_yaml.write_text(yaml.safe_dump(combined, sort_keys=False))
    return combined


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent

    dataset_a = (root / args.dataset_a).resolve()
    dataset_b = (root / args.dataset_b).resolve()
    data_out = (root / args.data_out).resolve()

    build_combined_yaml(dataset_a, dataset_b, data_out)

    if args.device == "auto":
        import torch

        device = "0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    model = YOLO(str((root / args.model).resolve()))
    model.train(
        data=str(data_out),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=args.project,
        name=args.name,
        workers=args.workers,
        exist_ok=args.exist_ok,
        amp=args.amp,
    )


if __name__ == "__main__":
    main()
