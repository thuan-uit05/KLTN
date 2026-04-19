from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO face detector on ./dataset.")
    parser.add_argument("--data", default="dataset.yaml", help="YOLO dataset yaml path.")
    parser.add_argument("--model", default="yolov8n.pt", help="Base YOLO model or weights path.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="Examples: 0, cpu. Default lets YOLO choose.")
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="face_dataset_yolov8")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {data_path}")

    from ultralytics import YOLO

    model = YOLO(args.model)
    train_kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
        "patience": 20,
        "workers": 4,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device

    model.train(**train_kwargs)

    best = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"Best weights: {best.resolve()}")


if __name__ == "__main__":
    main()
