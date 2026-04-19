from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from pi_yolo_onnx_mobilefacenet import YoloOnnxDetector, ensure_cv2, expand_box, find_first_existing


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images(split_dir: Path):
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        for path in sorted(class_dir.rglob("*")):
            if path.suffix.lower() in IMAGE_EXTS:
                yield class_dir.name, path


def choose_face(boxes: np.ndarray, scores: np.ndarray, min_face_size: int) -> tuple[np.ndarray, float] | None:
    if len(boxes) == 0:
        return None
    candidates = []
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box
        w = float(x2 - x1)
        h = float(y2 - y1)
        if min(w, h) < min_face_size:
            continue
        area = w * h
        candidates.append((area, box, float(score)))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    _, box, score = candidates[0]
    return box, score


def parse_args() -> argparse.Namespace:
    default_yolo = find_first_existing(
        [
            Path("runs/detect/face_dataset_yolov8/weights/best.onnx"),
            Path("best.onnx"),
        ]
    )
    parser = argparse.ArgumentParser(description="Create cropped identity dataset for MobileFaceNet training.")
    parser.add_argument("--source", type=Path, default=Path("face_id_raw_clean"))
    parser.add_argument("--output", type=Path, default=Path("face_id_cropped_clean"))
    parser.add_argument("--yolo-onnx", type=Path, default=default_yolo)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--margin", type=float, default=0.22)
    parser.add_argument("--min-face-size", type=int, default=45)
    parser.add_argument("--out-size", type=int, default=112)
    parser.add_argument("--max-new", type=int, default=0, help="Stop after saving this many new crops. 0 means no limit.")
    parser.add_argument("--recreate", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.yolo_onnx is None or not args.yolo_onnx.exists():
        raise FileNotFoundError("YOLO ONNX not found. Pass --yolo-onnx path/to/best.onnx")
    if not (args.source / "train").exists() or not (args.source / "val").exists():
        raise FileNotFoundError(f"Expected {args.source}/train and {args.source}/val")

    cv2 = ensure_cv2()
    if args.recreate and args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    detector = YoloOnnxDetector(args.yolo_onnx, imgsz=args.imgsz)
    reject_rows = []
    counts: dict[str, dict[str, int]] = {
        "train": {"saved": 0, "skipped_existing": 0, "rejected": 0},
        "val": {"saved": 0, "skipped_existing": 0, "rejected": 0},
    }

    for split in ["train", "val"]:
        image_items = list(iter_images(args.source / split))
        total = len(image_items)
        print(f"Processing {split}: {total} images")
        for n, (class_name, img_path) in enumerate(image_items, 1):
            out_dir = args.output / split / class_name
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{img_path.stem}.jpg"
            if out_path.exists():
                counts[split]["skipped_existing"] += 1
                if n % 100 == 0 or n == total:
                    print(f"{split}: {n}/{total}", counts[split])
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                counts[split]["rejected"] += 1
                reject_rows.append([split, class_name, str(img_path), "unreadable", "", ""])
                if n % 100 == 0 or n == total:
                    print(f"{split}: {n}/{total}", counts[split])
                continue

            h, w = img.shape[:2]
            boxes, scores = detector.detect(img, args.conf, args.iou)
            chosen = choose_face(boxes, scores, args.min_face_size)
            if chosen is None:
                counts[split]["rejected"] += 1
                reject_rows.append([split, class_name, str(img_path), "no_valid_face", len(boxes), ""])
                if n % 100 == 0 or n == total:
                    print(f"{split}: {n}/{total}", counts[split])
                continue

            box, score = chosen
            x1, y1, x2, y2 = expand_box(box, w, h, args.margin)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                counts[split]["rejected"] += 1
                reject_rows.append([split, class_name, str(img_path), "empty_crop", len(boxes), score])
                if n % 100 == 0 or n == total:
                    print(f"{split}: {n}/{total}", counts[split])
                continue

            crop = cv2.resize(crop, (args.out_size, args.out_size), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out_path), crop)
            counts[split]["saved"] += 1
            if n % 100 == 0 or n == total:
                print(f"{split}: {n}/{total}", counts[split])
            if args.max_new and sum(v["saved"] for v in counts.values()) >= args.max_new:
                print("Reached --max-new limit:", args.max_new)
                print("Partial counts:", counts)
                return

    reject_path = args.output / "rejects.csv"
    with open(reject_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "class", "path", "reason", "detections", "score"])
        writer.writerows(reject_rows)

    print("Output:", args.output.resolve())
    print("Counts:", counts)
    print("Rejects:", reject_path.resolve(), "rows:", len(reject_rows))
    print("Next: set notebook dataset to face_id_cropped_clean and train again.")


if __name__ == "__main__":
    main()
