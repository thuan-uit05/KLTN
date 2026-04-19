from __future__ import annotations

import argparse
from pathlib import Path

from pi_yolo_onnx_mobilefacenet import YoloOnnxDetector, ensure_cv2, expand_box


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture face crops from camera into facebank_data/<name>.")
    parser.add_argument("--name", required=True, help="Identity name, for example Thith.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--yolo-onnx", type=Path, default=Path("runs/detect/face_dataset_yolov8/weights/best.onnx"))
    parser.add_argument("--output-root", type=Path, default=Path("facebank_data"))
    parser.add_argument("--num-images", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--yolo-conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--save-every", type=int, default=5, help="Save one crop every N camera frames.")
    parser.add_argument("--no-display", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.yolo_onnx.exists():
        raise FileNotFoundError(f"YOLO ONNX not found: {args.yolo_onnx}")

    cv2 = ensure_cv2()
    yolo = YoloOnnxDetector(args.yolo_onnx, imgsz=args.imgsz)

    person_dir = args.output_root / args.name
    person_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera: {args.camera}")

    frame_idx = 0
    saved = 0
    print(f"Saving crops to: {person_dir}")
    print("Move your head slightly: front, left, right, up, down. Press q to stop.")

    while saved < args.num_images:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        boxes, scores = yolo.detect(frame, args.yolo_conf, args.iou)
        vis = frame.copy()
        if len(boxes):
            # Keep the largest detection; enrollment should have one face in view.
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            idx = int(areas.argmax())
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = expand_box(boxes[idx], w, h, args.margin)
            crop = frame[y1:y2, x1:x2]
            if crop.size and frame_idx % max(1, args.save_every) == 0:
                out_path = person_dir / f"{args.name}_{saved:04d}.jpg"
                cv2.imwrite(str(out_path), crop)
                saved += 1
                print(f"saved {saved}/{args.num_images}: {out_path}")

            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                vis,
                f"{args.name} enroll {saved}/{args.num_images}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )

        if not args.no_display:
            try:
                cv2.imshow("Enroll face", vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            except cv2.error:
                print("imshow unavailable; continuing headless.")
                args.no_display = True

    cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()
    print(f"Done. Saved {saved} images in {person_dir}")


if __name__ == "__main__":
    main()
