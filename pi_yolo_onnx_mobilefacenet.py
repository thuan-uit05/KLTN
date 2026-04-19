from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import time

import numpy as np

cv2 = None
ort = None


def ensure_cv2():
    global cv2
    if cv2 is not None:
        return cv2
    try:
        import cv2 as cv2_module
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "opencv-python-headless is required. Install with: "
            "python -m pip install --no-cache-dir opencv-python-headless"
        ) from exc
    cv2 = cv2_module
    return cv2


def ensure_onnxruntime():
    global ort
    if ort is not None:
        return ort
    try:
        import onnxruntime as ort_module
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "onnxruntime is required. Install with: "
            "python -m pip install --no-cache-dir onnxruntime"
        ) from exc
    ort = ort_module
    return ort


def find_first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits.astype(np.float32)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        order = order[1:][iou <= iou_threshold]
    return keep


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    cv2_mod = ensure_cv2()
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2_mod.resize(img, (nw, nh), interpolation=cv2_mod.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas, scale, (left, top)


class YoloOnnxDetector:
    def __init__(self, model_path: Path, imgsz: int = 640):
        ort_mod = ensure_onnxruntime()
        self.model_path = Path(model_path)
        self.imgsz = imgsz
        self.session = ort_mod.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, img_bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        cv2_mod = ensure_cv2()
        boxed, scale, pad = letterbox(img_bgr, self.imgsz)
        rgb = cv2_mod.cvtColor(boxed, cv2_mod.COLOR_BGR2RGB)
        x = rgb.astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None, ...]
        return x, scale, pad

    def detect(self, img_bgr: np.ndarray, conf: float, iou: float) -> tuple[np.ndarray, np.ndarray]:
        x, scale, (pad_x, pad_y) = self.preprocess(img_bgr)
        out = self.session.run([self.output_name], {self.input_name: x})[0]
        pred = np.squeeze(out)

        # Common YOLOv8 ONNX shape: (84, 8400) or (5, 8400) for one class.
        if pred.ndim == 2 and pred.shape[0] < pred.shape[1]:
            pred = pred.T

        if pred.shape[1] == 5:
            xywh = pred[:, :4]
            scores = pred[:, 4]
        else:
            xywh = pred[:, :4]
            class_scores = pred[:, 4:]
            scores = class_scores.max(axis=1)

        # Some exports output logits. If score range is outside [0, 1], sigmoid it.
        if scores.size and (scores.max() > 1.0 or scores.min() < 0.0):
            scores = sigmoid(scores)

        mask = scores >= conf
        xywh = xywh[mask]
        scores = scores[mask]
        if len(xywh) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

        cx, cy, bw, bh = xywh.T
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale

        h, w = img_bgr.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)

        keep = nms(boxes, scores, iou)
        return boxes[keep], scores[keep]


class MobileFaceNetOnnxClassifier:
    def __init__(self, model_path: Path, metadata_path: Path):
        ort_mod = ensure_onnxruntime()
        self.metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        self.img_size = int(self.metadata.get("img_size", 112))
        self.classes = list(self.metadata.get("classes", []))
        self.session = ort_mod.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        cv2_mod = ensure_cv2()
        crop_rgb = cv2_mod.cvtColor(crop_bgr, cv2_mod.COLOR_BGR2RGB)
        crop_rgb = cv2_mod.resize(crop_rgb, (self.img_size, self.img_size), interpolation=cv2_mod.INTER_LINEAR)
        x = crop_rgb.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        x = np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)
        logits = self.session.run([self.output_name], {self.input_name: x})[0]
        probs = softmax(logits)[0]
        idx = int(np.argmax(probs))
        label = self.classes[idx] if idx < len(self.classes) else str(idx)
        return label, float(probs[idx])


def expand_box(box: np.ndarray, w: int, h: int, margin: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box.astype(int).tolist()
    bw, bh = x2 - x1, y2 - y1
    mx, my = int(bw * margin), int(bh * margin)
    return max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)


def run_frame(frame: np.ndarray, yolo: YoloOnnxDetector, mf: MobileFaceNetOnnxClassifier, args) -> np.ndarray:
    cv2_mod = ensure_cv2()
    h, w = frame.shape[:2]
    boxes, det_scores = yolo.detect(frame, args.yolo_conf, args.iou)
    vis = frame.copy()
    for box, det_score in zip(boxes, det_scores):
        x1, y1, x2, y2 = expand_box(box, w, h, args.margin)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        label, score = mf.predict(crop)
        ok = label == "face" and score >= args.mf_threshold
        color = (0, 255, 0) if ok else (0, 0, 255)
        text = f"Y {det_score:.2f} | MF {label}:{score:.2f}"
        cv2_mod.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2_mod.putText(vis, text, (x1, max(20, y1 - 8)), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return vis


def parse_args() -> argparse.Namespace:
    default_yolo_onnx = find_first_existing(
        [
            Path("runs/detect/face_dataset_yolov8/weights/best.onnx"),
            Path("best.onnx"),
            Path("yolo_mobilefacenet_outputs/best.onnx"),
        ]
    )
    parser = argparse.ArgumentParser(description="YOLO ONNX + MobileFaceNet ONNX inference for Raspberry Pi.")
    parser.add_argument("--yolo-onnx", type=Path, default=default_yolo_onnx, help="Path to YOLOv8 ONNX model.")
    parser.add_argument("--pi-export", type=Path, default=Path("pi_export"))
    parser.add_argument("--mf-onnx", type=Path, default=None)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("yolo_mobilefacenet_outputs/integrated_result.jpg"))
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--yolo-conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--mf-threshold", type=float, default=0.50)
    parser.add_argument("--margin", type=float, default=0.10)
    parser.add_argument("--no-display", action="store_true", help="Do not call cv2.imshow; useful with opencv-python-headless.")
    parser.add_argument("--save-video", type=Path, default=None, help="Optional output video path for camera mode.")
    parser.add_argument("--snapshot-dir", type=Path, default=None, help="Optional directory to save processed frames.")
    parser.add_argument("--snapshot-every", type=int, default=30, help="Save one snapshot every N frames when --snapshot-dir is set.")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames; 0 means run until q/interrupt.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mf_onnx = args.mf_onnx or args.pi_export / "mobilefacenet_classifier_pi.onnx"
    metadata = args.metadata or args.pi_export / "metadata.json"

    if args.yolo_onnx is None or not args.yolo_onnx.exists():
        checked = [
            Path("runs/detect/face_dataset_yolov8/weights/best.onnx"),
            Path("best.onnx"),
            Path("yolo_mobilefacenet_outputs/best.onnx"),
        ]
        checked_text = "\n".join(f"- {p.resolve()} exists={p.exists()}" for p in checked)
        raise FileNotFoundError(f"YOLO ONNX not found. Checked:\n{checked_text}")
    if not mf_onnx.exists():
        raise FileNotFoundError(f"MobileFaceNet ONNX not found: {mf_onnx}")
    if not metadata.exists():
        raise FileNotFoundError(f"metadata.json not found: {metadata}")
    if args.image is None and args.camera is None:
        raise ValueError("Pass --image path.jpg or --camera 0")

    yolo = YoloOnnxDetector(args.yolo_onnx, imgsz=args.imgsz)
    mf = MobileFaceNetOnnxClassifier(mf_onnx, metadata)

    if args.image is not None:
        cv2_mod = ensure_cv2()
        img = cv2_mod.imread(str(args.image))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        vis = run_frame(img, yolo, mf, args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cv2_mod.imwrite(str(args.output), vis)
        print(f"Saved: {args.output}")
        return

    cv2_mod = ensure_cv2()
    cap = cv2_mod.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera: {args.camera}")
    prev = time()
    writer = None
    if args.save_video is not None:
        args.save_video.parent.mkdir(parents=True, exist_ok=True)
        fps_out = cap.get(cv2_mod.CAP_PROP_FPS)
        if not fps_out or fps_out <= 1:
            fps_out = 10.0
        width = int(cap.get(cv2_mod.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2_mod.CAP_PROP_FRAME_HEIGHT)) or 480
        fourcc = cv2_mod.VideoWriter_fourcc(*"mp4v")
        writer = cv2_mod.VideoWriter(str(args.save_video), fourcc, fps_out, (width, height))
        print(f"Saving video to: {args.save_video}")

    if args.snapshot_dir is not None:
        args.snapshot_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving snapshots to: {args.snapshot_dir}")

    display_enabled = not args.no_display
    frame_idx = 0
    print("Press q to quit if display is enabled. Press Ctrl+C to stop in headless mode.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        vis = run_frame(frame, yolo, mf, args)
        now = time()
        fps = 1.0 / max(1e-6, now - prev)
        prev = now
        cv2_mod.putText(vis, f"FPS {fps:.1f}", (10, 24), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if writer is not None:
            writer.write(vis)

        if args.snapshot_dir is not None and frame_idx % max(1, args.snapshot_every) == 0:
            cv2_mod.imwrite(str(args.snapshot_dir / f"frame_{frame_idx:06d}.jpg"), vis)

        if display_enabled:
            try:
                cv2_mod.imshow("YOLO ONNX + MobileFaceNet", vis)
                if (cv2_mod.waitKey(1) & 0xFF) == ord("q"):
                    break
            except cv2_mod.error as exc:
                print("cv2.imshow is not available. Switching to --no-display mode.")
                print("Original OpenCV error:", exc)
                display_enabled = False

        if args.max_frames and frame_idx >= args.max_frames:
            break
    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved video: {args.save_video}")
    if display_enabled:
        cv2_mod.destroyAllWindows()


if __name__ == "__main__":
    main()
