from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import time

import numpy as np

cv2 = None


def ensure_cv2():
    global cv2
    if cv2 is not None:
        return cv2
    try:
        import cv2 as cv2_module
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "opencv-python is required for image/camera IO. "
            "Install it with: python3 -m pip install opencv-python"
        ) from exc
    cv2 = cv2_module
    return cv2


def find_first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits.astype(np.float32)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class MobileFaceNetOnnxClassifier:
    def __init__(self, model_path: Path, metadata_path: Path):
        try:
            import onnxruntime as ort
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "onnxruntime is required for MobileFaceNet ONNX inference. "
                "Install it in the Pi environment with: python3 -m pip install onnxruntime"
            ) from exc

        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.img_size = int(self.metadata.get("img_size", 112))
        self.classes = list(self.metadata.get("classes", []))

        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        cv2_mod = ensure_cv2()
        crop_rgb = cv2_mod.cvtColor(crop_bgr, cv2_mod.COLOR_BGR2RGB)
        crop_rgb = cv2_mod.resize(crop_rgb, (self.img_size, self.img_size), interpolation=cv2_mod.INTER_LINEAR)
        x = crop_rgb.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        x = np.transpose(x, (2, 0, 1))[None, ...]
        return x.astype(np.float32)

    def predict(self, crop_bgr: np.ndarray) -> tuple[str, float, np.ndarray]:
        x = self.preprocess(crop_bgr)
        logits = self.session.run([self.output_name], {self.input_name: x})[0]
        probs = softmax(logits)[0]
        idx = int(np.argmax(probs))
        label = self.classes[idx] if idx < len(self.classes) else str(idx)
        return label, float(probs[idx]), probs


def expand_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int, margin: float) -> tuple[int, int, int, int]:
    bw = x2 - x1
    bh = y2 - y1
    mx = int(bw * margin)
    my = int(bh * margin)
    return (
        max(0, x1 - mx),
        max(0, y1 - my),
        min(w, x2 + mx),
        min(h, y2 + my),
    )


def load_yolo(yolo_path: Path):
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "ultralytics is required for YOLOv8 inference. "
            "Install it with: python3 -m pip install ultralytics"
        ) from exc

    return YOLO(str(yolo_path))


def run_frame(
    frame_bgr: np.ndarray,
    yolo_model,
    mf_model: MobileFaceNetOnnxClassifier,
    yolo_conf: float,
    mf_threshold: float,
    margin: float,
) -> np.ndarray:
    cv2_mod = ensure_cv2()
    h, w = frame_bgr.shape[:2]
    result = yolo_model.predict(source=frame_bgr, conf=yolo_conf, verbose=False)[0]
    vis = frame_bgr.copy()

    if result.boxes is None or len(result.boxes) == 0:
        return vis

    boxes = result.boxes.xyxy.cpu().numpy()
    det_scores = result.boxes.conf.cpu().numpy()

    for box, det_score in zip(boxes, det_scores):
        x1, y1, x2, y2 = box.astype(int).tolist()
        x1, y1, x2, y2 = expand_box(x1, y1, x2, y2, w, h, margin)
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        mf_label, mf_score, _ = mf_model.predict(crop)
        accepted = mf_label == "face" and mf_score >= mf_threshold

        color = (0, 255, 0) if accepted else (0, 0, 255)
        text = f"YOLO {det_score:.2f} | MF {mf_label}:{mf_score:.2f}"

        cv2_mod.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2_mod.putText(vis, text, (x1, max(20, y1 - 8)), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    return vis


def run_image(args, yolo_model, mf_model):
    cv2_mod = ensure_cv2()
    image = cv2_mod.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    vis = run_frame(image, yolo_model, mf_model, args.yolo_conf, args.mf_threshold, args.margin)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2_mod.imwrite(str(args.output), vis)
    print(f"Saved: {args.output}")


def run_webcam(args, yolo_model, mf_model):
    cv2_mod = ensure_cv2()
    cap = cv2_mod.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera: {args.camera}")

    prev = time()
    print("Press q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        vis = run_frame(frame, yolo_model, mf_model, args.yolo_conf, args.mf_threshold, args.margin)
        now = time()
        fps = 1.0 / max(1e-6, now - prev)
        prev = now
        cv2_mod.putText(vis, f"FPS {fps:.1f}", (10, 24), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2_mod.imshow("YOLOv8 + MobileFaceNet", vis)

        if (cv2_mod.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2_mod.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    default_yolo = find_first_existing(
        [
            Path("runs/detect/face_dataset_yolov8/weights/best.pt"),
            Path("yolo_mobilefacenet_outputs/best.pt"),
            Path("best.pt"),
        ]
    )
    default_pi_export = find_first_existing([Path("pi_export"), Path("mobilefacenet_project/runs/pi_export")])

    parser = argparse.ArgumentParser(description="Integrate YOLOv8 detector with MobileFaceNet classifier.")
    parser.add_argument("--yolo", type=Path, default=default_yolo, help="Path to YOLOv8 .pt weights.")
    parser.add_argument("--pi-export", type=Path, default=default_pi_export, help="Folder containing MobileFaceNet ONNX export.")
    parser.add_argument("--mf-onnx", type=Path, default=None, help="Path to mobilefacenet_classifier_pi.onnx.")
    parser.add_argument("--metadata", type=Path, default=None, help="Path to metadata.json.")
    parser.add_argument("--image", type=Path, default=None, help="Image path for single-image inference.")
    parser.add_argument("--output", type=Path, default=Path("yolo_mobilefacenet_outputs/integrated_result.jpg"))
    parser.add_argument("--camera", type=int, default=None, help="Camera id for webcam inference, for example 0.")
    parser.add_argument("--yolo-conf", type=float, default=0.35)
    parser.add_argument("--mf-threshold", type=float, default=0.50)
    parser.add_argument("--margin", type=float, default=0.10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.yolo is None or not args.yolo.exists():
        checked = [
            Path("runs/detect/face_dataset_yolov8/weights/best.pt"),
            Path("yolo_mobilefacenet_outputs/best.pt"),
            Path("best.pt"),
        ]
        checked_text = "\n".join(f"- {p.resolve()} exists={p.exists()}" for p in checked)
        raise FileNotFoundError(
            "YOLO weights not found. Pass --yolo /path/to/best.pt. "
            "Example: --yolo runs/detect/face_dataset_yolov8/weights/best.pt\n"
            "Checked default locations:\n"
            f"{checked_text}\n"
            "Copy your trained YOLOv8 best.pt into one of those paths, or train YOLO first."
        )

    pi_export = args.pi_export
    mf_onnx = args.mf_onnx or (pi_export / "mobilefacenet_classifier_pi.onnx" if pi_export else None)
    metadata = args.metadata or (pi_export / "metadata.json" if pi_export else None)

    if mf_onnx is None or not mf_onnx.exists():
        raise FileNotFoundError("MobileFaceNet ONNX not found. Pass --mf-onnx /path/to/mobilefacenet_classifier_pi.onnx")
    if metadata is None or not metadata.exists():
        raise FileNotFoundError("metadata.json not found. Pass --metadata /path/to/metadata.json")
    if args.image is None and args.camera is None:
        raise ValueError("Pass either --image path/to/image.jpg or --camera 0")

    print("YOLO:", args.yolo)
    print("MobileFaceNet ONNX:", mf_onnx)
    print("Metadata:", metadata)

    yolo_model = load_yolo(args.yolo)
    mf_model = MobileFaceNetOnnxClassifier(mf_onnx, metadata)

    if args.image is not None:
        run_image(args, yolo_model, mf_model)
    else:
        run_webcam(args, yolo_model, mf_model)


if __name__ == "__main__":
    main()
