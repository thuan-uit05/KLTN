from __future__ import annotations

import argparse
from pathlib import Path
from time import time
from collections import deque, Counter

import numpy as np

from pi_yolo_onnx_mobilefacenet import YoloOnnxDetector, ensure_cv2, ensure_onnxruntime, expand_box


class EmbeddingOnnx:
    def __init__(self, model_path: Path, img_size: int = 112):
        ort = ensure_onnxruntime()
        self.img_size = img_size
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        cv2 = ensure_cv2()
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        crop_rgb = cv2.resize(crop_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        x = crop_rgb.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        x = np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)
        emb = self.session.run([self.output_name], {self.input_name: x})[0][0].astype(np.float32)
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        return emb


class Facebank:
    def __init__(self, path: Path, min_enroll_consistency: float = 0.55, min_images_per_identity: int = 3):
        data = np.load(path, allow_pickle=True)
        self.names = data["names"].astype(str)
        self.embeddings = data["embeddings"].astype(np.float32)
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-8
        self.embeddings = self.embeddings / norms

        keep_indices = []
        removed = 0
        for name in sorted(set(self.names)):
            idx = np.where(self.names == name)[0]
            person_embs = self.embeddings[idx]
            centroid = person_embs.mean(axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
            sims = person_embs @ centroid
            keep = idx[sims >= min_enroll_consistency]
            if len(keep) < min_images_per_identity:
                best_local = np.argsort(sims)[::-1][: min(min_images_per_identity, len(idx))]
                keep = idx[best_local]
            removed += len(idx) - len(keep)
            keep_indices.extend(keep.tolist())

        if keep_indices:
            keep_indices = sorted(keep_indices)
            self.names = self.names[keep_indices]
            self.embeddings = self.embeddings[keep_indices]
        self.removed_embeddings = removed

        self.people = sorted(set(self.names))
        self.person_indices = {name: np.where(self.names == name)[0] for name in self.people}
        centroids = []
        for name in self.people:
            person_embs = self.embeddings[self.person_indices[name]]
            centroid = person_embs.mean(axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
            centroids.append(centroid)
        self.centroids = np.stack(centroids, axis=0).astype(np.float32)

    def search(
        self,
        query: np.ndarray,
        top_k: int = 3,
        score_mode: str = "hybrid",
        centroid_weight: float = 0.70,
    ) -> tuple[str, float, str, float, float, list[tuple[str, float]]]:
        sims = self.embeddings @ query.astype(np.float32)
        centroid_sims = self.centroids @ query.astype(np.float32)
        person_scores = {}
        for person_idx, name in enumerate(self.people):
            vals = np.sort(sims[self.person_indices[name]])[::-1]
            k = min(top_k, len(vals))
            top_score = float(vals[:k].mean())
            centroid_score = float(centroid_sims[person_idx])
            if score_mode == "topk":
                score = top_score
            elif score_mode == "centroid":
                score = centroid_score
            else:
                score = centroid_weight * centroid_score + (1.0 - centroid_weight) * top_score
            person_scores[name] = float(score)

        ranked = sorted(person_scores.items(), key=lambda item: item[1], reverse=True)
        best_name, best_score = ranked[0]
        second_name, second_score = ranked[1] if len(ranked) > 1 else ("", -1.0)
        gap = best_score - second_score
        return best_name, best_score, second_name, second_score, gap, ranked[:5]


class TemporalSmoother:
    def __init__(self, window: int, min_votes: int, ignore_unknown: bool = True):
        self.window = max(1, window)
        self.min_votes = max(1, min_votes)
        self.ignore_unknown = ignore_unknown
        self.labels = deque(maxlen=self.window)

    def update(self, label: str) -> str:
        self.labels.append(label)
        labels = [x for x in self.labels if x != "Unknown"] if self.ignore_unknown else list(self.labels)
        if not labels:
            return "Unknown"
        counts = Counter(labels)
        best_label, votes = counts.most_common(1)[0]
        if votes < self.min_votes:
            return "Unknown"
        return best_label


def run_frame(frame, yolo: YoloOnnxDetector, embedder: EmbeddingOnnx, facebank: Facebank, args, smoother=None):
    cv2 = ensure_cv2()
    h, w = frame.shape[:2]
    boxes, det_scores = yolo.detect(frame, args.yolo_conf, args.iou)
    vis = frame.copy()

    for box, det_score in zip(boxes, det_scores):
        x1, y1, x2, y2 = expand_box(box, w, h, args.margin)
        if min(x2 - x1, y2 - y1) < args.min_face_size:
            continue
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        emb = embedder.embed(crop)
        best_name, best_score, second_name, second_score, gap, _ = facebank.search(
            emb,
            top_k=args.top_k,
            score_mode=args.score_mode,
            centroid_weight=args.centroid_weight,
        )
        raw_name = best_name if best_score >= args.rec_threshold and gap >= args.gap_threshold else "Unknown"
        pred_name = raw_name
        if smoother is not None:
            pred_name = smoother.update(pred_name)
        color = (0, 255, 0) if pred_name != "Unknown" else (0, 0, 255)
        shown_name = pred_name
        if pred_name == "Unknown" and args.show_candidate:
            shown_name = f"Unknown({best_name})"
        text = f"{shown_name} | Y {det_score:.2f} | R {best_score:.2f} | G {gap:.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return vis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO ONNX + MobileFaceNet embedding facebank recognition.")
    parser.add_argument("--yolo-onnx", type=Path, default=Path("runs/detect/face_dataset_yolov8/weights/best.onnx"))
    parser.add_argument("--embedding-onnx", type=Path, default=Path("pi_export/mobilefacenet_embedding_pi.onnx"))
    parser.add_argument("--facebank", type=Path, default=Path("pi_export/facebank_identity.npz"))
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("yolo_mobilefacenet_outputs/identity_result.jpg"))
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--yolo-conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--rec-threshold", type=float, default=0.38)
    parser.add_argument("--gap-threshold", type=float, default=0.03)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--score-mode", choices=["hybrid", "centroid", "topk"], default="centroid")
    parser.add_argument("--centroid-weight", type=float, default=0.70)
    parser.add_argument("--min-enroll-consistency", type=float, default=0.55)
    parser.add_argument("--min-images-per-identity", type=int, default=3)
    parser.add_argument("--smooth-window", type=int, default=7)
    parser.add_argument("--min-votes", type=int, default=2)
    parser.add_argument("--ignore-unknown-votes", action="store_true", default=True)
    parser.add_argument("--count-unknown-votes", action="store_false", dest="ignore_unknown_votes")
    parser.add_argument("--show-candidate", action="store_true")
    parser.add_argument("--margin", type=float, default=0.22)
    parser.add_argument("--min-face-size", type=int, default=40)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--save-video", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.yolo_onnx.exists():
        raise FileNotFoundError(f"YOLO ONNX not found: {args.yolo_onnx}")
    if not args.embedding_onnx.exists():
        raise FileNotFoundError(f"Embedding ONNX not found: {args.embedding_onnx}")
    if not args.facebank.exists():
        raise FileNotFoundError(
            f"Facebank not found: {args.facebank}\n"
            "Build it first: python build_facebank_onnx.py --facebank-dir facebank_data"
        )
    if args.image is None and args.camera is None:
        raise ValueError("Pass --image image.jpg or --camera 0")

    cv2 = ensure_cv2()
    yolo = YoloOnnxDetector(args.yolo_onnx, imgsz=args.imgsz)
    embedder = EmbeddingOnnx(args.embedding_onnx)
    facebank = Facebank(
        args.facebank,
        min_enroll_consistency=args.min_enroll_consistency,
        min_images_per_identity=args.min_images_per_identity,
    )
    print(
        "Facebank identities:",
        len(set(facebank.names)),
        "embeddings:",
        len(facebank.names),
        "filtered:",
        facebank.removed_embeddings,
    )
    print(
        "Recognition gates:",
        f"rec_threshold={args.rec_threshold}",
        f"gap_threshold={args.gap_threshold}",
        f"top_k={args.top_k}",
        f"score_mode={args.score_mode}",
        f"centroid_weight={args.centroid_weight}",
        f"min_enroll_consistency={args.min_enroll_consistency}",
        f"smooth_window={args.smooth_window}",
        f"min_votes={args.min_votes}",
        f"ignore_unknown_votes={args.ignore_unknown_votes}",
        f"margin={args.margin}",
        f"min_face_size={args.min_face_size}",
    )
    smoother = TemporalSmoother(args.smooth_window, args.min_votes, ignore_unknown=args.ignore_unknown_votes)

    if args.image is not None:
        img = cv2.imread(str(args.image))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        vis = run_frame(img, yolo, embedder, facebank, args, smoother=None)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.output), vis)
        print("Saved:", args.output)
        return

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera: {args.camera}")

    writer = None
    if args.save_video is not None:
        args.save_video.parent.mkdir(parents=True, exist_ok=True)
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 10.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        writer = cv2.VideoWriter(str(args.save_video), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (width, height))

    display = not args.no_display
    prev = time()
    frame_idx = 0
    print("Press q to quit if display is enabled.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        vis = run_frame(frame, yolo, embedder, facebank, args, smoother=smoother)
        now = time()
        fps = 1.0 / max(1e-6, now - prev)
        prev = now
        cv2.putText(vis, f"FPS {fps:.1f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        if writer is not None:
            writer.write(vis)
        if display:
            try:
                cv2.imshow("YOLO + MobileFaceNet Identity", vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            except cv2.error as exc:
                print("imshow unavailable; switching to no-display.", exc)
                display = False
        if args.max_frames and frame_idx >= args.max_frames:
            break

    cap.release()
    if writer is not None:
        writer.release()
        print("Saved video:", args.save_video)
    if display:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
