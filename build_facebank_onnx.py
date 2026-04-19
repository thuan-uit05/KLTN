from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

cv2 = None
ort = None


def ensure_cv2():
    global cv2
    if cv2 is not None:
        return cv2
    import cv2 as cv2_module

    cv2 = cv2_module
    return cv2


def ensure_onnxruntime():
    global ort
    if ort is not None:
        return ort
    import onnxruntime as ort_module

    ort = ort_module
    return ort


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


class EmbeddingModel:
    def __init__(self, model_path: Path, img_size: int = 112):
        ort_mod = ensure_onnxruntime()
        self.img_size = img_size
        self.session = ort_mod.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        cv2_mod = ensure_cv2()
        img_rgb = cv2_mod.cvtColor(img_bgr, cv2_mod.COLOR_BGR2RGB)
        img_rgb = cv2_mod.resize(img_rgb, (self.img_size, self.img_size), interpolation=cv2_mod.INTER_LINEAR)
        x = img_rgb.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        x = np.transpose(x, (2, 0, 1))[None, ...]
        return x.astype(np.float32)

    def embed(self, img_bgr: np.ndarray) -> np.ndarray:
        x = self.preprocess(img_bgr)
        emb = self.session.run([self.output_name], {self.input_name: x})[0][0].astype(np.float32)
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        return emb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build identity facebank from folders using MobileFaceNet ONNX embedding.")
    parser.add_argument("--embedding-onnx", type=Path, default=Path("pi_export/mobilefacenet_embedding_pi.onnx"))
    parser.add_argument("--facebank-dir", type=Path, default=Path("face_id_cropped_clean/train"))
    parser.add_argument("--output", type=Path, default=Path("pi_export/facebank_identity.npz"))
    parser.add_argument("--img-size", type=int, default=112)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.embedding_onnx.exists():
        raise FileNotFoundError(f"Embedding ONNX not found: {args.embedding_onnx}")
    if not args.facebank_dir.exists():
        raise FileNotFoundError(f"Facebank dir not found: {args.facebank_dir}")

    model = EmbeddingModel(args.embedding_onnx, img_size=args.img_size)
    cv2_mod = ensure_cv2()

    names: list[str] = []
    embeddings: list[np.ndarray] = []
    image_paths: list[str] = []

    for person_dir in sorted(args.facebank_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        person_name = person_dir.name
        paths = [p for p in sorted(person_dir.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        used = 0
        for img_path in paths:
            img = cv2_mod.imread(str(img_path))
            if img is None:
                print("Skip unreadable:", img_path)
                continue
            emb = model.embed(img)
            names.append(person_name)
            embeddings.append(emb)
            image_paths.append(str(img_path))
            used += 1
        print(f"{person_name}: {used} images")

    if not embeddings:
        raise RuntimeError("No embeddings were created.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        names=np.array(names, dtype=object),
        embeddings=np.stack(embeddings, axis=0).astype(np.float32),
        image_paths=np.array(image_paths, dtype=object),
    )
    print("Saved:", args.output)
    print("Embeddings:", len(embeddings))
    print("Identities:", len(set(names)))
    print(
        "Note: identity accuracy depends on the embedding model. "
        "If the ONNX model was trained only as face/background, recognition quality will be limited."
    )


if __name__ == "__main__":
    main()
