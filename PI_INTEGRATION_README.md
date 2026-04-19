# YOLOv8 + MobileFaceNet Integration

This integration has two script options.

Recommended for Raspberry Pi with limited storage:

- `pi_yolo_onnx_mobilefacenet.py`
- YOLOv8 `.onnx` model for face detection.
- MobileFaceNet `.onnx` model for crop validation/classification.
- Does not require `ultralytics`, `torch`, or `torchvision` on the Pi.

Older/heavier option:

- `pi_yolo_mobilefacenet.py`
- YOLOv8 `.pt` model via `ultralytics`.

The ONNX integration uses:

- YOLOv8 `.pt` model for face detection.
- `pi_export/mobilefacenet_classifier_pi.onnx` for MobileFaceNet crop validation/classification.
- `pi_export/metadata.json` for class names and preprocessing metadata.

Current MobileFaceNet classes:

```text
background
face
```

That means MobileFaceNet currently validates whether the YOLO crop looks like a face.
It does not identify a person by name unless you retrain MobileFaceNet with person identity folders.

## Install on Raspberry Pi for ONNX Runtime

```bash
python3 -m pip install -r requirements_pi_onnx_integration.txt
```

If your Pi does not have `pip`:

```bash
sudo apt update
sudo apt install python3-pip
```

## Run ONNX Pipeline on Image

Put your YOLOv8 ONNX weights somewhere on the Pi, for example:

```text
runs/detect/face_dataset_yolov8/weights/best.onnx
```

Then run:

```bash
python3 pi_yolo_onnx_mobilefacenet.py \
  --yolo-onnx runs/detect/face_dataset_yolov8/weights/best.onnx \
  --pi-export pi_export \
  --image test_images/test1.jpg \
  --output yolo_mobilefacenet_outputs/integrated_result.jpg
```

## Run ONNX Pipeline on Webcam

```bash
python3 pi_yolo_onnx_mobilefacenet.py \
  --yolo-onnx runs/detect/face_dataset_yolov8/weights/best.onnx \
  --pi-export pi_export \
  --camera 0
```

Press `q` to quit.

## Thresholds

- `--yolo-conf`: YOLO detection confidence. Default `0.35`.
- `--mf-threshold`: MobileFaceNet face probability threshold. Default `0.50`.
- `--margin`: crop expansion around YOLO bbox. Default `0.22`.

Example:

```bash
python3 pi_yolo_mobilefacenet.py \
  --yolo best.pt \
  --pi-export pi_export \
  --camera 0 \
  --yolo-conf 0.4 \
  --mf-threshold 0.6
```

## Files Expected

```text
pi_export/
  mobilefacenet_classifier_pi.onnx
  mobilefacenet_classifier_pi.onnx.data
  metadata.json
```

Optional:

```text
pi_export/mobilefacenet_embedding_pi.onnx
pi_export/mobilefacenet_embedding_pi.onnx.data
```

The embedding model is for facebank/cosine-similarity workflows and is not used by
`pi_yolo_mobilefacenet.py`.

Important: the ONNX export uses external data files. When copying to the Pi, copy
both `.onnx` and matching `.onnx.data` files.

## Identity Recognition Test

To test the integrated pipeline as:

```text
YOLO detects face -> MobileFaceNet embedding -> compare with facebank -> show name or Unknown
```

first build a facebank from the same cropped training folder used by MobileFaceNet:

```bash
python build_facebank_onnx.py \
  --embedding-onnx pi_export/mobilefacenet_embedding_pi.onnx \
  --facebank-dir face_id_cropped_clean/train \
  --output pi_export/facebank_identity.npz
```

Then test on an image:

```bash
python pi_yolo_facebank_onnx.py \
  --image test_images/test1.jpg \
  --output yolo_mobilefacenet_outputs/identity_result.jpg
```

Or test on camera with the default preset:

```bash
python pi_yolo_facebank_onnx.py \
  --camera 0
```

The default preset is based on the permissive camera settings, with small accuracy guards added:

```bash
--yolo-conf 0.35
--rec-threshold 0.38
--gap-threshold 0.03
--top-k 3
--score-mode centroid
--centroid-weight 0.70
--min-enroll-consistency 0.55
--smooth-window 7
--min-votes 2
--ignore-unknown-votes
--margin 0.22
--min-face-size 40
```

This preset matches the YOLO-cropped training dataset more closely. The larger
`--margin 0.22` is important because the MobileFaceNet model was trained from
`face_id_cropped_clean`, which was created with the same crop expansion.

So camera test can now be run simply with:

```bash
python pi_yolo_facebank_onnx.py \
  --camera 0
```

If using OpenCV headless, add:

```bash
  --no-display --save-video yolo_mobilefacenet_outputs/identity_camera.mp4
```

Important: this only becomes real person recognition if the embedding ONNX was
trained for identity recognition. If the embedding was trained only with
`face/background`, the script still runs but identity accuracy will be weak.

Recognition controls:

- `--rec-threshold`: minimum best identity cosine score. Increase this if
  unregistered people are incorrectly assigned names.
- `--gap-threshold`: minimum score gap between best and second-best identity.
  Increase this if names jump between similar people.
- `--top-k`: average the top K image scores per identity instead of trusting one
  lucky image.
- `--score-mode`: `hybrid` combines each person's centroid score with top-K
  image score. This usually reduces false names compared with `topk`.
- `--centroid-weight`: how much `hybrid` trusts the centroid score.
- `--min-enroll-consistency`: ignore enrolled images that are too different
  from other images of the same person.
- `--smooth-window` and `--min-votes`: temporal voting for camera mode to reduce
  name flicker.
- `--ignore-unknown-votes`: ignores uncertain frames during voting, which helps
  reduce constant Unknown flicker.
- `--count-unknown-votes`: stricter mode; use it if stale/wrong names persist.
- `--min-face-size`: ignore small/blurred detections that often cause unstable
  names.
