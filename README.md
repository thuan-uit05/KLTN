# YOLOv8 + MobileFaceNet Face Recognition System

This project implements a lightweight and efficient face detection and recognition pipeline using **YOLOv8** and **MobileFaceNet**. The system is highly optimized and includes ONNX runtime support, making it especially suitable for edge devices like the Raspberry Pi with limited computation storage.

## Key Features

- **Face Detection:** Uses YOLOv8 (both `.pt` and `.onnx` implementations available) to detect faces accurately.
- **Face Recognition & Classification:** Uses MobileFaceNet ONNX models to extract embeddings, classify face crops, and compare them against a Facebank for identity recognition.
- **Facebank Setup:** Built-in tools for face enrollment and setting up a Facebank dictionary (using cosine similarity workflows) to match and learn faces.
- **Edge-Optimized:** Includes heavily optimized `pi_...` scripts specifically targeted towards Raspberry Pi (no PyTorch or torchvision dependencies required if using pure ONNX integration).
- **Temporal Smoothing:** Employs temporal smoothing, hybrid score calculation, and candidate voting functions to reduce flickering and ensure stable identity tagging during live webcam feeds.

## Project Structure Overview

- `pi_yolo_onnx_mobilefacenet.py`: Run pure ONNX YOLO & MobileFaceNet pipeline (best for Pi).
- `pi_yolo_facebank_onnx.py`: Execute Facebank recognition workflow (Identity recognition via YOLO -> MobileFaceNet Embedding -> Facebank match).
- `pi_yolo_mobilefacenet.py`: Older PyTorch `ultralytics` based YOLO + ONNX MobileFaceNet implementation.
- `build_facebank_onnx.py`: Script to construct the `facebank_identity.npz` database from a processed dataset.
- `enroll_face_from_camera.py`: Captures new face images directly from the webcam to add to your dataset.
- `prepare_face_id_cropped_clean.py`: Preprocesses, cleans, and crops the raw face dataset used for training/enrollment.
- `PI_INTEGRATION_README.md`: Detailed Raspberry Pi deployment guide and advanced thresholding instructions.

## Prerequisites & Installation

For environments and desktops running full Torch, you may execute normal setups.
For edge devices like **Raspberry Pi** using the specific ONNX integration pipeline:

```bash
# Update pip and install the optimized requirements
sudo apt update
sudo apt install python3-pip
python3 -m pip install -r requirements_pi_onnx_integration.txt
```

*Note: Ensure both `.onnx` and its corresponding `.onnx.data` (if applicable) files are placed securely together when transferring models to the Pi.*

## Usage

### 1. Build the Facebank
Before running identity recognition, you must define the Facebank from a dataset of cropped faces:
```bash
python build_facebank_onnx.py \
  --embedding-onnx pi_export/mobilefacenet_embedding_pi.onnx \
  --facebank-dir face_id_cropped_clean/train \
  --output pi_export/facebank_identity.npz
```

### 2. Recognize from Image
```bash
python pi_yolo_facebank_onnx.py \
  --image test_images/test1.jpg \
  --output yolo_mobilefacenet_outputs/identity_result.jpg
```

### 3. Recognize from Webcam (Live)
Simply run the script querying the camera. The script is configured with permissive defaults tuned for typical YOLO crop outputs:
```bash
python pi_yolo_facebank_onnx.py --camera 0
```
*Press `q` to quit the display.*

*Headless operation (e.g. saving to video directly):*
```bash
python pi_yolo_facebank_onnx.py \
  --camera 0 \
  --no-display \
  --save-video yolo_mobilefacenet_outputs/identity_camera.mp4
```

## Configuration & Thresholds

When running the identity recognition, several flags can be passed to adjust precision:
- `--yolo-conf`: YOLO confidence threshold (Default: `0.35`).
- `--rec-threshold`: Minimum cosine score to register as an identity; helps weed out unregistered faces.
- `--gap-threshold`: Essential to enforce a minimum difference between the best and second-best matches, preventing identity flickering between similar-looking people.
- `--top-k`: Averages the top K scores per identity candidate for increased stability.

For more deep-dive arguments regarding score weighting or troubleshooting, see `PI_INTEGRATION_README.md`.