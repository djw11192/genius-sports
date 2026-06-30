"""
One-time model export for the tracking perception layer.

Runs in an ISOLATED Python 3.12 environment (ultralytics needs PyTorch, which has no
reliable wheels on the 3.14 runtime venv). Invoke via the Makefile `models` target:

    uv run --python 3.12 --with "ultralytics>=8.3" python scripts/export_models.py

Exports two ONNX models into ./models/ which the 3.14 runtime then runs with onnxruntime:
  - yolo11m-pose.onnx : players + 17 COCO keypoints (medium = accuracy)
  - yolo11n.onnx      : general detector, used only for the ball (sports ball, COCO 32)
"""
from __future__ import annotations
import shutil
import sys
from pathlib import Path

MODELS_DIR = Path("models")

# (checkpoint, output filename, imgsz)
# Pose model at 960px: broadcast frames are 1280 wide, so 640 downscales players ~2x and
# tanks recall on distant/clustered players. 960 keeps them detectable. Ball model stays
# 640 (cheap; ball detection is coarse regardless).
EXPORTS = [
    ("yolo11m-pose.pt", "yolo11m-pose.onnx", 960),
    ("yolo11n.pt", "yolo11n.onnx", 640),
]


def main() -> int:
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics not available. Run via:\n"
              "  uv run --python 3.12 --with 'ultralytics>=8.3' python scripts/export_models.py",
              file=sys.stderr)
        return 1

    MODELS_DIR.mkdir(exist_ok=True)
    for ckpt, out_name, imgsz in EXPORTS:
        target = MODELS_DIR / out_name
        if target.exists():
            print(f"✓ {target} already exists, skipping")
            continue
        print(f"→ exporting {ckpt} → {target} (imgsz={imgsz}) …")
        model = YOLO(ckpt)  # downloads the .pt checkpoint on first use
        exported = model.export(format="onnx", imgsz=imgsz, opset=12, simplify=False)
        src = Path(exported)
        shutil.move(str(src), str(target))
        print(f"✓ wrote {target}")

    print("\n✓ Models ready in ./models/. The 3.14 runtime will load these via onnxruntime.")
    print("  Next: make track")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
