"""
benchmark_yolov8.py — Compare FP32 vs INT8 YOLOv8 inference on CPU
                        (designed for Raspberry Pi 5, ARM Cortex-A76)

Measures:
  - Model size on disk (MB)
  - Per-frame inference latency (mean, p50, p95) in ms
  - Throughput (FPS)
  - Detection consistency (do both models agree on same frames?)



On Raspberry Pi 5:
    Force single-thread to match real deployment:
    OMP_NUM_THREADS=4 python benchmark_yolov8.py
"""

import os
import time
import glob
import copy
import logging
import numpy as np
import cv2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("Benchmark")

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PT        = "yolov8.pt"           # original float32 model
ONNX_FP32       = "yolov8_fp32.onnx"   # exported FP32 ONNX
ONNX_INT8       = "yolov8_int8.onnx"   # quantized INT8 ONNX
IMG_DIR         = os.path.join("sim_images", "inbox")   # your test images
IMG_SIZE        = (640, 480)             # match make_test_images.py
N_WARMUP        = 3                      # warmup runs (excluded from timing)
N_BENCHMARK     = 20                     # timed runs per image (repeated)
CONF_THRESHOLD  = 0.45                   # match lift_safety.py


# ── Step 1: Export FP32 ONNX ─────────────────────────────────────────────────

def export_fp32_onnx():
    if os.path.exists(ONNX_FP32):
        log.info(f"FP32 ONNX already exists: {ONNX_FP32}")
        return

    log.info("Exporting FP32 ONNX from yolov8.pt ...")
    from ultralytics import YOLO
    model = YOLO(MODEL_PT)
    model.export(format="onnx", imgsz=640, opset=17, simplify=True)

    # Ultralytics exports to yolov8.onnx — rename to our naming
    if os.path.exists("yolov8.onnx"):
        os.rename("yolov8.onnx", ONNX_FP32)
    log.info(f"FP32 ONNX saved → {ONNX_FP32}")


# ── Step 2: Quantize to INT8 ─────────────────────────────────────────────────

def quantize_to_int8(calibration_images):
    """
    Static INT8 quantization using onnxruntime quantization tools.
    Requires calibration data — we use our test images for this.
    """
    if os.path.exists(ONNX_INT8):
        log.info(f"INT8 ONNX already exists: {ONNX_INT8}")
        return

    try:
        from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat
    except ImportError:
        log.warning("onnxruntime-tools not found — falling back to dynamic quantization")
        _dynamic_quantize()
        return

    log.info("Quantizing to INT8 (static) ...")

    class YOLOCalibrationReader(CalibrationDataReader):
        def __init__(self, images):
            self.images = images
            self.idx = 0

        def get_next(self):
            if self.idx >= len(self.images):
                return None
            img = self.images[self.idx]
            self.idx += 1
            # Preprocess: BGR→RGB, resize, normalize, add batch dim
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, (640, 640))
            img_float = img_resized.astype(np.float32) / 255.0
            img_chw = img_float.transpose(2, 0, 1)          # HWC → CHW
            img_batch = np.expand_dims(img_chw, axis=0)     # add batch
            return {"images": img_batch}

    reader = YOLOCalibrationReader(calibration_images)

    quantize_static(
        model_input=ONNX_FP32,
        model_output=ONNX_INT8,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        per_channel=False,
        weight_type=QuantType.QInt8,
    )
    log.info(f"INT8 ONNX saved → {ONNX_INT8}")


def _dynamic_quantize():
    """Fallback: dynamic quantization (weights only, no calibration needed)."""
    from onnxruntime.quantization import quantize_dynamic, QuantType
    log.info("Falling back to dynamic INT8 quantization (weight-only) ...")
    quantize_dynamic(
        model_input=ONNX_FP32,
        model_output=ONNX_INT8,
        weight_type=QuantType.QInt8,
    )
    log.info(f"Dynamic INT8 ONNX saved → {ONNX_INT8}")


# ── Step 3: ONNX Inference wrapper ───────────────────────────────────────────

class ONNXDetector:
    """
    Minimal ONNX Runtime inference wrapper.
    Replicates the same preprocessing YOLOv8 uses internally.
    """
    def __init__(self, model_path: str):
        import onnxruntime as ort
        log.info(f"Loading ONNX model: {model_path}")
        self.sess = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]   # XNNPACK used automatically on ARM
        )
        self.input_name = self.sess.get_inputs()[0].name
        log.info(f"  Input: {self.input_name} {self.sess.get_inputs()[0].shape}")

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """BGR frame → (1, 3, 640, 640) float32 tensor, normalized 0-1."""
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (640, 640))
        img = img.astype(np.float32) / 255.0
        img = img.transpose(2, 0, 1)          # HWC → CHW
        img = np.expand_dims(img, axis=0)     # add batch dim
        return img

    def infer(self, frame: np.ndarray):
        """Run inference, return raw output tensors."""
        inp = self.preprocess(frame)
        return self.sess.run(None, {self.input_name: inp})

    def count_detections(self, frame: np.ndarray, conf_thresh: float = CONF_THRESHOLD):
        """
        Returns (persons, animals) count — mirrors lift_safety.py logic.
        YOLOv8 ONNX output shape: (1, 84, 8400) — 84 = 4 bbox + 80 classes
        """
        PERSON_CLASS = 0
        ANIMAL_CLASSES = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}

        outputs = self.infer(frame)
        preds = outputs[0][0]          # (84, 8400)
        preds = preds.T                # (8400, 84)

        persons = animals = 0
        for det in preds:
            scores = det[4:]           # class scores
            cls = int(np.argmax(scores))
            conf = float(scores[cls])
            if conf < conf_thresh:
                continue
            if cls == PERSON_CLASS:
                persons += 1
            elif cls in ANIMAL_CLASSES:
                animals += 1

        return persons, animals


# ── Step 4: Benchmark ─────────────────────────────────────────────────────────

def benchmark_model(detector: ONNXDetector, frames: list, label: str) -> dict:
    """
    Run N_WARMUP warmup passes then N_BENCHMARK * len(frames) timed passes.
    Returns latency stats and FPS.
    """
    latencies = []

    log.info(f"Warming up {label} ({N_WARMUP} passes) ...")
    for _ in range(N_WARMUP):
        for frame in frames:
            detector.infer(frame)

    log.info(f"Benchmarking {label} ({N_BENCHMARK} passes × {len(frames)} images) ...")
    for _ in range(N_BENCHMARK):
        for frame in frames:
            t0 = time.perf_counter()
            detector.infer(frame)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)   # ms

    latencies = np.array(latencies)
    mean_ms   = float(np.mean(latencies))
    std_ms    = float(np.std(latencies))
    p50_ms    = float(np.percentile(latencies, 50))
    p95_ms    = float(np.percentile(latencies, 95))
    fps       = 1000.0 / mean_ms

    print(f"\n{'─'*50}")
    print(f"  {label}")
    print(f"{'─'*50}")
    print(f"  Samples timed     : {len(latencies)}")
    print(f"  Mean latency      : {mean_ms:.2f} ms  (±{std_ms:.2f})")
    print(f"  p50  latency      : {p50_ms:.2f} ms")
    print(f"  p95  latency      : {p95_ms:.2f} ms")
    print(f"  Throughput        : {fps:.2f} FPS")

    return {
        "label": label,
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "fps": fps,
    }


def get_model_size_mb(path: str) -> float:
    return os.path.getsize(path) / (1024 * 1024)


# ── Step 5: Detection consistency check ──────────────────────────────────────

def check_consistency(fp32_det: ONNXDetector, int8_det: ONNXDetector, frames: list):
    """
    Verify INT8 model produces same detections as FP32 on test images.
    Important for safety-critical system like lift safety.
    """
    print(f"\n{'─'*50}")
    print("  Detection Consistency Check")
    print(f"{'─'*50}")

    mismatches = 0
    for i, frame in enumerate(frames):
        p_fp32, a_fp32 = fp32_det.count_detections(frame)
        p_int8, a_int8 = int8_det.count_detections(frame)
        match = "✓" if (p_fp32 == p_int8 and a_fp32 == a_int8) else "✗"
        if match == "✗":
            mismatches += 1
        print(f"  Frame {i+1:02d}: FP32=(persons={p_fp32}, animals={a_fp32})  "
              f"INT8=(persons={p_int8}, animals={a_int8})  {match}")

    print(f"\n  Mismatches: {mismatches}/{len(frames)}")
    if mismatches == 0:
        print("  → INT8 model is detection-equivalent to FP32 on test set.")
    else:
        print("  → Some mismatches detected — review confidence threshold.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # ── Load test images ─────────────────────────────────────────────────────
    img_paths = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")) +
                       glob.glob(os.path.join(IMG_DIR, "*.jpg")))

    if not img_paths:
        log.warning(f"No images found in {IMG_DIR}")
        log.warning("Run: python make_test_images.py first")
        return

    frames = [cv2.imread(p) for p in img_paths]
    frames = [f for f in frames if f is not None]
    log.info(f"Loaded {len(frames)} test images from {IMG_DIR}")

    # ── Export + quantize ────────────────────────────────────────────────────
    export_fp32_onnx()
    quantize_to_int8(frames)

    # ── Model sizes ──────────────────────────────────────────────────────────
    size_pt    = get_model_size_mb(MODEL_PT)
    size_fp32  = get_model_size_mb(ONNX_FP32)
    size_int8  = get_model_size_mb(ONNX_INT8)

    print(f"\n{'='*50}")
    print("  MODEL SIZES")
    print(f"{'='*50}")
    print(f"  yolov8.pt  (original)  : {size_pt:.2f} MB")
    print(f"  FP32 ONNX               : {size_fp32:.2f} MB")
    print(f"  INT8 ONNX               : {size_int8:.2f} MB")
    print(f"  Size reduction          : {(1 - size_int8/size_fp32)*100:.1f}%  "
          f"({size_fp32:.2f} MB → {size_int8:.2f} MB)")

    # ── Load ONNX models ─────────────────────────────────────────────────────
    fp32_detector = ONNXDetector(ONNX_FP32)
    int8_detector = ONNXDetector(ONNX_INT8)

    # ── Benchmark ────────────────────────────────────────────────────────────
    result_fp32 = benchmark_model(fp32_detector, frames, "FP32 ONNX (baseline)")
    result_int8 = benchmark_model(int8_detector, frames, "INT8 ONNX (quantized)")

    # ── Detection consistency ─────────────────────────────────────────────────
    check_consistency(fp32_detector, int8_detector, frames)

    # ── Final summary ────────────────────────────────────────────────────────
    latency_reduction = (1 - result_int8["mean_ms"] / result_fp32["mean_ms"]) * 100
    fps_gain          = result_int8["fps"] - result_fp32["fps"]
    speedup           = result_fp32["mean_ms"] / result_int8["mean_ms"]

    print(f"\n{'='*50}")
    print("  SUMMARY")
    print(f"{'='*50}")
    print(f"  {'Metric':<30} {'FP32':>8} {'INT8':>8}")
    print(f"  {'─'*48}")
    print(f"  {'Model size (MB)':<30} {size_fp32:>8.2f} {size_int8:>8.2f}")
    print(f"  {'Mean latency (ms)':<30} {result_fp32['mean_ms']:>8.2f} {result_int8['mean_ms']:>8.2f}")
    print(f"  {'p50 latency (ms)':<30} {result_fp32['p50_ms']:>8.2f} {result_int8['p50_ms']:>8.2f}")
    print(f"  {'p95 latency (ms)':<30} {result_fp32['p95_ms']:>8.2f} {result_int8['p95_ms']:>8.2f}")
    print(f"  {'Throughput (FPS)':<30} {result_fp32['fps']:>8.2f} {result_int8['fps']:>8.2f}")
    print(f"  {'─'*48}")
    print(f"  Size reduction    : {(1 - size_int8/size_fp32)*100:.1f}%  "
          f"({size_fp32:.2f} MB → {size_int8:.2f} MB)")
    print(f"  Latency reduction : {latency_reduction:.1f}%  "
          f"({result_fp32['mean_ms']:.1f} ms → {result_int8['mean_ms']:.1f} ms)")
    print(f"  Speedup           : {speedup:.2f}x")
    print(f"  FPS gain          : +{fps_gain:.2f} FPS  "
          f"({result_fp32['fps']:.1f} → {result_int8['fps']:.1f})")
    print(f"{'='*50}")
    print("\n  Copy these numbers into your resume bullets.")
    print("  Run on Raspberry Pi 5 for accurate edge deployment metrics.")


if __name__ == "__main__":
    main()
