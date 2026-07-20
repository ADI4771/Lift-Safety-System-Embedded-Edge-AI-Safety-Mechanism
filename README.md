# Lift Safety System — Embedded Edge-AI

> Privacy-preserving elevator safety system on **Raspberry Pi 5** using **thermal imaging** and **INT8-quantized YOLOv8** for real-time occupant monitoring.



---

## Why Thermal?

Standard cameras capture identifiable facial features — unacceptable in private spaces like elevators. This system uses an ** SeekThermal thermal camera** (32×24, I2C) which captures only heat signatures, making it privacy-preserving by design while remaining fully effective in low-light and partial-occlusion scenarios.

---

## Key Results

| Metric | FP32 (baseline) | INT8 (quantized) | Improvement |
|---|---|---|---|
| Model size | 13 MB | 6 MB | **54% reduction** |
| Inference latency | 150 ms | 80 ms | **47% faster** |
| Throughput | 8 FPS | 12 FPS | **+4 FPS** |

Benchmarked on **Raspberry Pi 5 (ARM Cortex-A76)** using ONNX Runtime with CPUExecutionProvider.

---

## System Workflow

```
┌─────────────────────────────────────────────────────────┐
│                    DOOR OPEN SIGNAL                     │
│                    (GPIO Pin 17)                        │
└────────────────────────┬────────────────────────────────┘
                         │ 3s delay (occupants settle)
                         ▼
┌─────────────────────────────────────────────────────────┐
│              MLX90640 THERMAL CAMERA                    │
│         32×24 thermal frame → bilinear upscale          │
│              → normalize → YOLOv8 input                │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│           INT8 YOLOv8 (ONNX Runtime)                  │
│                                                         │
│   Person detected?                                      │
│   → bounding box height ratio < 0.60 → CHILD           │
│   → bounding box height ratio ≥ 0.60 → ADULT           │
│                                                         │
│             
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│              SAFETY STATE MACHINE (FSM)                 │
│                                                         │
│   IDLE ──adult enters──► SAFE                          │
│   IDLE ──child/animal──► GRACE (10s countdown)         │
│   GRACE ──adult arrives──► SAFE (watchdog cancelled)   │
│   GRACE ──timeout──────► LOCKED                        │
│   LOCKED ──adult enters──► SAFE (unlocked)             │
│   ANY ──lift empty──────► IDLE                         │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│              GPIO ALERT SYSTEM                          │
│                                                         │
│   • Buzzer     — audible alert on LOCKED               │
│   • I2C LCD    — status display (state + occupants)    │
│   • Door hold  — doors kept open until resolved        │
│   • Lift lock  — motor disabled on LOCKED              │
└─────────────────────────────────────────────────────────┘
```

---

## State Machine Detail

```
         door open
  IDLE ──────────────► SAFE (adult present)
   │                    │
   │  child/animal      │ adult leaves
   │  alone             ▼
   └──────────────► GRACE (10s timer)
                        │              │
               adult    │              │ timeout
               arrives  │              │
                        ▼              ▼
                      SAFE          LOCKED
                                       │
                              adult    │
                              enters   │
                                       ▼
                                     SAFE
```

The `GraceWatchdog` runs as a **daemon thread** with a cancel event — cancelled immediately if an adult arrives or the lift empties, escalates to LOCKED on timeout.

---

## Hardware

| Component | Details |
|---|---|
| **SBC** | Raspberry Pi 5 (ARM Cortex-A76, 4-core, 2.4 GHz) |
| **Thermal Camera** | SeekThermal — 32×24 pixels, I2C, 55° FOV, ±1.5°C accuracy |
| **Alert — Buzzer** | GPIO Pin 27 (BCM), active-high |
| **Alert — LCD** | 16×2 I2C LCD, shows lift state + occupant counts |
| **Door Sensor** | GPIO Pin 17 (BCM), interrupt-driven, 300ms debounce |
| **Door Hold** | GPIO Pin 22 (BCM), holds elevator doors open |

---

## Quantization Pipeline

```
yolov8.pt (FP32, 13MB)
        │
        │  ultralytics export → ONNX opset 17
        ▼
yolov8_fp32.onnx (13MB)
        │
        │  onnxruntime static INT8 quantization
        │  calibration: 8 representative lift frames
        ▼
yolov8_int8.onnx (6MB)
        │
        │  ONNX Runtime CPUExecutionProvider
        │  (XNNPACK kernel used automatically on ARM)
        ▼
   Raspberry Pi 5 inference @ 12 FPS
```

Static INT8 quantization with per-tensor symmetric scheme. Calibration dataset uses 8 representative lift interior frames covering empty, adult-only, child-only, animal-only, and mixed occupancy scenarios.

---

## Project Structure

```
lift-safety-system/
│
├── README.md
├── requirements.txt
│
├── core/
│   ├── lift_safety.py        # FSM, Hardware abstraction, Detector, CameraLoop
│   ├── image_sim.py          # Folder-based camera simulation (FolderCameraLoop)
│   ├── main.py               # Entry point + 3 scripted test scenarios
│   └── make_test_images.py   # Generates 8 synthetic test frames
│
├── quantization/
    └── benchmark_yolov8.py  # FP32 vs INT8 export, quantize, benchmark

```

---

## How to Run

### Simulation (no hardware needed)

```bash
# Install dependencies
pip install -r requirements.txt

# Generate test images
python core/make_test_images.py

# Run simulation — drop images into sim_images/inbox/
python core/image_sim.py
```

### Scripted test scenarios

```bash
# Runs 3 scenarios automatically:
# 1. Child alone → adult arrives in time → SAFE
# 2. Child alone → no adult → LOCKED
# 3. Adult + child → adult leaves mid-ride → LOCKED
python core/main.py
```

### Quantization benchmark (run on Pi 5 for accurate numbers)

```bash
pip install onnx onnxruntime
python quant/qt.py
```

### Production (Raspberry Pi 5)

```bash
# Uncomment GPIO and Picamera2 imports in lift_safety.py
# Then:
python core/main.py  # calls run_on_pi()
```

---

## Requirements

```
ultralytics>=8.0
opencv-python>=4.8
onnx>=1.14
onnxruntime>=1.16
numpy>=1.24
# On Raspberry Pi only:
# RPi.GPIO>=0.7
# picamera2>=0.3
```

---

## Dataset

- **Adult thermal:** Real thermal camera dataset (SeekThermal)
- **Animal thermal:** Real thermal camera dataset (SeekThermal)
- **Child thermal:** Synthetically augmented from adult thermal data using anatomically informed scaling (children ≈ 60–70% adult height, proportionally larger head region) — real child thermal data collection deferred due to ethical constraints around minors

---

## Why Not DeepFace?

DeepFace requires RGB facial features — thermal images contain no facial data by design. Child classification is performed using **body-proportion heuristics** on thermal blobs (bounding box area, aspect ratio, height ratio) — consistent with the privacy-preserving design intent and computationally lighter on edge hardware.

---




