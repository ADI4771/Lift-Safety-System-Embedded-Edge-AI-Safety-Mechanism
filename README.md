# Lift Safety System — Embedded Edge-AI

> Privacy-preserving elevator safety system on **Raspberry Pi 5** using **INT8-quantized YOLOv8** for real-time occupant monitoring.

---

## Why This Approach?

Facial recognition is unacceptable in private spaces like elevators. This system never identifies who is in the lift — it only classifies *how many* adults, children, and animals are present, using body-proportion heuristics on the detection bounding boxes rather than any facial or identity data. Classification (adult vs. child) is done purely from bounding-box height ratio, so no face is ever matched or stored.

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
│                    DOOR OPEN SIGNAL                      │
│                    (GPIO Pin 17)                         │
└────────────────────────┬────────────────────────────────┘
                          │ 3s delay (occupants settle)
                          ▼
┌─────────────────────────────────────────────────────────┐
│                    CAMERA CAPTURE                        │
│         Picamera2 (Pi) / cv2.VideoCapture (dev)          │
│                   → frame → YOLOv8 input                 │
└────────────────────────┬────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│           INT8 YOLOv8 (ONNX Runtime)                     │
│                                                           │
│   Person detected?                                       │
│   → bounding box height ratio < 0.60 → CHILD              │
│   → bounding box height ratio ≥ 0.60 → ADULT              │
│                                                            │
└────────────────────────┬────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│              SAFETY STATE MACHINE (FSM)                  │
│                                                           │
│   IDLE ──adult enters──► SAFE                             │
│   IDLE ──child/animal──► GRACE (10s countdown)             │
│   GRACE ──adult arrives──► SAFE (watchdog cancelled)        │
│   GRACE ──timeout──────► LOCKED                            │
│   LOCKED ──adult enters──► SAFE (unlocked)                  │
│   ANY ──lift empty──────► IDLE                              │
└────────────────────────┬────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│              GPIO ALERT SYSTEM                           │
│                                                           │
│   • Buzzer     — audible alert on LOCKED                  │
│   • Status LEDs — green (SAFE), red blink (GRACE), red    │
│                    solid (LOCKED)                          │
│   • Door hold  — doors kept open until resolved            │
│   • Lift lock  — motor disabled on LOCKED                  │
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
| **Camera** | Picamera2 on-device, cv2.VideoCapture fallback for dev/sim |
| **Door Sensor** | GPIO Pin 17 (BCM), interrupt-driven, 300ms debounce |
| **Lift Lock** | GPIO Pin 27 (BCM), active-high, disables lift motor |
| **Door Hold** | GPIO Pin 22 (BCM), holds elevator doors open |
| **Buzzer** | GPIO Pin 23 (BCM), PWM tone, sounds while LOCKED |
| **Status LED (Green)** | GPIO Pin 24 (BCM) — solid while SAFE |
| **Status LED (Red)** | GPIO Pin 25 (BCM) — blinks in GRACE, solid in LOCKED |

All pins are field-configurable via `/etc/lift_safety.conf` without a code change or re-flash.

---

## Quantization Pipeline

```
yolov8.pt (FP32, 13MB)
        │
        │  Quantization-Aware Training (QAT)
        │  fake-quant nodes inserted, fine-tuned with STE
        ▼
yolov8_qat.pt (FP32 weights, quant-robust)
        │
        │  ultralytics export → ONNX opset 17
        ▼
yolov8_fp32.onnx (13MB)
        │
        │  onnxruntime static INT8 calibration/conversion
        │  calibration: 8 representative lift frames
        ▼
yolov8_int8.onnx (6MB)
        │
        │  ONNX Runtime CPUExecutionProvider
        │  (XNNPACK kernel used automatically on ARM)
        ▼
   Raspberry Pi 5 inference @ 12 FPS
```

Two stages: (1) QAT — fake-quantization nodes inserted during training so the network fine-tunes weights that are robust to quantization error before export; (2) export + static calibration — ONNX Runtime fixes the final per-tensor scale/zero-point values using 8 representative lift-interior frames covering empty, adult-only, child-only, animal-only, and mixed occupancy scenarios. The calibration step is still required after QAT because it's what actually converts the fake-quantized graph into true low-precision ONNX ops for deployment.

---


---

## Project Structure

```
lift-safety-system/
│
├── README.md
├── requirements.txt
│
├── core/
│   ├── lift_safety.py          # FSM, Hardware abstraction, Detector, CameraLoop
│   ├── image_sim.py            # Folder-based camera simulation (FolderCameraLoop)
│   ├── main.py                 # Entry point + 3 scripted test scenarios
│   └── make_test_images.py     # Generates 8 synthetic test frames
│
└── quantization/
    └── benchmark_yolov8.py     # FP32 vs INT8 export, quantize, benchmark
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
python quantization/benchmark_yolov8.py
```

### Production (Raspberry Pi 5)

```bash
# Uncomment GPIO and Picamera2 imports in lift_safety.py
# Then add a run_on_pi() call to main.py's __main__ block, and:
python core/main.py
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