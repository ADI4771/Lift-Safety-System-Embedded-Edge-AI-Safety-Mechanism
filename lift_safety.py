
import threading
import time
import logging
from enum import Enum, auto
from dataclasses import dataclass, field

# ─── Uncomment on actual Raspberry Pi ───────────────────────────────────────
# import RPi.GPIO as GPIO
# from picamera2 import Picamera2
# ─────────────────────────────────────────────────────────────────────────────

import cv2
from ultralytics import YOLO

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("LiftSafety")


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
class Config:
    # Timing
    CAMERA_ACTIVATE_DELAY   = 3      # seconds after door open before scanning starts
    GRACE_PERIOD            = 10     # seconds to wait for adult before locking
    SCAN_INTERVAL           = 0.5    # seconds between each detection frame

    # Height heuristic — child detection
    # Bounding box height as a fraction of total frame height.
    # If a detected person's box is shorter than this, treat as child.
    CHILD_HEIGHT_THRESHOLD  = 0.60   # tweak based on your camera mounting height

    # GPIO pins (BCM numbering)
    PIN_DOOR_SENSOR         = 17     # INPUT  — HIGH when door is open
    PIN_LIFT_LOCK           = 27     # OUTPUT — HIGH to lock lift motor
    PIN_DOOR_HOLD           = 22     # OUTPUT — HIGH to hold doors open

    # Camera
    CAMERA_INDEX            = 0      # 0 = default/first camera

    # Alert
    OPERATOR_CONTACT        = "operator@building.com"   # placeholder


# ─────────────────────────────────────────────────────────────────────────────
# ENUMS & SHARED STATE
# ─────────────────────────────────────────────────────────────────────────────
class LiftState(Enum):
    IDLE        = auto()   # Lift is idle, no risk
    SAFE        = auto()   # Adult present — operate normally
    GRACE       = auto()   # Child/animal only — counting down
    LOCKED      = auto()   # Locked — waiting for adult or operator


@dataclass
class OccupantSnapshot:
    
    adults:  int = 0
    children: int = 0
    animals:  int = 0

    @property
    def has_adult(self) -> bool:
        return self.adults > 0

    @property
    def is_risky(self) -> bool:
       
        return (self.children > 0 or self.animals > 0) and not self.has_adult

    @property
    def is_empty(self) -> bool:
        return self.adults == 0 and self.children == 0 and self.animals == 0


@dataclass
class SharedState:

    lock:        threading.Lock       = field(default_factory=threading.Lock)
    lift_state:  LiftState            = LiftState.IDLE
    door_open:   bool                 = False
    occupants:   OccupantSnapshot     = field(default_factory=OccupantSnapshot)
    grace_start: float                = 0.0   # epoch time when grace period began


class Hardware:
    """Thin wrapper around GPIO so the rest of the code stays testable."""

    def __init__(self):
        self._lock_engaged  = False
        self._doors_held    = False
        # On real Pi:
        # GPIO.setmode(GPIO.BCM)
        # GPIO.setup(Config.PIN_DOOR_SENSOR, GPIO.IN,  pull_up_down=GPIO.PUD_DOWN)
        # GPIO.setup(Config.PIN_LIFT_LOCK,   GPIO.OUT, initial=GPIO.LOW)
        # GPIO.setup(Config.PIN_DOOR_HOLD,   GPIO.OUT, initial=GPIO.LOW)

    def is_door_open(self) -> bool:
        
        return self._doors_held  # stub: doors held open = door is open

    def lock_lift(self):
        if not self._lock_engaged:
            self._lock_engaged = True
            log.warning(" LIFT LOCKED — motor disabled")
            

    def unlock_lift(self):
        if self._lock_engaged:
            self._lock_engaged = False
            log.info(" Lift UNLOCKED")
            

    def hold_doors_open(self):
        if not self._doors_held:
            self._doors_held = True
            log.warning(" Doors held OPEN")
         

    def release_doors(self):
        if self._doors_held:
            self._doors_held = False
            log.info(" Doors released")
          

    def cleanup(self):
        pass
        # Real Pi: GPIO.cleanup()



class Detector:
    PERSON_CLASS   = 0
    ANIMAL_CLASSES = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}  # bird → bear

    def __init__(self):
        log.info("Loading YOLO model …")
        self.model = YOLO("yolov8n.pt")
        log.info("YOLO model ready.")

    def analyse(self, frame) -> OccupantSnapshot:
        """Run inference on a single BGR frame."""
        snap    = OccupantSnapshot()
        frame_h = frame.shape[0]

        results = self.model(frame, verbose=False)[0]

        for box in results.boxes:
            cls  = int(box.cls[0])
            conf = float(box.conf[0])
            if conf < 0.45:
                continue

            if cls == self.PERSON_CLASS:
                # Height heuristic — bounding box shorter than threshold → child
                y1, y2    = float(box.xyxy[0][1]), float(box.xyxy[0][3])
                person_h  = (y2 - y1) / frame_h
                if person_h < Config.CHILD_HEIGHT_THRESHOLD:
                    snap.children += 1
                    log.info(f" Child detected (box_h={person_h:.2f})")
                else:
                    snap.adults += 1
                    log.info(f" Adult detected (box_h={person_h:.2f})")

            elif cls in self.ANIMAL_CLASSES:
                snap.animals += 1
                log.info(" Animal detected")

        return snap


def send_alert(reason: str):

    def _send():
        log.warning(f" ALERT → {Config.OPERATOR_CONTACT} | Reason: {reason}")
        # e.g. smtplib.sendmail(...) or requests.post(webhook, json={...})
        time.sleep(0.1)  # simulate network call

    t = threading.Thread(target=_send, daemon=True, name="AlertThread")
    t.start()


class GraceWatchdog(threading.Thread):

    def __init__(self, shared: SharedState, hw: Hardware, cancel_event: threading.Event):
        super().__init__(name="GraceWatchdog", daemon=True)
        self.shared       = shared
        self.hw           = hw
        self.cancel_event = cancel_event   # set by camera loop when state resolves

    def run(self):
        log.info(f" Grace period started — {Config.GRACE_PERIOD}s to find an adult …")
        cancelled = self.cancel_event.wait(timeout=Config.GRACE_PERIOD)

        if cancelled:
            log.info(" Grace period cancelled — adult arrived or lift emptied.")
            return

        # Timer expired — escalate to LOCKED
        with self.shared.lock:
            # Double-check: state might have changed just as timer fired
            if self.shared.lift_state not in (LiftState.GRACE,):
                return
            self.shared.lift_state = LiftState.LOCKED

        log.warning(" Grace period expired — LOCKING LIFT")
        self.hw.lock_lift()
        self.hw.hold_doors_open()
        send_alert("Child/animal alone in lift — no adult arrived within grace period.")


class CameraLoop(threading.Thread):

    def __init__(self, shared: SharedState, hw: Hardware, detector: Detector):
        super().__init__(name="CameraLoop", daemon=True)
        self.shared   = shared
        self.hw       = hw
        self.detector = detector
        self.stop_event    = threading.Event()
        self._grace_cancel = None   # Event passed to active GraceWatchdog
        self._watchdog     = None   # Active GraceWatchdog thread

    def stop(self):
        self.stop_event.set()

    # ── helpers ──────────────────────────────────────────────────────────────

    def _start_grace(self):
        """Spawn a new GraceWatchdog (cancel any existing one first)."""
        self._cancel_grace(resolved=False)
        cancel_ev = threading.Event()
        self._grace_cancel = cancel_ev
        w = GraceWatchdog(self.shared, self.hw, cancel_ev)
        self._watchdog = w
        w.start()

    def _cancel_grace(self, resolved: bool):
        """Signal the watchdog to stop (adult found or lift emptied)."""
        if self._grace_cancel and not self._grace_cancel.is_set():
            if resolved:
                self._grace_cancel.set()
        self._grace_cancel = None

    # ── main loop ─────────────────────────────────────────────────────────────

    def run(self):
        cap = cv2.VideoCapture(Config.CAMERA_INDEX)
        if not cap.isOpened():
            log.error("Cannot open camera — aborting CameraLoop.")
            return

        log.info(" Camera loop started.")

        try:
            while not self.stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    log.warning("Camera read failed — skipping frame.")
                    time.sleep(Config.SCAN_INTERVAL)
                    continue

                snap = self.detector.analyse(frame)

                with self.shared.lock:
                    self.shared.occupants = snap
                    current_state = self.shared.lift_state

                self._transition(snap, current_state)
                time.sleep(Config.SCAN_INTERVAL)

        finally:
            cap.release()
            log.info(" Camera loop stopped.")

    def _transition(self, snap: OccupantSnapshot, current_state: LiftState):

        if snap.is_empty:
            if current_state in (LiftState.GRACE,):
                log.info("Lift emptied during grace — cancelling watchdog.")
                self._cancel_grace(resolved=True)
                self._set_state(LiftState.IDLE)
            elif current_state == LiftState.LOCKED:
                # Lift was locked but everyone left — reset
                log.info("Lift emptied — resetting from LOCKED to IDLE.")
                self.hw.unlock_lift()
                self.hw.release_doors()
                self._set_state(LiftState.IDLE)
            return

    
        if snap.has_adult:
            if current_state == LiftState.GRACE:
                log.info("Adult detected during grace — cancelling watchdog.")
                self._cancel_grace(resolved=True)
                self._set_state(LiftState.SAFE)

            elif current_state == LiftState.LOCKED:
                log.info("Adult entered locked lift — unlocking.")
                self.hw.unlock_lift()
                self.hw.release_doors()
                self._set_state(LiftState.SAFE)

            elif current_state in (LiftState.IDLE, LiftState.SAFE):
                self._set_state(LiftState.SAFE)
            return

    
        if snap.is_risky:
            if current_state in (LiftState.IDLE, LiftState.SAFE):
                # Fresh risk — start grace period
                log.warning(
                    f"  Risk detected: children={snap.children} "
                    f"animals={snap.animals} — starting grace period."
                )
                self._set_state(LiftState.GRACE)
                self._start_grace()

            elif current_state == LiftState.LOCKED:
              
                pass

            
            return

    def _set_state(self, new_state: LiftState):
        with self.shared.lock:
            old = self.shared.lift_state
            if old != new_state:
                log.info(f"State: {old.name} → {new_state.name}")
                self.shared.lift_state = new_state


class LiftSafetySystem:

    def __init__(self):
        self.shared   = SharedState()
        self.hw       = Hardware()
        self.detector = Detector()
        self.camera_loop: CameraLoop | None = None

    def on_door_open(self):
    
        log.info(" Door OPEN signal received.")
        with self.shared.lock:
            self.shared.door_open = True

        # Wait a few seconds for people to settle before scanning
        def _delayed_start():
            time.sleep(Config.CAMERA_ACTIVATE_DELAY)
            log.info(f"Camera activating after {Config.CAMERA_ACTIVATE_DELAY}s delay …")
            self._start_camera()

        threading.Thread(target=_delayed_start, daemon=True, name="DoorDelay").start()

    def on_door_close(self):
     
        log.info(" Door CLOSE signal received — continuing mid-ride monitoring.")
        with self.shared.lock:
            self.shared.door_open = False
        # Camera loop keeps running — no action needed here

    def _start_camera(self):
        if self.camera_loop and self.camera_loop.is_alive():
            return  # Already running
        self.camera_loop = CameraLoop(self.shared, self.hw, self.detector)
        self.camera_loop.start()

    def shutdown(self):
        log.info("Shutting down …")
        if self.camera_loop:
            self.camera_loop.stop()
            self.camera_loop.join(timeout=3)
        self.hw.unlock_lift()
        self.hw.release_doors()
        self.hw.cleanup()
        log.info("System shut down cleanly.")
