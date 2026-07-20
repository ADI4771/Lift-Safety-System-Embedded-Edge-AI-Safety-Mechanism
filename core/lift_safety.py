import threading
import time
import logging
import configparser
from enum import Enum, auto
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path

import cv2
from ultralytics import YOLO

try:
    import RPi.GPIO as GPIO
    HARDWARE_AVAILABLE = True
except (ImportError, RuntimeError):
    HARDWARE_AVAILABLE = False

try:
    from picamera2 import Picamera2
    PICAMERA_AVAILABLE = True
except ImportError:
    PICAMERA_AVAILABLE = False

try:
    from systemd import daemon as sd_daemon
    SYSTEMD_AVAILABLE = True
except ImportError:
    SYSTEMD_AVAILABLE = False


log = logging.getLogger("LiftSafety")
log.setLevel(logging.INFO)
_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

_console = logging.StreamHandler()
_console.setFormatter(_fmt)
log.addHandler(_console)

try:
    _log_dir = Path("/var/log/lift_safety")
    _log_dir.mkdir(parents=True, exist_ok=True)
    _file_handler = RotatingFileHandler(_log_dir / "lift_safety.log", maxBytes=2_000_000, backupCount=5)
    _file_handler.setFormatter(_fmt)
    log.addHandler(_file_handler)
except (PermissionError, OSError) as e:
    log.warning(f"Persistent log dir unavailable ({e}) — console logging only.")


class Config:
    # Timing
    CAMERA_ACTIVATE_DELAY   = 3      # seconds after door open before scanning starts
    GRACE_PERIOD            = 10     # seconds to wait for adult before locking
    SCAN_INTERVAL           = 0.5    # seconds between each detection frame

    # Height heuristic — child detection
    CHILD_HEIGHT_THRESHOLD  = 0.60   # bbox height fraction; below this -> child

    # GPIO pins (BCM numbering)
    PIN_DOOR_SENSOR         = 17     # INPUT  - HIGH when door is open
    PIN_LIFT_LOCK           = 27     # OUTPUT - HIGH to lock lift motor
    PIN_DOOR_HOLD           = 22     # OUTPUT - HIGH to hold doors open
    PIN_BUZZER              = 23     # OUTPUT - PWM tone, sounds while LOCKED
    PIN_STATUS_LED_G        = 24     # OUTPUT - green: SAFE
    PIN_STATUS_LED_R        = 25     # OUTPUT - red (blinking = GRACE, solid = LOCKED)

    # Camera
    CAMERA_INDEX             = 0     # cv2 fallback device index (unused on Picamera2)
    CAMERA_RESOLUTION        = (640, 480)

    # Alert
    OPERATOR_CONTACT         = "operator@building.com"   # placeholder

    # Field config
    CONFIG_FILE               = "/etc/lift_safety.conf"

    _FLOAT_KEYS = ("CAMERA_ACTIVATE_DELAY", "GRACE_PERIOD", "SCAN_INTERVAL", "CHILD_HEIGHT_THRESHOLD")
    _INT_KEYS   = ("PIN_DOOR_SENSOR", "PIN_LIFT_LOCK", "PIN_DOOR_HOLD", "PIN_BUZZER",
                   "PIN_STATUS_LED_G", "PIN_STATUS_LED_R", "CAMERA_INDEX")

    @classmethod
    def load_overrides(cls):
        path = Path(cls.CONFIG_FILE)
        if not path.exists():
            log.info(f"No field config at {cls.CONFIG_FILE} - using built-in defaults.")
            return

        parser = configparser.ConfigParser()
        parser.read(path)
        if "lift_safety" not in parser:
            log.warning(f"{cls.CONFIG_FILE} present but missing [lift_safety] section - ignoring.")
            return

        section = parser["lift_safety"]
        applied = []
        for key in cls._FLOAT_KEYS:
            if key in section:
                setattr(cls, key, float(section[key]))
                applied.append(key)
        for key in cls._INT_KEYS:
            if key in section:
                setattr(cls, key, int(section[key]))
                applied.append(key)
        if "OPERATOR_CONTACT" in section:
            cls.OPERATOR_CONTACT = section["OPERATOR_CONTACT"]
            applied.append("OPERATOR_CONTACT")

        if applied:
            log.info(f"Field config applied from {cls.CONFIG_FILE}: {', '.join(applied)}")


Config.load_overrides()



class LiftState(Enum):
    IDLE        = auto()   # Lift is idle, no risk
    SAFE        = auto()   # Adult present - operate normally
    GRACE       = auto()   # Child/animal only - counting down
    LOCKED      = auto()   # Locked - waiting for adult or operator


@dataclass
class OccupantSnapshot:
    adults:   int = 0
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


    def __init__(self):
        self._lock_engaged = False
        self._doors_held   = False
        self._led_state    = (False, False)   # (green, red)
        self._buzzer_on    = False
        self._buzzer_pwm   = None

        if HARDWARE_AVAILABLE:
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(Config.PIN_DOOR_SENSOR,  GPIO.IN,  pull_up_down=GPIO.PUD_DOWN)
            GPIO.setup(Config.PIN_LIFT_LOCK,    GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(Config.PIN_DOOR_HOLD,    GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(Config.PIN_BUZZER,       GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(Config.PIN_STATUS_LED_G, GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(Config.PIN_STATUS_LED_R, GPIO.OUT, initial=GPIO.LOW)

            self._buzzer_pwm = GPIO.PWM(Config.PIN_BUZZER, 2000)  # 2kHz tone
            self._buzzer_pwm.start(0)

            log.info("GPIO initialized (BCM mode).")
        else:
            log.info("RPi.GPIO not available - running in software-stub mode.")

    # -- sensing --------------------------------------------------------
    def is_door_open(self) -> bool:
        if HARDWARE_AVAILABLE:
            return GPIO.input(Config.PIN_DOOR_SENSOR) == GPIO.HIGH
        return self._doors_held  # stub: doors held open = door is open

    # -- lift lock / doors -----------------------------------------------
    def lock_lift(self):
        if not self._lock_engaged:
            self._lock_engaged = True
            log.warning(" LIFT LOCKED - motor disabled")
            if HARDWARE_AVAILABLE:
                GPIO.output(Config.PIN_LIFT_LOCK, GPIO.HIGH)

    def unlock_lift(self):
        if self._lock_engaged:
            self._lock_engaged = False
            log.info(" Lift UNLOCKED")
            if HARDWARE_AVAILABLE:
                GPIO.output(Config.PIN_LIFT_LOCK, GPIO.LOW)

    def hold_doors_open(self):
        if not self._doors_held:
            self._doors_held = True
            log.warning(" Doors held OPEN")
            if HARDWARE_AVAILABLE:
                GPIO.output(Config.PIN_DOOR_HOLD, GPIO.HIGH)

    def release_doors(self):
        if self._doors_held:
            self._doors_held = False
            log.info(" Doors released")
            if HARDWARE_AVAILABLE:
                GPIO.output(Config.PIN_DOOR_HOLD, GPIO.LOW)

    # -- operator-facing status panel ------------------------------------
    def set_led(self, green: bool, red: bool):
        if (green, red) == self._led_state:
            return
        self._led_state = (green, red)
        if HARDWARE_AVAILABLE:
            GPIO.output(Config.PIN_STATUS_LED_G, GPIO.HIGH if green else GPIO.LOW)
            GPIO.output(Config.PIN_STATUS_LED_R, GPIO.HIGH if red else GPIO.LOW)

    def set_buzzer(self, on: bool):
        if on == self._buzzer_on:
            return
        self._buzzer_on = on
        if HARDWARE_AVAILABLE and self._buzzer_pwm:
            self._buzzer_pwm.ChangeDutyCycle(50 if on else 0)

    def cleanup(self):
        if HARDWARE_AVAILABLE:
            if self._buzzer_pwm:
                self._buzzer_pwm.stop()
            GPIO.cleanup()
            log.info("GPIO cleaned up.")


class CameraSource:
    """Abstracts frame capture across Picamera2 and cv2.VideoCapture so
    CameraLoop doesn't need to know which one it's talking to."""

    def __init__(self):
        self._picam = None
        self._cap = None
        self.backend = None

        if HARDWARE_AVAILABLE and PICAMERA_AVAILABLE:
            try:
                self._picam = Picamera2()
                cfg = self._picam.create_video_configuration(
                    main={"size": Config.CAMERA_RESOLUTION, "format": "RGB888"}
                )
                self._picam.configure(cfg)
                self._picam.start()
                self.backend = "picamera2"
            except Exception as e:
                log.error(f"Picamera2 init failed ({e}) - falling back to cv2.")
                self._picam = None

        if self.backend is None:
            self._cap = cv2.VideoCapture(Config.CAMERA_INDEX)
            self.backend = "cv2"

    def is_opened(self) -> bool:
        return True if self.backend == "picamera2" else self._cap.isOpened()

    def read(self):
        if self.backend == "picamera2":
            frame_rgb = self._picam.capture_array()
            return True, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        return self._cap.read()

    def release(self):
        if self.backend == "picamera2" and self._picam:
            self._picam.stop()
        elif self._cap:
            self._cap.release()


class Detector:
    PERSON_CLASS   = 0
    ANIMAL_CLASSES = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}  # bird -> bear

    def __init__(self):
        log.info("Loading YOLO model ...")
        self.model = YOLO("yolov8.pt")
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
                y1, y2   = float(box.xyxy[0][1]), float(box.xyxy[0][3])
                person_h = (y2 - y1) / frame_h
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
        log.warning(f" ALERT -> {Config.OPERATOR_CONTACT} | Reason: {reason}")
        # e.g. smtplib.sendmail(...) or requests.post(webhook, json={...})
        time.sleep(0.1)  # simulate network call

    t = threading.Thread(target=_send, daemon=True, name="AlertThread")
    t.start()


# ─────────────────────────────────────────────────────────────────────────────
# BACKGROUND SYSTEM THREADS
# ─────────────────────────────────────────────────────────────────────────────
class StatusIndicator(threading.Thread):
    """Drives the panel LED/buzzer from lift_state - mirrors how commercial
    lift controllers surface status physically instead of via a log tail."""

    def __init__(self, shared: SharedState, hw: Hardware, stop_event: threading.Event):
        super().__init__(daemon=True, name="StatusIndicator")
        self.shared = shared
        self.hw = hw
        self.stop_event = stop_event

    def run(self):
        blink_on = False
        while not self.stop_event.wait(0.5):
            with self.shared.lock:
                state = self.shared.lift_state

            if state == LiftState.SAFE:
                self.hw.set_led(green=True, red=False)
                self.hw.set_buzzer(False)
            elif state == LiftState.GRACE:
                blink_on = not blink_on
                self.hw.set_led(green=False, red=blink_on)
                self.hw.set_buzzer(False)
            elif state == LiftState.LOCKED:
                self.hw.set_led(green=False, red=True)
                self.hw.set_buzzer(True)
            else:  # IDLE
                self.hw.set_led(green=False, red=False)
                self.hw.set_buzzer(False)


class SystemdWatchdog(threading.Thread):
 

    def __init__(self, stop_event: threading.Event, interval: float = 10.0):
        super().__init__(daemon=True, name="SystemdWatchdog")
        self.stop_event = stop_event
        self.interval = interval

    def run(self):
        if not SYSTEMD_AVAILABLE:
            return
        sd_daemon.notify("READY=1")
        log.info("systemd watchdog armed.")
        while not self.stop_event.wait(self.interval):
            sd_daemon.notify("WATCHDOG=1")


class GraceWatchdog(threading.Thread):
    def __init__(self, shared: SharedState, hw: Hardware, cancel_event: threading.Event):
        super().__init__(name="GraceWatchdog", daemon=True)
        self.shared       = shared
        self.hw           = hw
        self.cancel_event = cancel_event   # set by camera loop when state resolves

    def run(self):
        log.info(f" Grace period started - {Config.GRACE_PERIOD}s to find an adult ...")
        cancelled = self.cancel_event.wait(timeout=Config.GRACE_PERIOD)

        if cancelled:
            log.info(" Grace period cancelled - adult arrived or lift emptied.")
            return

        with self.shared.lock:
            if self.shared.lift_state not in (LiftState.GRACE,):
                return
            self.shared.lift_state = LiftState.LOCKED

        log.warning(" Grace period expired - LOCKING LIFT")
        self.hw.lock_lift()
        self.hw.hold_doors_open()
        send_alert("Child/animal alone in lift - no adult arrived within grace period.")


class CameraLoop(threading.Thread):
    def __init__(self, shared: SharedState, hw: Hardware, detector: Detector):
        super().__init__(name="CameraLoop", daemon=True)
        self.shared   = shared
        self.hw       = hw
        self.detector = detector
        self.stop_event    = threading.Event()
        self._grace_cancel = None
        self._watchdog      = None

    def stop(self):
        self.stop_event.set()

    def _start_grace(self):
        self._cancel_grace(resolved=False)
        cancel_ev = threading.Event()
        self._grace_cancel = cancel_ev
        w = GraceWatchdog(self.shared, self.hw, cancel_ev)
        self._watchdog = w
        w.start()

    def _cancel_grace(self, resolved: bool):
        if self._grace_cancel and not self._grace_cancel.is_set():
            if resolved:
                self._grace_cancel.set()
        self._grace_cancel = None

    def run(self):
        cam = CameraSource()
        if not cam.is_opened():
            log.error("Cannot open camera - aborting CameraLoop.")
            return

        log.info(f" Camera loop started (backend={cam.backend}).")

        try:
            while not self.stop_event.is_set():
                ret, frame = cam.read()
                if not ret:
                    log.warning("Camera read failed - skipping frame.")
                    time.sleep(Config.SCAN_INTERVAL)
                    continue

                snap = self.detector.analyse(frame)

                with self.shared.lock:
                    self.shared.occupants = snap
                    current_state = self.shared.lift_state

                self._transition(snap, current_state)
                time.sleep(Config.SCAN_INTERVAL)

        finally:
            cam.release()
            log.info(" Camera loop stopped.")

    def _transition(self, snap: OccupantSnapshot, current_state: LiftState):
        if snap.is_empty:
            if current_state in (LiftState.GRACE,):
                log.info("Lift emptied during grace - cancelling watchdog.")
                self._cancel_grace(resolved=True)
                self._set_state(LiftState.IDLE)
            elif current_state == LiftState.LOCKED:
                log.info("Lift emptied - resetting from LOCKED to IDLE.")
                self.hw.unlock_lift()
                self.hw.release_doors()
                self._set_state(LiftState.IDLE)
            return

        if snap.has_adult:
            if current_state == LiftState.GRACE:
                log.info("Adult detected during grace - cancelling watchdog.")
                self._cancel_grace(resolved=True)
                self._set_state(LiftState.SAFE)
            elif current_state == LiftState.LOCKED:
                log.info("Adult entered locked lift - unlocking.")
                self.hw.unlock_lift()
                self.hw.release_doors()
                self._set_state(LiftState.SAFE)
            elif current_state in (LiftState.IDLE, LiftState.SAFE):
                self._set_state(LiftState.SAFE)
            return

        if snap.is_risky:
            if current_state in (LiftState.IDLE, LiftState.SAFE):
                log.warning(
                    f"  Risk detected: children={snap.children} "
                    f"animals={snap.animals} - starting grace period."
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
                log.info(f"State: {old.name} -> {new_state.name}")
                self.shared.lift_state = new_state



class LiftSafetySystem:
    def __init__(self):
        self.shared   = SharedState()
        self.hw       = Hardware()
        self.detector = Detector()
        self.camera_loop: CameraLoop | None = None

        self._bg_stop = threading.Event()
        self.status_indicator = StatusIndicator(self.shared, self.hw, self._bg_stop)
        self.status_indicator.start()
        self.watchdog = SystemdWatchdog(self._bg_stop)
        self.watchdog.start()

        self._self_test()

    def _self_test(self):
        log.info("-- Boot self-test --------------------------")
        log.info(f"  GPIO backend      : {'RPi.GPIO' if HARDWARE_AVAILABLE else 'stub (dev mode)'}")
        cam_backend = "Picamera2" if (HARDWARE_AVAILABLE and PICAMERA_AVAILABLE) else f"cv2 (index {Config.CAMERA_INDEX})"
        log.info(f"  Camera backend    : {cam_backend}")
        log.info(f"  systemd watchdog  : {'active' if SYSTEMD_AVAILABLE else 'not available'}")
        log.info(f"  Field config file : {Config.CONFIG_FILE}")
        log.info("----------------------------------------------")

    def on_door_open(self):
        log.info(" Door OPEN signal received.")
        with self.shared.lock:
            self.shared.door_open = True

        def _delayed_start():
            time.sleep(Config.CAMERA_ACTIVATE_DELAY)
            log.info(f"Camera activating after {Config.CAMERA_ACTIVATE_DELAY}s delay ...")
            self._start_camera()

        threading.Thread(target=_delayed_start, daemon=True, name="DoorDelay").start()

    def on_door_close(self):
        log.info(" Door CLOSE signal received - continuing mid-ride monitoring.")
        with self.shared.lock:
            self.shared.door_open = False

    def _start_camera(self):
        if self.camera_loop and self.camera_loop.is_alive():
            return
        self.camera_loop = CameraLoop(self.shared, self.hw, self.detector)
        self.camera_loop.start()

    def shutdown(self):
        log.info("Shutting down ...")
        self._bg_stop.set()
        if self.camera_loop:
            self.camera_loop.stop()
            self.camera_loop.join(timeout=3)
        self.status_indicator.join(timeout=2)
        self.watchdog.join(timeout=2)
        self.hw.unlock_lift()
        self.hw.release_doors()
        self.hw.set_led(False, False)
        self.hw.set_buzzer(False)
        self.hw.cleanup()
        log.info("System shut down cleanly.")
