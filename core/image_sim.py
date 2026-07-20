
import os
import shutil
import time
import logging
import threading
import cv2

from lift_safety import (
    LiftSafetySystem, CameraLoop, OccupantSnapshot,
    SharedState, Hardware, Detector, Config, LiftState
)

log = logging.getLogger("ImageSim")


SIM_ROOT  = os.path.join(os.path.dirname(__file__), "sim_images")
INBOX     = os.path.join(SIM_ROOT, "inbox")
PROCESSED = os.path.join(SIM_ROOT, "processed")

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Seconds to wait between checking inbox for new images
POLL_INTERVAL = 2.0



class FolderCameraLoop(CameraLoop):
    """
    Watches `inbox/` for image files.
    Each image = one camera frame fed into the state machine.
    After processing, image is moved to `processed/`.
    """

    def __init__(self, shared: SharedState, hw: Hardware, detector: Detector):
        super().__init__(shared, hw, detector)
        os.makedirs(INBOX,     exist_ok=True)
        os.makedirs(PROCESSED, exist_ok=True)

    def run(self):
        log.info(f" Folder watcher started. Drop images into: {INBOX}")
        log.info(f"   Processed images will move to:           {PROCESSED}")

        while not self.stop_event.is_set():
            images = sorted([
                f for f in os.listdir(INBOX)
                if os.path.splitext(f)[1].lower() in SUPPORTED
            ])

            if not images:
                # Nothing in inbox — wait and poll again
                self.stop_event.wait(timeout=POLL_INTERVAL)
                continue

            for filename in images:
                if self.stop_event.is_set():
                    break

                src_path = os.path.join(INBOX, filename)

                # Read image
                frame = cv2.imread(src_path)
                if frame is None:
                    log.warning(f"Could not read image: {filename} — skipping.")
                    _move(src_path, PROCESSED, filename)
                    continue

                # Run detection
                snap = self.detector.analyse(frame)
                log.info(
                    f"  [{filename}] → "
                    f"adults={snap.adults}  children={snap.children}  animals={snap.animals}"
                )

                # Feed into state machine (same logic as live camera)
                with self.shared.lock:
                    self.shared.occupants = snap
                    current_state = self.shared.lift_state

                self._transition(snap, current_state)

                # Move to processed
                _move(src_path, PROCESSED, filename)

                # Small pause so you can observe state changes between frames
                self.stop_event.wait(timeout=Config.SCAN_INTERVAL)


def _move(src: str, dest_dir: str, filename: str):
    """Move file, avoid name collisions by appending timestamp if needed."""
    dest = os.path.join(dest_dir, filename)
    if os.path.exists(dest):
        base, ext = os.path.splitext(filename)
        dest = os.path.join(dest_dir, f"{base}_{int(time.time())}{ext}")
    shutil.move(src, dest)


class SimLiftSafetySystem(LiftSafetySystem):
    """
    Identical to LiftSafetySystem but uses FolderCameraLoop
    instead of the live camera loop.
    """

    def _start_camera(self):
        if self.camera_loop and self.camera_loop.is_alive():
            return
        self.camera_loop = FolderCameraLoop(self.shared, self.hw, self.detector)
        self.camera_loop.start()



def print_status(shared: SharedState):
    """Background thread that prints current state every 2 seconds."""
    while True:
        time.sleep(2)
        with shared.lock:
            s   = shared.lift_state.name
            occ = shared.occupants
        log.info(
            f"[STATUS] state={s:<8}  "
            f"adults={occ.adults}  children={occ.children}  animals={occ.animals}"
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )

    system = SimLiftSafetySystem()

    # Status printer
    t = threading.Thread(target=print_status, args=(system.shared,), daemon=True)
    t.start()

    # Simulate door opening (triggers camera after delay)
    system.on_door_open()

    print("\n" + "="*60)
    print(f"  Simulation running!")
    print(f"  Drop images into:  {INBOX}")
    print(f"  Press Ctrl+C to stop.")
    print("="*60 + "\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down …")
        system.shutdown()
