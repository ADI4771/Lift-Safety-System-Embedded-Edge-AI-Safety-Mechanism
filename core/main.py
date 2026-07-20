import sys
import time
import signal
import logging
from lift_safety import LiftSafetySystem, Config, HARDWARE_AVAILABLE

log = logging.getLogger("Main")


def run_on_pi():

    if not HARDWARE_AVAILABLE:
        log.error(
            "RPi.GPIO not available - run_on_pi() requires real hardware. "
            "Use simulate() for development instead."
        )
        return

    import RPi.GPIO as GPIO

    system = LiftSafetySystem()

    def _handle_signal(signum, frame):
        log.info(f"Received signal {signum} - shutting down.")
        system.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    GPIO.add_event_detect(
        Config.PIN_DOOR_SENSOR,
        GPIO.BOTH,
        callback=lambda ch: (
            system.on_door_open() if GPIO.input(ch) == GPIO.HIGH
            else system.on_door_close()
        ),
        bouncetime=300
    )

    log.info("System running. Press Ctrl+C to stop (or `systemctl stop lift-safety`).")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        system.shutdown()


def simulate():
    import lift_safety as ls

    class FakeHardware(ls.Hardware):
        def __init__(self):
            self._lock_engaged = False
            self._doors_held   = False
            self._led_state    = (False, False)
            self._buzzer_on    = False
            self._buzzer_pwm   = None

        def lock_lift(self):       log.warning(" [SIM] Lift LOCKED")
        def unlock_lift(self):     log.info   (" [SIM] Lift UNLOCKED")
        def hold_doors_open(self): log.warning(" [SIM] Doors held OPEN")
        def release_doors(self):   log.info   (" [SIM] Doors released")
        def set_led(self, green, red):
            if (green, red) != self._led_state:
                self._led_state = (green, red)
                log.info(f" [SIM] LED -> green={green} red={red}")
        def set_buzzer(self, on):
            if on != self._buzzer_on:
                self._buzzer_on = on
                log.info(f" [SIM] Buzzer -> {'ON' if on else 'off'}")
        def cleanup(self): pass

    class ScriptedCameraLoop(ls.CameraLoop):
        def __init__(self, shared, hw, detector, script):
            super().__init__(shared, hw, detector)
            self.script = script   # list of (delay_seconds, OccupantSnapshot)

        def run(self):
            log.info(" [SIM] Scripted camera loop started.")
            for delay, snap in self.script:
                if self.stop_event.wait(timeout=delay):
                    break
                with self.shared.lock:
                    self.shared.occupants = snap
                    current_state = self.shared.lift_state
                self._transition(snap, current_state)
            log.info(" [SIM] Script finished.")

    def scenario_adult_arrives_in_time():
        print("\n" + "="*60)
        print("SCENARIO 1: Child alone -> adult arrives within grace period")
        print("="*60)

        system = LiftSafetySystem()
        system.hw = FakeHardware()

        OC = ls.OccupantSnapshot
        script = [
            (0.5, OC(children=1)),
            (5.0, OC(adults=1, children=1)),
            (3.0, OC(adults=1, children=1)),
        ]

        def patched_start():
            loop = ScriptedCameraLoop(system.shared, system.hw, system.detector, script)
            system.camera_loop = loop
            loop.start()

        system._start_camera = patched_start
        system.on_door_open()
        time.sleep(12)
        system.shutdown()

    def scenario_lock_triggered():
        print("\n" + "="*60)
        print("SCENARIO 2: Child alone -> no adult -> lift locks")
        print("="*60)

        system = LiftSafetySystem()
        system.hw = FakeHardware()

        OC = ls.OccupantSnapshot
        script = [
            (0.5, OC(children=1)),
            (4.0, OC(children=1)),
            (4.0, OC(children=1)),
            (4.0, OC(children=1)),
        ]

        def patched_start():
            loop = ScriptedCameraLoop(system.shared, system.hw, system.detector, script)
            system.camera_loop = loop
            loop.start()

        system._start_camera = patched_start
        system.on_door_open()
        time.sleep(16)
        system.shutdown()

    def scenario_adult_leaves_mid_ride():
        print("\n" + "="*60)
        print("SCENARIO 3: Adult + child -> adult leaves mid-ride -> locks")
        print("="*60)

        system = LiftSafetySystem()
        system.hw = FakeHardware()

        OC = ls.OccupantSnapshot
        script = [
            (0.5, OC(adults=1, children=1)),
            (3.0, OC(adults=1, children=1)),
            (1.0, OC(children=1)),
            (4.0, OC(children=1)),
            (4.0, OC(children=1)),
        ]

        def patched_start():
            loop = ScriptedCameraLoop(system.shared, system.hw, system.detector, script)
            system.camera_loop = loop
            loop.start()

        system._start_camera = patched_start
        system.on_door_open()
        time.sleep(18)
        system.shutdown()

    scenario_adult_arrives_in_time()
    scenario_lock_triggered()
    scenario_adult_leaves_mid_ride()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )
    simulate()
