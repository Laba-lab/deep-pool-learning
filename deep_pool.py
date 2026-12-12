#!/usr/bin/env python3
"""Deep Pool Learning - main program for Raspberry Pi.

Ledge camera  -> entries/exits line crossing -> X (people in pool by ledge count)
Surface camera-> people inside pool polygon  -> Y, plus distress flag Z
Cross-check X vs Y with smoothing + timers, staged alarms, pump control.

EXPERIMENTAL. Not a certified safety device. Never the only protection.
"""
import argparse
import json
import logging
import signal
import sys
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import yaml

try:
    from gpiozero import OutputDevice, PWMOutputDevice, Button
    HAVE_GPIO = True
except Exception:  # running on a PC for testing
    HAVE_GPIO = False

from ultralytics import YOLO

from water_quality import WaterMonitor, calibrate as calibrate_water

log = logging.getLogger("deeppool")


# ----------------------------------------------------------------- config
def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------- hardware
class Outputs:
    """Relays, pump PWM and ack button. Falls back to log-only without GPIO."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.siren = self.light = self.pump_stop = self.pwm = self.ack = None
        self.acked = False
        if not HAVE_GPIO:
            log.warning("gpiozero not available - outputs are simulated")
            return
        g = cfg["gpio"]
        active_high = g.get("relay_active_high", True)
        self.siren = OutputDevice(g["siren_pin"], active_high=active_high, initial_value=False)
        self.light = OutputDevice(g["light_pin"], active_high=active_high, initial_value=False)
        self.pump_stop = OutputDevice(g["pump_stop_pin"], active_high=active_high, initial_value=False)
        self.pwm = PWMOutputDevice(g["pump_pwm_pin"], frequency=g.get("pwm_hz", 500), initial_value=1.0)
        if g.get("ack_button_pin") is not None:
            self.ack = Button(g["ack_button_pin"], pull_up=True)
            self.ack.when_pressed = self._on_ack

    def _on_ack(self):
        self.acked = True
        log.info("Alarm acknowledged by button")

    @staticmethod
    def _set(dev, on):
        if dev is not None:
            dev.on() if on else dev.off()

    def siren_on(self, on):
        log.info("SIREN %s", on)
        self._set(self.siren, on)

    def light_on(self, on):
        log.info("LIGHT %s", on)
        self._set(self.light, on)

    def pump_stop_on(self, on):
        log.info("PUMP STOP RELAY %s", on)
        self._set(self.pump_stop, on)

    def pump_percent(self, pct):
        pct = max(0.0, min(100.0, pct))
        if self.pwm is not None:
            self.pwm.value = pct / 100.0

    def close(self):
        for d in (self.siren, self.light, self.pump_stop, self.pwm, self.ack):
            try:
                if d is not None:
                    d.close()
            except Exception:
                pass


# ------------------------------------------------------------ notifier
class Notifier:
    """Phone notifications via ntfy.sh (or self-hosted ntfy) - stdlib only."""

    def __init__(self, cfg):
        n = cfg.get("notify", {})
        self.url = n.get("ntfy_url")
        self.min_interval = n.get("min_interval_s", 30)
        self._last = {}

    def send(self, title, message, priority="default", key="generic"):
        now = time.time()
        if now - self._last.get(key, 0) < self.min_interval:
            return
        self._last[key] = now
        log.warning("NOTIFY [%s] %s", title, message)
        if not self.url:
            return
        try:
            req = urllib.request.Request(
                self.url, data=message.encode("utf-8"),
                headers={"Title": title, "Priority": priority}, method="POST")
            urllib.request.urlopen(req, timeout=5)
        except Exception as e:
            log.error("Notification failed: %s", e)


# ------------------------------------------------------------- camera
class Camera:
    def __init__(self, name, source, reopen_s=5):
        self.name, self.source, self.reopen_s = name, source, reopen_s
        self.cap = None
        self.last_ok = 0.0
        self._open()

    def _open(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self):
        ok, frame = self.cap.read()
        if ok and frame is not None:
            self.last_ok = time.time()
            return frame
        if time.time() - self.last_ok > self.reopen_s:
            log.warning("Camera %s: reopening", self.name)
            self._open()
            self.last_ok = time.time()
        return None

    def seconds_since_frame(self):
        return time.time() - self.last_ok

    def release(self):
        if self.cap is not None:
            self.cap.release()


def frame_is_blocked(frame, min_std=6.0, min_lap=15.0):
    """Very dark / uniform / blurred image -> camera blocked or fouled."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return g.std() < min_std or cv2.Laplacian(g, cv2.CV_64F).var() < min_lap


# ------------------------------------------------------------ detection
class PersonTracker:
    def __init__(self, model_path, conf, imgsz, device=None):
        self.model = YOLO(model_path)
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def track(self, frame):
        """Returns list of (track_id, (cx, cy), (x1, y1, x2, y2))."""
        kw = dict(persist=True, classes=[0], conf=self.conf, imgsz=self.imgsz, verbose=False)
        if self.device:
            kw["device"] = self.device
        res = self.model.track(frame, **kw)[0]
        out = []
        if res.boxes is None or res.boxes.id is None:
            return out
        ids = res.boxes.id.int().cpu().tolist()
        xyxy = res.boxes.xyxy.cpu().numpy()
        for tid, (x1, y1, x2, y2) in zip(ids, xyxy):
            out.append((tid, ((x1 + x2) / 2, (y1 + y2) / 2), (x1, y1, x2, y2)))
        return out


def side_of_line(p, a, b):
    return np.sign((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


class LedgeCounter:
    """Counts entries/exits when a tracked person crosses the configured line.
    Line direction: positive side = pool side (set in config)."""

    def __init__(self, cfg):
        self.a, self.b = tuple(cfg["line"][0]), tuple(cfg["line"][1])
        self.pool_sign = 1 if cfg.get("pool_side_positive", True) else -1
        self.last_side = {}
        self.entries = 0
        self.exits = 0

    @property
    def x(self):
        return max(0, self.entries - self.exits)

    def update(self, tracks):
        for tid, c, _ in tracks:
            s = side_of_line(c, self.a, self.b)
            prev = self.last_side.get(tid)
            if s != 0:
                if prev is not None and prev != s:
                    if s == self.pool_sign:
                        self.entries += 1
                        log.info("ENTRY id=%s (X=%d)", tid, self.x)
                    else:
                        self.exits += 1
                        log.info("EXIT id=%s (X=%d)", tid, self.x)
                self.last_side[tid] = s
        if len(self.last_side) > 500:  # bound memory
            self.last_side = dict(list(self.last_side.items())[-200:])

    def reset(self):
        self.entries = self.exits = 0


@dataclass
class TrackState:
    first_seen: float
    last_seen: float
    last_move: float
    anchor: tuple
    in_pool: bool = True


class SurfaceAnalyzer:
    """People inside pool polygon (Y) and distress flag Z.

    Z is raised when:
      a) a person who was inside the pool is lost (disappears) and does not
         reappear within lost_timeout_s  -> possibly submerged
      b) a person inside the pool is nearly motionless for still_timeout_s
         (note: floating/resting people can trigger this - tune per site)
      c) optional: custom classifier model flags 'drowning'
    """

    def __init__(self, cfg):
        self.poly = np.array(cfg["pool_polygon"], dtype=np.int32)
        self.lost_timeout = cfg.get("lost_timeout_s", 10)
        self.still_timeout = cfg.get("still_timeout_s", 20)
        self.move_px = cfg.get("move_threshold_px", 25)
        self.states = {}
        self.lost = {}  # tid -> time lost
        self.classifier = None
        if cfg.get("drowning_model"):
            self.classifier = YOLO(cfg["drowning_model"])
            self.cls_conf = cfg.get("drowning_conf", 0.6)

    def _inside(self, p):
        return cv2.pointPolygonTest(self.poly, (float(p[0]), float(p[1])), False) >= 0

    def update(self, tracks, frame, now):
        present = set()
        y = 0
        for tid, c, box in tracks:
            inside = self._inside(c)
            if not inside:
                self.states.pop(tid, None)
                continue
            y += 1
            present.add(tid)
            self.lost.pop(tid, None)
            st = self.states.get(tid)
            if st is None:
                self.states[tid] = TrackState(now, now, now, c)
            else:
                st.last_seen = now
                if np.hypot(c[0] - st.anchor[0], c[1] - st.anchor[1]) > self.move_px:
                    st.anchor, st.last_move = c, now

        for tid, st in list(self.states.items()):
            if tid not in present and now - st.last_seen > 1.0 and tid not in self.lost:
                self.lost[tid] = st.last_seen
                self.states.pop(tid, None)
                log.info("Track %s inside pool lost", tid)

        z_reasons = []
        for tid, t_lost in list(self.lost.items()):
            if now - t_lost > self.lost_timeout:
                z_reasons.append(f"track {tid} lost {int(now - t_lost)} s")
            if now - t_lost > 600:  # give up after 10 min
                self.lost.pop(tid, None)
        for tid, st in self.states.items():
            if now - st.last_move > self.still_timeout:
                z_reasons.append(f"track {tid} motionless {int(now - st.last_move)} s")

        if self.classifier is not None:
            r = self.classifier.predict(frame, conf=self.cls_conf, verbose=False)[0]
            if r.boxes is not None and len(r.boxes) > 0:
                z_reasons.append("classifier: drowning")
        return y, z_reasons

    def forget_all(self):
        self.states.clear()
        self.lost.clear()


# --------------------------------------------------------- pump control
class PumpController:
    def __init__(self, cfg):
        self.min_pct = cfg["min_percent"]
        self.max_pct = cfg["max_percent"]
        self.per_person = cfg["percent_per_person"]
        self.idle = cfg.get("idle_percent", self.min_pct)
        self.ramp = cfg.get("ramp_percent_per_s", 2.0)
        self.hold_s = cfg.get("hold_after_leave_s", 300)
        self.current = float(self.max_pct)
        self._last_t = time.time()
        self._last_occupied = time.time()

    def target(self, users, now):
        if users > 0:
            self._last_occupied = now
        if users == 0 and now - self._last_occupied > self.hold_s:
            return self.idle
        return min(self.max_pct, max(self.min_pct, self.min_pct + users * self.per_person))

    def step(self, users, now, force_max=False):
        tgt = self.max_pct if force_max else self.target(users, now)
        dt = now - self._last_t
        self._last_t = now
        delta = self.ramp * dt
        if tgt > self.current:
            self.current = min(tgt, self.current + delta * 5)  # ramp up faster
        else:
            self.current = max(tgt, self.current - delta)
        return self.current


# ---------------------------------------------------------- alarm logic
class AlarmManager:
    LEVEL_NAMES = {0: "OK", 1: "NOTIFY", 2: "LOCAL", 3: "CRITICAL"}

    def __init__(self, cfg, outputs, notifier, snapshot_dir):
        a = cfg["alarm"]
        self.mismatch_l1 = a["mismatch_notify_s"]
        self.mismatch_l2 = a["mismatch_local_s"]
        self.z_l2 = a["distress_local_s"]
        self.z_l3 = a["distress_critical_s"]
        self.pump_stop_enabled = a.get("pump_stop_on_critical", False)
        self.tolerance = a.get("mismatch_tolerance", 0)
        self.out, self.notifier = outputs, notifier
        self.snapdir = Path(snapshot_dir)
        self.snapdir.mkdir(parents=True, exist_ok=True)
        self.mismatch_since = None
        self.z_since = None
        self.level = 0

    def evaluate(self, x, y, z_reasons, now):
        if abs(x - y) > self.tolerance:
            self.mismatch_since = self.mismatch_since or now
        else:
            self.mismatch_since = None
        if z_reasons:
            self.z_since = self.z_since or now
        else:
            self.z_since = None

        level = 0
        if self.mismatch_since is not None:
            t = now - self.mismatch_since
            if t >= self.mismatch_l2:
                level = max(level, 2)
            elif t >= self.mismatch_l1:
                level = max(level, 1)
        if self.z_since is not None:
            t = now - self.z_since
            if t >= self.z_l3:
                level = max(level, 3)
            elif t >= self.z_l2:
                level = max(level, 2)
        return level

    def apply(self, level, x, y, z_reasons, frames):
        if self.out.acked and level < 3:
            self.out.acked = False
            level = min(level, 1)  # acknowledged: keep notification only
        if level != self.level:
            log.warning("Alarm level %s -> %s (X=%s Y=%s Z=%s)",
                        self.level, level, x, y, z_reasons)
            self.level = level
            if level >= 1:
                self._snapshot(frames, level)
        msg = f"X={x} Y={y} {'; '.join(z_reasons)}"
        if level == 1:
            self.notifier.send("Pool: count mismatch", msg, "high", "l1")
        if level >= 2:
            self.notifier.send("POOL ALARM", msg, "urgent", "l2")
        self.out.siren_on(level >= 2)
        self.out.light_on(level >= 2)
        self.out.pump_stop_on(level >= 3 and self.pump_stop_enabled)

    def _snapshot(self, frames, level):
        ts = time.strftime("%Y%m%d_%H%M%S")
        for name, fr in frames.items():
            if fr is not None:
                cv2.imwrite(str(self.snapdir / f"{ts}_L{level}_{name}.jpg"), fr)

    def clear(self):
        self.out.siren_on(False)
        self.out.light_on(False)
        self.out.pump_stop_on(False)


# ------------------------------------------------------------------ main
class App:
    def __init__(self, cfg):
        self.cfg = cfg
        self.running = True
        self.out = Outputs(cfg)
        self.notifier = Notifier(cfg)
        det = cfg["detector"]
        self.ledge_cam = Camera("ledge", cfg["cameras"]["ledge"])
        self.surf_cam = Camera("surface", cfg["cameras"]["surface"])
        self.ledge_det = PersonTracker(det["model"], det["conf"], det["imgsz"], det.get("device"))
        self.surf_det = (self.ledge_det if det.get("share_model", False)
                         else PersonTracker(det["model"], det["conf"], det["imgsz"], det.get("device")))
        self.ledge = LedgeCounter(cfg["ledge"])
        self.surface = SurfaceAnalyzer(cfg["surface"])
        self.pump = PumpController(cfg["pump"])
        self.alarm = AlarmManager(cfg, self.out, self.notifier, cfg["storage"]["snapshot_dir"])
        self.water = None
        if cfg.get("water", {}).get("enabled"):
            self.water = WaterMonitor(cfg["water"], cfg["surface"]["pool_polygon"],
                                      self.notifier, cfg["storage"]["snapshot_dir"])
        self.water_state = None
        self.xs = deque(maxlen=cfg["smoothing"]["window"])
        self.ys = deque(maxlen=cfg["smoothing"]["window"])
        self.fault_since = None
        self.empty_since = None
        self.last_status = 0
        self.fps_delay = 1.0 / cfg["detector"].get("fps", 5)
        self.status_file = Path(cfg["storage"].get("status_file", "/tmp/deeppool_status.json"))

    def stop(self, *_):
        self.running = False

    def check_cameras(self, fl, fs, now):
        fault = []
        for cam, fr in ((self.ledge_cam, fl), (self.surf_cam, fs)):
            if cam.seconds_since_frame() > self.cfg["fault"]["no_frame_s"]:
                fault.append(f"{cam.name}: no frames")
            elif fr is not None and frame_is_blocked(fr):
                fault.append(f"{cam.name}: blocked/blurred")
        if fault:
            self.fault_since = self.fault_since or now
            if now - self.fault_since > self.cfg["fault"]["notify_after_s"]:
                self.notifier.send("Pool system FAULT", "; ".join(fault), "urgent", "fault")
                # fault -> pump to max: do not reduce flow without working cameras
        else:
            self.fault_since = None
        return bool(fault and now - (self.fault_since or now) > 0)

    def resync(self, y, z_reasons, now):
        """If surface sees nobody for a long time and no lost tracks, reset X."""
        if y == 0 and not z_reasons and not self.surface.lost:
            self.empty_since = self.empty_since or now
            if (now - self.empty_since > self.cfg["smoothing"]["resync_empty_s"]
                    and self.ledge.x != 0):
                log.info("Resync: pool empty for long time, X reset to 0")
                self.ledge.reset()
        else:
            self.empty_since = None

    def write_status(self, now, x, y, z, level, pct, fault):
        if now - self.last_status < 5:
            return
        self.last_status = now
        data = dict(ts=now, X=x, Y=y, Z=z, level=level, pump_percent=round(pct, 1),
                    fault=fault, entries=self.ledge.entries, exits=self.ledge.exits,
                    water=self.water_state)
        try:
            self.status_file.write_text(json.dumps(data))
        except Exception:
            pass

    def run(self):
        log.info("Deep Pool Learning started")
        self.notifier.send("Pool system", "Started", "low", "start")
        while self.running:
            t0 = time.time()
            fl, fs = self.ledge_cam.read(), self.surf_cam.read()
            now = time.time()
            fault = self.check_cameras(fl, fs, now)

            if fl is not None:
                self.ledge.update(self.ledge_det.track(fl))
            y_now, z_reasons = (self.ys[-1] if self.ys else 0), []
            surf_tracks = []
            if fs is not None:
                surf_tracks = self.surf_det.track(fs)
                y_now, z_reasons = self.surface.update(surf_tracks, fs, now)
            self.xs.append(self.ledge.x)
            self.ys.append(y_now)
            x_s, y_s = int(median(self.xs)), int(median(self.ys))

            if not fault:
                self.resync(y_s, z_reasons, now)
                level = self.alarm.evaluate(x_s, y_s, z_reasons, now)
            else:
                level = self.alarm.level  # hold state during camera fault
            self.alarm.apply(level, x_s, y_s, z_reasons, {"ledge": fl, "surface": fs})

            users = max(x_s, y_s)  # conservative: higher count drives pump
            pct = self.pump.step(users, now, force_max=bool(fault or level >= 1))
            self.out.pump_percent(pct)
            if self.water is not None and fs is not None and not fault:
                if self.water.due(now) and level == 0:
                    st = self.water.update(fs, [b for _, _, b in surf_tracks], y_s > 0, now)
                    if st:
                        self.water_state = st
                else:
                    self.water.actions.tick(now)
            self.write_status(now, x_s, y_s, bool(z_reasons), level, pct, fault)

            dt = time.time() - t0
            if dt < self.fps_delay:
                time.sleep(self.fps_delay - dt)
        self.shutdown()

    def shutdown(self):
        log.info("Shutting down")
        self.alarm.clear()
        if self.water is not None:
            self.water.close()
        self.out.pump_percent(100)  # safe default: full flow
        self.out.close()
        self.ledge_cam.release()
        self.surf_cam.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default="config.yaml")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--calibrate-water", action="store_true",
                    help="store clean-water baseline from the surface camera and exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.calibrate_water:
        cam = Camera("surface", cfg["cameras"]["surface"])
        base = calibrate_water(cfg["water"], cam, cfg["surface"]["pool_polygon"])
        print("Baseline saved:", base)
        cam.release()
        return 0
    app = App(cfg)
    signal.signal(signal.SIGINT, app.stop)
    signal.signal(signal.SIGTERM, app.stop)
    app.run()


if __name__ == "__main__":
    sys.exit(main())
