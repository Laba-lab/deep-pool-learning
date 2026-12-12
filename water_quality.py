"""Water quality analysis for Deep Pool Learning (camera-based, no extra sensors).

Detects: floating debris (leaves), water colour shift (green / brown), reduced clarity.
Camera values are an INDICATOR only - they are not a chemical measurement.
Always confirm with pH / chlorine / ORP sensors or manual tests before dosing.
"""
import json
import logging
import time
from collections import deque
from pathlib import Path
from statistics import median

import cv2
import numpy as np

log = logging.getLogger("deeppool.water")
LEVEL_NAME = {0: "OK", 1: "WARNING", 2: "BAD"}


class WaterAnalyzer:
    WORK_WIDTH = 480

    def __init__(self, cfg, polygon):
        self.cfg = cfg
        self.poly = np.array(polygon, dtype=np.float32)

    def measure(self, frame, person_boxes=()):
        c = self.cfg
        h, w = frame.shape[:2]
        s = min(1.0, self.WORK_WIDTH / w)
        small = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame
        hs, ws = small.shape[:2]

        if c.get("white_ref_roi"):
            x, y, rw, rh = [int(v * s) for v in c["white_ref_roi"]]
            ref = small[y:y + rh, x:x + rw].reshape(-1, 3).mean(axis=0)
            gains = ref.mean() / np.maximum(ref, 1.0)
            small = np.clip(small.astype(np.float32) * gains, 0, 255).astype(np.uint8)

        mask = np.zeros((hs, ws), np.uint8)
        cv2.fillPoly(mask, [(self.poly * s).astype(np.int32)], 255)
        mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
        for (x1, y1, x2, y2) in person_boxes:
            pad = 15
            cv2.rectangle(mask, (int(x1 * s) - pad, int(y1 * s) - pad),
                          (int(x2 * s) + pad, int(y2 * s) + pad), 0, -1)

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        glare = (hsv[..., 2] > c.get("glare_v", 235)) & (hsv[..., 1] < 60)
        glare = cv2.dilate(glare.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        mask[glare] = 0
        m = mask > 0
        if m.sum() < 500:
            return {"skipped": "mask too small (people/glare)"}

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        bright = float(gray[m].mean())
        lo, hi = c.get("brightness_range", [60, 220])
        if not lo <= bright <= hi:
            return {"skipped": f"lighting out of range ({bright:.0f})"}

        lab8 = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        lab = lab8.astype(np.float32)
        L = lab[..., 0] * 100.0 / 255.0
        A = lab[..., 1] - 128.0
        B = lab[..., 2] - 128.0
        hue = hsv[..., 0]
        green_px = (hue >= 30) & (hue <= 80) & (hsv[..., 1] > 40) & (hsv[..., 2] > 40)

        res = {
            "L": float(L[m].mean()), "a": float(A[m].mean()), "b": float(B[m].mean()),
            "green_fraction": float(green_px[m].mean()),
            "brightness": bright,
        }

        # clarity: sharpness/contrast of a floor reference (drain, tile pattern, marker)
        if c.get("clarity_roi"):
            x, y, rw, rh = [int(v * s) for v in c["clarity_roi"]]
        else:
            ys, xs = np.where(m)
            x, y, rw, rh = xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min()
        patch = gray[y:y + rh, x:x + rw]
        pm = m[y:y + rh, x:x + rw]
        if patch.size and pm.mean() > 0.5:
            lap = cv2.Laplacian(cv2.GaussianBlur(patch, (3, 3), 0), cv2.CV_64F)
            res["clarity"] = float(lap[pm].var() / (patch[pm].mean() + 1.0))
        else:
            res["clarity"] = None

        # floating debris: local colour outliers with chroma difference (rejects shadows)
        d = c.get("debris", {})
        k = d.get("bg_kernel", 41) | 1
        bg = cv2.medianBlur(lab8, k).astype(np.float32)
        diff = lab - bg
        dist = np.sqrt((diff[..., 0] * 100 / 255) ** 2 + diff[..., 1] ** 2 + diff[..., 2] ** 2)
        chroma = np.sqrt(diff[..., 1] ** 2 + diff[..., 2] ** 2)
        cand = ((dist > d.get("diff_thr", 18)) & m).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cand = cv2.dilate(cand, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        n, area, boxes = 0, 0.0, []
        for cn in cnts:
            a = cv2.contourArea(cn)
            if not d.get("min_area", 12) <= a <= d.get("max_area", 2500):
                continue
            bm = np.zeros((hs, ws), np.uint8)
            cv2.drawContours(bm, [cn], -1, 255, -1)
            if chroma[bm > 0].mean() < d.get("chroma_thr", 5):
                continue
            n += 1
            area += a
            boxes.append(tuple(int(v / s) for v in cv2.boundingRect(cn)))
        res["debris_count"] = n
        res["debris_coverage"] = float(area / m.sum())
        res["debris_boxes"] = boxes
        return res


class WaterBaseline:
    def __init__(self, path):
        self.path = Path(path)
        self.data = None
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text())
            except Exception:
                log.error("Bad baseline file")

    def save(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data))
        self.data = data


def level_high(v, warn, bad):
    return 2 if v >= bad else 1 if v >= warn else 0


def level_low(v, warn, bad):
    return 2 if v <= bad else 1 if v <= warn else 0


class WaterActions:
    """Physical outputs (robot cleaner, chemical dosing). Disabled by default.
    All actions are pulse-based, rate limited and logged."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.robot = self.dose = None
        self.off_at = {}
        self.last_run = {"robot": 0.0, "dose": 0.0}
        self.dose_times = deque()
        a = cfg.get("actions", {})
        self.enabled = a.get("enabled", False)
        if not self.enabled:
            return
        try:
            from gpiozero import OutputDevice
            ah = a.get("active_high", True)
            if a.get("robot_pin") is not None:
                self.robot = OutputDevice(a["robot_pin"], active_high=ah, initial_value=False)
            if a.get("dose_pin") is not None:
                self.dose = OutputDevice(a["dose_pin"], active_high=ah, initial_value=False)
        except Exception as e:
            log.warning("Water outputs simulated (%s)", e)

    def _pulse(self, name, dev, seconds, now):
        log.warning("ACTION %s ON for %ss", name, seconds)
        if dev is not None:
            dev.on()
        self.off_at[name] = now + seconds
        self.last_run[name] = now

    def tick(self, now):
        for name, t in list(self.off_at.items()):
            if now >= t:
                dev = self.robot if name == "robot" else self.dose
                if dev is not None:
                    dev.off()
                log.info("ACTION %s OFF", name)
                del self.off_at[name]

    def sensors_ok(self, now):
        a = self.cfg["actions"]
        f = a.get("sensor_file")
        if not f:
            return False
        try:
            s = json.loads(Path(f).read_text())
            if now - s["ts"] > a.get("sensor_max_age_s", 300):
                return False
            return (a["ph_min"] <= s["ph"] <= a["ph_max"]
                    and s["free_chlorine"] < a["chlorine_max"])
        except Exception:
            return False

    def run_robot(self, now, people_in_pool):
        a = self.cfg.get("actions", {})
        if not self.enabled or "robot" in self.off_at or people_in_pool:
            return False
        if now - self.last_run["robot"] < a.get("robot_cooldown_s", 6 * 3600):
            return False
        self._pulse("robot", self.robot, a.get("robot_run_s", 5), now)
        return True

    def run_dose(self, now, people_in_pool):
        a = self.cfg.get("actions", {})
        if not (self.enabled and a.get("allow_auto_dose", False)) or "dose" in self.off_at:
            return False
        if people_in_pool or now - self.last_run["dose"] < a.get("dose_min_interval_s", 4 * 3600):
            return False
        while self.dose_times and now - self.dose_times[0] > 86400:
            self.dose_times.popleft()
        if len(self.dose_times) >= a.get("dose_max_per_day", 2):
            return False
        if a.get("require_sensors", True) and not self.sensors_ok(now):
            log.warning("Dosing blocked: sensor data missing/out of range")
            return False
        self.dose_times.append(now)
        self._pulse("dose", self.dose, a.get("dose_run_s", 10), now)
        return True

    def close(self):
        for d in (self.robot, self.dose):
            try:
                if d is not None:
                    d.off()
                    d.close()
            except Exception:
                pass


class WaterMonitor:
    def __init__(self, cfg, polygon, notifier, snapshot_dir):
        self.cfg = cfg
        self.analyzer = WaterAnalyzer(cfg, polygon)
        self.baseline = WaterBaseline(cfg["baseline_file"])
        self.notifier = notifier
        self.actions = WaterActions(cfg)
        self.snapdir = Path(snapshot_dir)
        self.interval = cfg.get("interval_s", 30)
        win = cfg.get("window", 5)
        self.hist = {k: deque(maxlen=win) for k in
                     ("green_shift", "brown_shift", "green_fraction", "clarity_ratio",
                      "debris_count", "debris_coverage")}
        self.bad_since = {}
        self.last = 0.0
        self.last_state = {}

    def due(self, now):
        return now - self.last >= self.interval

    def derived(self, m):
        base = self.baseline.data
        out = {"green_fraction": m["green_fraction"],
               "debris_count": m["debris_count"],
               "debris_coverage": m["debris_coverage"]}
        if base:
            dA, dB = m["a"] - base["a"], m["b"] - base["b"]
            out["green_shift"] = 0.6 * dB - 0.4 * dA
            out["brown_shift"] = 0.6 * dA + 0.4 * dB if m["L"] <= base["L"] + 3 else 0.0
            if m.get("clarity") is not None and base.get("clarity"):
                out["clarity_ratio"] = m["clarity"] / base["clarity"]
        return out

    def levels(self, vals):
        t = self.cfg["thresholds"]
        lv = {}
        if "green_shift" in vals:
            lv["green_water"] = max(level_high(vals["green_shift"], *t["green_shift"]),
                                    level_high(vals["green_fraction"], *t["green_fraction"]))
            lv["brown_water"] = level_high(vals["brown_shift"], *t["brown_shift"])
        else:
            lv["green_water"] = level_high(vals["green_fraction"], *t["green_fraction"])
        if "clarity_ratio" in vals:
            lv["low_clarity"] = level_low(vals["clarity_ratio"], *t["clarity_ratio"])
        lv["debris"] = max(level_high(vals["debris_count"], *t["debris_count"]),
                           level_high(vals["debris_coverage"], *t["debris_coverage"]))
        return lv

    MESSAGES = {
        "green_water": "Water turning green (possible algae) - check chlorine/pH, consider shock dose",
        "brown_water": "Water turning brown/murky - check filtration and sediment",
        "low_clarity": "Water clarity reduced - check filter, flocculant, chlorine",
        "debris": "Debris (leaves) on the surface - run cleaning robot / skimmer",
    }

    def update(self, frame, person_boxes, people_in_pool, now):
        self.last = now
        self.actions.tick(now)
        m = self.analyzer.measure(frame, person_boxes)
        if m is None or "skipped" in m:
            log.debug("Water analysis skipped: %s", (m or {}).get("skipped"))
            return None
        vals = self.derived(m)
        for k, v in vals.items():
            self.hist[k].append(v)
        smooth = {k: median(h) for k, h in self.hist.items() if h}
        lv = self.levels(smooth)
        self.last_state = {"metrics": {k: round(v, 3) for k, v in smooth.items()},
                           "levels": {k: LEVEL_NAME[v] for k, v in lv.items()},
                           "calibrated": self.baseline.data is not None}
        persist = self.cfg.get("persist_s", {"1": 600, "2": 300})
        for name, level in lv.items():
            if level == 0:
                self.bad_since.pop(name, None)
                continue
            since = self.bad_since.setdefault(name, now)
            if now - since >= persist[str(level)]:
                self._on_event(name, level, smooth, m, frame, people_in_pool, now)
        return self.last_state

    def _on_event(self, name, level, smooth, m, frame, people_in_pool, now):
        msg = f"{self.MESSAGES[name]} [{LEVEL_NAME[level]}] {self.last_state['metrics']}"
        self.notifier.send(f"Pool water: {name}", msg,
                           "high" if level == 2 else "default", f"water_{name}")
        self._snapshot(name, frame, m)
        if name == "debris":
            self.actions.run_robot(now, people_in_pool)
        elif name in ("green_water", "low_clarity") and level == 2:
            self.actions.run_dose(now, people_in_pool)

    def _snapshot(self, name, frame, m):
        self.snapdir.mkdir(parents=True, exist_ok=True)
        img = frame.copy()
        for (x, y, w, h) in m.get("debris_boxes", []):
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.imwrite(str(self.snapdir / f"{time.strftime('%Y%m%d_%H%M%S')}_water_{name}.jpg"), img)

    def close(self):
        self.actions.close()


def calibrate(cfg, surface_cam, polygon, samples=10, delay=3.0):
    """Run when the pool is CLEAN, with good water and typical daylight."""
    an = WaterAnalyzer(cfg, polygon)
    ms = []
    while len(ms) < samples:
        fr = surface_cam.read()
        if fr is not None:
            m = an.measure(fr)
            if m and "skipped" not in m:
                ms.append(m)
        time.sleep(delay)
    base = {k: float(np.median([x[k] for x in ms if x.get(k) is not None]))
            for k in ("L", "a", "b", "clarity", "green_fraction")}
    WaterBaseline(cfg["baseline_file"]).save(base)
    return base
