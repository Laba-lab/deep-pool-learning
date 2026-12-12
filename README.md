# DeePooLearn
#### (Deep Pool Learn)
#### Building AI course project
#### Life & Energy saving AI based system for swimming pools

> **Safety notice:** DeePooLearn is an experimental project. It is a supplementary aid and does **not** replace a qualified lifeguard, adult supervision, or certified safety systems. Detection can fail (missed events and false alarms). Do not rely on it as the only protection for human life. Anyone deploying it is responsible for local laws and regulations (e.g. CE marking and EU/HR rules, USPH or other applicable standards) and for testing the system on site.

## Summary

"DeePooLearn" (Deep Pool Learn) is a life, energy and water-quality saving embedded system based on AI / deep learning methods for public pools, private pools and similar bathing areas. It is designed as a 24/7 standalone system that supports a safer, more relaxed environment for users while saving energy and helping keep pool water healthier.

It runs computer-vision neural networks (object detection with tracking, plus a drowning classifier) and a main control program. The main program activates alarms, calculates the number of users and learns to operate the filtration system efficiently. An alarm can be a cell phone message, an audible or light signal, a relay output (e.g. to stop a pump) or any other local action.

## Background

The system is intended for pool owners, parents, managers, attendants and maintenance technicians.

- Owners and managers: operational savings and higher pool value.
- Attendants and private owners: an additional layer of awareness.
- Parents: an alert if a child or pet enters the water while unattended.
- Technicians: less maintenance, more stable chemical balance, easier compliance with local rules.

DeePooLearn aims to:
* Support life safety
* Save energy
* Provide healthier pools
* Detect debris, green/brown water and reduced clarity early
* Stabilize pool chemical balance
* Reduce chemical consumption
* Reduce wear on filtration and heating equipment
* Lower operational costs
* Help comply with local rules and regulations
* Help monitor occupancy limits and social distancing
* Remain adaptable to future operational changes
* Promote responsible, locally processed AI

## How the system works

### Two independent counts, cross-checked

The idea is based on the fact that everyone must enter and leave the pool over its ledge. This gives two independent measurements:

1. **Ledge count (X):** camera(s) watch the pool ledge/entry areas and count entries and exits with tracking (a persistent ID per person). X = entries - exits.
2. **Surface count (Y):** camera(s) watch the whole pool area and count visible people. The same model also flags possible drowning behaviour (flag Z), e.g. a person motionless or submerged longer than a configured time.

A mismatch between X and Y is not an alarm by itself. Counting errors, overlapping swimmers, reflections and people sitting on the ledge all cause short mismatches. The system therefore uses smoothing and a timer.

Logic per cycle (video stream, not single photos):

1. Cameras at the ledge produce frames; detector + tracker update entries and exits.
2. Output X (people in pool according to ledge crossings).
3. Cameras over the pool surface produce frames; detector + tracker output Y and drowning flag Z.
4. Smooth X and Y over a short window (e.g. median over several seconds).
5. Compute the difference `diff = X - Y`.
6. If `diff != 0` for longer than `MISMATCH_TIMEOUT_S`, raise a **mismatch alarm** and save the relevant clips.
7. If Z is true for longer than `SUBMERGED_TIMEOUT_S`, raise a **drowning alarm** (higher priority) and save clips.
8. If `diff == 0` and Z is false, discard temporary frames (privacy by default).
9. The main program sets filtration speed from X (within safe limits) and repeats.

Saving clips for alarms and false alarms (with consent and in line with GDPR) is recommended, because it is needed to measure and improve accuracy.

### Water quality monitoring (camera-based)

The surface camera also acts as an inexpensive water-quality indicator (`water_quality.py`). Every ~30 seconds, outside of people and sun glare, it evaluates:

- **Floating debris (leaves):** local colour outliers against a median-filtered background, filtered by chroma so shadows and reflections are rejected. Output: blob count and surface coverage.
- **Water colour:** shift in Lab colour space against a clean-water baseline, plus the fraction of green pixels. Detects water turning green (possible algae) or brown/murky.
- **Clarity:** sharpness and contrast of a floor reference (drain, tile pattern) relative to the baseline.

Each metric is smoothed (median over the last analyses) and rated OK / WARNING / BAD. An event is raised only if the condition persists (default 10 min for warning, 5 min for bad), then the system sends a phone notification with an annotated snapshot.

**Optional physical outputs (disabled by default):**

| Event | Action |
|---|---|
| Debris | Pulse relay to start the cleaning robot (only when nobody is in the pool, with cooldown) |
| Green water / low clarity (BAD) | Pulse relay for a chemical dosing pump, only if auto-dosing is enabled, pH and chlorine sensor data are fresh and within limits, and the daily dose limit is not reached |

**Calibration:** with a clean pool and good water, run `python deep_pool.py --calibrate-water` to store the baseline. Set `clarity_roi` (floor pattern) and tune thresholds in the `water:` section of `config.yaml`.

**Limits:** camera colour and clarity are an *indicator*, not a chemical measurement. Reflections of sky or vegetation, pool floor colour and changing light can mislead the analysis. Never dose chemicals based on the camera alone; confirm with pH / chlorine / ORP sensors or manual tests.

### Alarm escalation

| Level | Trigger | Action |
|---|---|---|
| 1 | Mismatch persists | Phone notification to attendant |
| 2 | Mismatch persists longer, or Z suspected | Local siren and light |
| 3 | Z confirmed for the configured time | Relay output: stop suction pump, unlock gate, floodlight, call contact |

Every level has its own timer and an optional manual acknowledge.

### Bather load, chemical balance and conventional pools

Bather load is the maximum number of people who can use the pool at the same time. In this project, current bather load is the value X (cross-checked with Y). It is tightly related to water quality and is set by health authorities. For example, for cruise ship pools USPH's VSP manual requires a filtration flow of 5 gallons per minute per person, so:

```
BL = Water Flow Through Filtration System (gpm) / 5
```

Conventional pools run the filtration pump at maximum power all the time, with no guarantee against flow drop when filters get dirty. The pre-calculated BL is therefore kept conservative. If the system knows in real time how many people use the pool and what flow is needed, it can reduce pump speed when the pool is empty (nights, weekends, closed pools), saving energy. Knowing user count and flow also smooths pH and chlorine/bromine curves and avoids overdosing.

**Safety limits for optimization:** the controller must never go below a configured minimum flow or below what local regulations require, even if the cameras report zero users. Chemical dosing and disinfection must not depend on the camera alone.

### Deep Pool AI

Over time, the system can learn to operate the pool efficiently from: bather load X, pump flow and Cl/pH sensor values.

### Optional cameras

Submerged cameras on the bottom or cameras behind side glass can be added where applicable.

## Suggested hardware

- Raspberry Pi 5 (optionally with an AI accelerator, e.g. Hailo) or similar edge device
- Cameras for ledge and surface (above water, optionally underwater)
- Relay board (fail-safe wiring) for siren, pump stop and other actions
- DAC or PWM-to-0-10V converter for frequency inverter speed reference (Raspberry Pi has no analog output)
- pH / chlorine / flow sensors (required for any automatic dosing)
- Relays for cleaning robot and dosing pump (optional)
- Hardware watchdog and independent power supply for alarms

## Repository files

- `deep_pool.py` - main program (counting, alarms, pump control)
- `water_quality.py` - debris, colour and clarity analysis, optional actions
- `config.yaml` - cameras, geometry, thresholds, GPIO
- `requirements.txt`, `deeppool.service` - dependencies and systemd service
- `LICENSE` - MIT

The full implementation is in the files above. The sketch below only illustrates the core idea.

## Reference code (pseudocode sketch)

This is a simplified sketch of the main loop, not production code. The detection functions are placeholders.

```python
import time
from collections import deque
from statistics import median

import RPi.GPIO as GPIO

ALARM_PIN = 17          # relay: siren / light
PUMP_STOP_PIN = 27      # relay: stop suction pump (fail-safe wiring)
PWM_PIN = 18            # PWM -> 0-10V converter -> inverter reference

MISMATCH_TIMEOUT_S = 20
SUBMERGED_TIMEOUT_S = 10
MIN_PUMP_PERCENT = 30   # never go below regulatory minimum flow
MAX_PUMP_PERCENT = 100
PER_PERSON_PERCENT = 5  # example: tune from BL = flow / 5 gpm
WINDOW = 10             # smoothing window (samples)

GPIO.setmode(GPIO.BCM)
GPIO.setup(ALARM_PIN, GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(PUMP_STOP_PIN, GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(PWM_PIN, GPIO.OUT)
pwm = GPIO.PWM(PWM_PIN, 500)
pwm.start(MAX_PUMP_PERCENT)


def ledge_count(frame_ledge):
    """Detector + tracker on ledge camera.
    Returns X = entries - exits (people in the pool)."""
    raise NotImplementedError


def surface_count(frame_surface):
    """Detector + tracker on surface camera.
    Returns (Y, Z): visible people count and drowning flag."""
    raise NotImplementedError


def read_frames():
    """Return (frame_ledge, frame_surface) from the cameras."""
    raise NotImplementedError


def alarm(level):
    if level >= 2:
        GPIO.output(ALARM_PIN, GPIO.HIGH)
    if level >= 3:
        GPIO.output(PUMP_STOP_PIN, GPIO.HIGH)
    # level 1: send phone notification (e.g. via push service)


def set_pump(users):
    percent = MIN_PUMP_PERCENT + users * PER_PERSON_PERCENT
    percent = max(MIN_PUMP_PERCENT, min(MAX_PUMP_PERCENT, percent))
    pwm.ChangeDutyCycle(percent)


def main():
    xs, ys = deque(maxlen=WINDOW), deque(maxlen=WINDOW)
    mismatch_since = None
    submerged_since = None

    try:
        while True:
            f_ledge, f_surface = read_frames()
            x = ledge_count(f_ledge)
            y, z = surface_count(f_surface)
            xs.append(x)
            ys.append(y)
            x_s, y_s = median(xs), median(ys)
            now = time.time()

            if x_s != y_s:
                mismatch_since = mismatch_since or now
                if now - mismatch_since > MISMATCH_TIMEOUT_S:
                    alarm(2)
            else:
                mismatch_since = None

            if z:
                submerged_since = submerged_since or now
                if now - submerged_since > SUBMERGED_TIMEOUT_S:
                    alarm(3)
            else:
                submerged_since = None

            set_pump(int(x_s))
    finally:
        pwm.stop()
        GPIO.cleanup()


if __name__ == "__main__":
    main()
```

## Challenges

Because this concerns the life safety of people and pets, the biggest challenge is reliability and trustworthiness:

- Measurable targets are needed: maximum time to alarm, maximum false-alarm rate and maximum missed-detection rate, tested on real pools.
- Hardware needs a watchdog, periodic self-tests, camera-blocked/blur detection and heartbeat monitoring to avoid silent failures.
- Relays and pump control must be fail-safe, and must not create new hazards.
- Reflections, glare, night lighting and crowded pools reduce accuracy, both for people detection and for water-quality analysis.
- Privacy: process locally, store only alarm clips, and follow GDPR.
- An attendant on site must still be connected to the alarms and act as the first responder.

## What next?

The system could extend to public beaches and other water areas. With more data and more capable hardware, larger areas can be monitored. Contributions from programmers, engineers and enthusiasts are welcome.

## Related projects

Other drowning-detection systems exist, both commercial (e.g. Lynxight, SwimEye, Pool Angel) and open source on GitHub. DeePooLearn differs in combining a ledge-based entry/exit count as an independent cross-check, local autonomous actions (relay outputs) energy optimization of filtration and camera-based water quality monitoring.

## License

Released under the MIT License. See the `LICENSE` file.

## Acknowledgments

Special thanks to the University of Helsinki and Reaktor for the inspirational courses "Elements of AI" and "Building AI": [https://buildingai.elementsofai.com](https://buildingai.elementsofai.com)

* Do not use code, images or data from others without permission.
* When you have permission to use other people's materials, always mention the original creator and the open source / Creative Commons licence they used.

Example: [Sleeping Cat on Her Back by Umberto Salvagnin](https://commons.wikimedia.org/wiki/File:Sleeping_cat_on_her_back.jpg) / [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)
