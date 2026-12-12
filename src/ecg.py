"""Illustrative ECG strips drawn to scale on ECG paper (25 mm/s, 10 mm/mV) from the form's values.

They show what the values mean. They are drawings, not recordings: never present them as a patient's real ECG.
"""
import math

MM_PER_SECOND = 25
REST_BPM = 75                          # the data has no resting heart rate, so the rest strip uses a typical one
WIDTH, TOP, BOTTOM = 100, 20, -10      # strip in mm: 4 seconds wide, 3 mV tall
QRS, MIN_GAP, OTHER = 2.3, 1.0, 10.0   # mm: QRS width, shortest gap between beats, P + PR + ST + T at rest
PAPER, MINOR, MAJOR, INK, RED, MUTED = "#fdf6f3", "#f7ddd7", "#efbcb3", "#1a2238", "#c41e3a", "#5b6275"


def _wave(x0, width, start, end, amp, n=10):
    """A smooth bump of height amp that drifts from level start to level end."""
    return [(x0 + width * i / n, start + (end - start) * i / n + amp * math.sin(math.pi * i / n))
            for i in range(1, n + 1)]


def beat(x0, st=0.0, slope=1, r=10.0, s=-2.5, t=3.0, scale=1.0):
    """One beat from x0 on the baseline, as (x, y) points in mm with y up.

    st is the ST level 80 ms after the QRS (negative means depression). slope uses the form's codes:
    0 upsloping, 1 flat, 2 downsloping. scale < 1 shortens everything but the QRS, as at fast heart rates.
    Returns the beat's points and its ST segment (start and end point).
    """
    pts = [(x0, 0.0)] + _wave(x0, 2.5 * scale, 0, 0, 1.5)          # P wave
    x = x0 + 4.0 * scale                                             # end of the PR segment
    j = st + {0: -0.8, 1: 0.0, 2: 0.8}[slope]                        # J point: below, level with, or above the ST level
    pts += [(x, 0.0), (x + 0.4, -1.0), (x + 1.0, r), (x + 1.7, min(s, j - 1)), (x + QRS, j)]   # Q, R, S, J
    seg = [(x + QRS, j), (x + QRS + 2.0 * scale, st)]
    pts += [seg[1]] + _wave(seg[1][0], 4.0 * scale, st, 0.0, t)     # ST segment, then the T wave back to baseline
    return pts, seg


def trace(bpm, **shape):
    """A 1 mV calibration pulse, then beats every 60/bpm seconds across the strip."""
    rr = 60 / bpm * MM_PER_SECOND
    scale = min(1.0, (rr - QRS - MIN_GAP) / OTHER)
    pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 10.0), (6.0, 10.0), (6.0, 0.0)]
    segs, x = [], 8.0
    while x < WIDTH:
        b, seg = beat(x, scale=scale, **shape)
        pts += b
        segs.append(seg)
        x += rr
    return pts, segs


def strip_svg(bpm, highlight_st=False, **shape) -> str:
    """The strip as an SVG string, on pink ECG paper: 1 mm minor squares, 5 mm major squares."""
    h = TOP - BOTTOM
    xy = lambda pts: " ".join(f"{x:.2f},{TOP - y:.2f}" for x, y in pts)
    lines = lambda keep: (" ".join(f"M{i},0V{h}" for i in range(WIDTH + 1) if keep(i)) + " "
                          + " ".join(f"M0,{i}H{WIDTH}" for i in range(h + 1) if keep(i)))
    pts, segs = trace(bpm, **shape)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {h}" width="{WIDTH * 6}" height="{h * 6}">',
        f'<rect width="{WIDTH}" height="{h}" fill="{PAPER}"/>',
        f'<path d="{lines(lambda i: i % 5)}" stroke="{MINOR}" stroke-width="0.1"/>',
        f'<path d="{lines(lambda i: i % 5 == 0)}" stroke="{MAJOR}" stroke-width="0.2"/>',
    ]
    if highlight_st and shape.get("st", 0):   # dashed baseline, so the ST shift is visible against it
        parts.append(f'<path d="M0,{TOP}H{WIDTH}" stroke="{MUTED}" stroke-width="0.15" stroke-dasharray="1 0.8"/>')
    parts.append(f'<polyline points="{xy(pts)}" fill="none" stroke="{INK}" stroke-width="0.35" '
                 'stroke-linejoin="round" stroke-linecap="round"/>')
    if highlight_st:
        parts += [f'<polyline points="{xy(seg)}" fill="none" stroke="{RED}" stroke-width="0.8" stroke-linecap="round"/>'
                  for seg in segs]
    return "".join(parts) + "</svg>"


def rest_shape(restecg: int) -> dict:
    """Resting ECG finding (form codes) to wave shape."""
    return {0: {}, 1: {"st": -0.5, "t": -2.0}, 2: {"r": 17.0, "s": -7.0}}[restecg]


def exercise_shape(oldpeak: float, slope: int, restecg: int) -> dict:
    """ST depression and slope at peak exercise. A thickened heart wall (LVH) keeps its tall spikes."""
    lvh = {k: v for k, v in rest_shape(restecg).items() if k in ("r", "s")}
    return {"st": -oldpeak, "slope": slope, **lvh}


REST_TEXT = {0: "a normal trace",
             1: "an ST-T wave abnormality, so the ST segment sits slightly low and the T wave is upside down",
             2: "left ventricular hypertrophy, so the spikes are extra tall from a thickened heart wall"}
SLOPE_TEXT = {0: "upsloping", 1: "flat", 2: "downsloping"}


def strips(p: dict) -> list[dict]:
    """The two strips for a patient (form codes), each with a caption saying what it shows. Used by the app and the API."""
    d = p["oldpeak"]
    level = "on the baseline" if d == 0 else f"{abs(d):.1f} mm {'below' if d > 0 else 'above'} the dashed baseline"
    return [
        {"title": "At rest", "svg": strip_svg(REST_BPM, **rest_shape(p["restecg"])),
         "caption": f"At rest: {REST_TEXT[p['restecg']]}. Drawn at {REST_BPM} bpm, because the data has no resting "
                    "heart rate."},
        {"title": "At peak exercise",
         "svg": strip_svg(p["thalach"], highlight_st=True, **exercise_shape(d, p["slope"], p["restecg"])),
         "caption": f"At peak exercise: {p['thalach']} bpm. The ST segment (red) is {level} and "
                    f"{SLOPE_TEXT[p['slope']]}."},
    ]
