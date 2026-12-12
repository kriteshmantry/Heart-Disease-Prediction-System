"""The illustrative ECG is drawn to scale: beat spacing follows the heart rate, the ST level follows ST depression."""
import pytest

from src.ecg import beat, exercise_shape, strip_svg, trace


@pytest.mark.parametrize("bpm", [60, 150, 220])
def test_beats_are_spaced_by_heart_rate(bpm):
    _, segs = trace(bpm)
    starts = [s[0][0] for s in segs]
    assert all(b - a == pytest.approx(1500 / bpm) for a, b in zip(starts, starts[1:]))   # 25 mm/s × 60 s / bpm


@pytest.mark.parametrize("slope, j_offset", [(0, -0.8), (1, 0.0), (2, 0.8)])
def test_st_segment_ends_at_the_depression_and_slopes_the_right_way(slope, j_offset):
    _, seg = beat(0, **exercise_shape(oldpeak=1.5, slope=slope, restecg=0))
    (_, j), (_, end) = seg
    assert end == pytest.approx(-1.5)          # 1.5 mm below the baseline = 0.15 mV
    assert j - end == pytest.approx(j_offset)  # upsloping starts lower, downsloping starts higher


def test_beat_returns_to_baseline():
    pts, _ = beat(0, st=-2.0, slope=2)
    assert pts[0][1] == 0 and pts[-1][1] == pytest.approx(0)


def test_svg_highlights_the_st_segment_only_when_asked():
    assert 'stroke="#c41e3a"' in strip_svg(150, highlight_st=True, st=-1.0)
    assert 'stroke="#c41e3a"' not in strip_svg(75)
