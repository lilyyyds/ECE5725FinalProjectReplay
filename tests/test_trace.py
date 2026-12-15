"""Traced mode: the measured pen path is matched onto the ink, so order comes from the measurement."""
import cv2
import numpy as np

from smart_note.replay.trace import trace, global_offset


def _write(strokes, rate=125., speed=150., shape=(240, 320)):
    """Ink mask and timed tip samples for pen-down strokes joined by pen-up moves."""
    mask = np.zeros(shape, np.uint8)
    t, xy, now = [], [], 0.
    for stroke in strokes:
        stroke = np.asarray(stroke, float)
        cv2.polylines(mask, [np.int32(stroke)], False, 1, 2)
        if xy:  # pen up: straight to the next stroke, fast
            a, b = np.array(xy[-1]), stroke[0]
            n = max(2, int(np.linalg.norm(b - a) / 900. * rate))
            for k in range(1, n):
                now += 1 / rate
                t.append(now)
                xy.append(a + (b - a) * k / n)
        for a, b in zip(stroke[:-1], stroke[1:]):
            n = max(2, int(np.linalg.norm(b - a) / speed * rate))
            for k in range(n):
                now += 1 / rate
                t.append(now)
                xy.append(a + (b - a) * k / n)
    return mask > 0, np.array(t), np.array(xy)


def _measured(t, xy, seed=0):
    """LED-like error: a slow 12 px drift plus 3 px noise."""
    rng = np.random.default_rng(seed)
    drift = np.column_stack([12 * np.sin(t / 3.), 8 * np.cos(t / 2.)])
    return xy + drift + rng.normal(0, 3, xy.shape)


STEM = [(160, 60), (160, 180)]
BAR = [(110, 60), (210, 60)]


def _order(times, region_a, region_b):
    a = np.median(times[region_a & np.isfinite(times)])
    b = np.median(times[region_b & np.isfinite(times)])
    return a < b


def test_the_same_t_replays_in_the_order_it_was_written():
    for strokes, stem_first in (([STEM, BAR], True), ([BAR, STEM], False)):
        mask, t, xy = _write(strokes)
        times, info, _ = trace(t, _measured(t, xy), mask)
        stem = np.zeros_like(mask)
        stem[90:180, 150:170] = True
        bar = np.zeros_like(mask)
        bar[55:66, 110:140] = True
        bar |= np.zeros_like(mask)
        assert _order(times, stem & mask, bar & mask) == stem_first, info
        assert info['reached_fraction'] > .6


def test_each_stroke_is_drawn_continuously_along_its_direction():
    stroke = [(40, 120), (140, 100), (260, 130)]
    mask, t, xy = _write([stroke])
    times, info, _ = trace(t, _measured(t, xy, 1), mask)
    ys, xs = np.nonzero(mask & np.isfinite(times))
    # Left to right, as written: time rises with x along the stroke.
    assert np.corrcoef(xs, times[ys, xs])[0, 1] > .95


def test_a_fast_sweep_before_writing_is_not_writing():
    # Bringing the pen in sweeps right to left over where a line will be written;
    # the line itself is then written left to right.
    line = np.array([(60, 150), (280, 150)], float)
    mask = np.zeros((240, 320), np.uint8)
    cv2.polylines(mask, [np.int32(line)], False, 1, 2)
    sweep = np.column_stack([np.linspace(300, 40, 54), np.full(54, 150.)])     # 1200 px/s at 640 wide, like take 021
    back = np.column_stack([np.linspace(40, 60, 5), np.full(5, 150.)])
    write = np.column_stack([np.linspace(60, 280, 180), np.full(180, 150.)])  # 150 px/s
    xy = np.r_[sweep, back, write]
    t = np.arange(len(xy)) / 125.
    times, info, _ = trace(t, _measured(t, xy, 2), mask > 0)
    ys, xs = np.nonzero(mask)
    assert np.corrcoef(xs, times[ys, xs])[0, 1] > .9, info


def test_global_offset_finds_the_led_to_tip_shift():
    mask, t, xy = _write([STEM, BAR])
    offset, fraction = global_offset(xy - (-45, 25), mask)
    assert np.allclose(offset, (-45, 25), atol=3) and fraction > .8
