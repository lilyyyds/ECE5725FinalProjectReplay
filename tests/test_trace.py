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


def _hover_then_write(hover_from):
    """Line B is passed over at writing speed while the pen is still in the air,
    then line A is written, then B. Returns mask, t, xy, heard, and region masks."""
    a_line = np.array([(60, 80), (260, 80)], float)
    b_line = np.array([(60, 160), (260, 160)], float)
    mask = np.zeros((240, 320), np.uint8)
    for line in (a_line, b_line):
        cv2.polylines(mask, [np.int32(line)], False, 1, 2)

    def move(p, q, speed):
        n = max(2, int(np.linalg.norm(np.subtract(q, p)) / speed * 125.))
        return np.linspace(p, q, n, endpoint=False)

    parts = [(move((hover_from, 160), (60, 160), 150.), False),      # hovering over B
             (move((60, 160), (60, 80), 900.), False),                # to A, fast
             (move((60, 80), (260, 80), 150.), True),                 # write A
             (move((260, 80), (60, 160), 900.), False),               # to B, fast
             (move((60, 160), (260, 160), 150.), True)]               # write B
    xy = np.concatenate([p for p, _ in parts])
    heard = np.concatenate([np.full(len(p), h) for p, h in parts])
    t = np.arange(len(xy)) / 125.
    a = np.zeros(mask.shape, bool)
    a[74:87, 80:240] = True
    b = np.zeros(mask.shape, bool)
    b[154:167, 80:240] = True
    return mask > 0, t, xy, heard, a & (mask > 0), b & (mask > 0)


def test_a_short_pass_over_later_ink_does_not_time_it():
    # Bringing the pen in grazes part of B; B is written later as one long run.
    mask, t, xy, _, a, b = _hover_then_write(160)
    times, info, _ = trace(t, _measured(t, xy, 3), mask)
    assert np.median(times[b & np.isfinite(times)]) > np.median(times[a & np.isfinite(times)]), info
    assert np.nanmin(np.where(b, times, np.nan)) > np.nanmedian(np.where(a, times, np.nan)), info


def test_a_silent_pass_over_later_ink_does_not_time_it():
    # The pass covers all of B, as long as writing it, so only the microphone
    # can tell them apart: the pen was not heard during the pass.
    mask, t, xy, heard, a, b = _hover_then_write(260)
    sound = np.where(heard, .85, np.nan)            # short silences carry no contact evidence
    times, info, _ = trace(t, _measured(t, xy, 4), mask, sound=sound)
    assert np.nanmin(np.where(b, times, np.nan)) > np.nanmedian(np.where(a, times, np.nan)), info


def test_ink_reached_only_while_silent_is_marked_for_the_video():
    # The silent pass covers all of B but writing reaches only its left half,
    # so the right half has no heard time: it is flagged, the rest is not.
    mask, t, xy, heard, a, b = _hover_then_write(260)
    keep = ~(heard & (xy[:, 1] > 120) & (xy[:, 0] > 150))
    t, xy, heard = t[keep], xy[keep], heard[keep]
    sound = np.where(heard, .85, np.nan)
    times, info, extra = trace(t, _measured(t, xy, 5), mask, sound=sound)
    silent = extra['silent']
    assert silent[b & (np.arange(mask.shape[1])[None, :] > 200)].mean() > .8
    assert not silent[a].any() and not silent[b & (np.arange(mask.shape[1])[None, :] < 130)].any()
    times, info, extra = trace(t, _measured(t, xy, 5), mask)      # no microphone: nothing to flag
    assert not extra['silent'].any()
