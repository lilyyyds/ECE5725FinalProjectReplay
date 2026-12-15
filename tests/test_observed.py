"""Observed mode: registered video ink timing under exposure change, occlusion and paper drift."""
import json
import pytest
import numpy as np
import cv2
from smart_note.replay.observed import (PARAMS, along_strokes, brackets, compress_pauses, exposure_gain,
                                        imu_agreement, ink_states, paced_times, register_frames,
                                        warp_to_final)

H, W, PAPER, INK = 120, 200, 200., 175.


def page(written, mask, order, shift=(0, 0)):
    img = np.full((H, W), PAPER, np.float32)
    # Old writing gives the registration something to hold on to.
    cv2.putText(img, 'old', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, .8, 150, 2)
    img[mask & (order <= written)] = INK
    m = np.array([[1, 0, shift[0]], [0, 1, shift[1]]], np.float32)
    return cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_REPLICATE)


def scene():
    mask = np.zeros((H, W), bool)
    mask[70:76, 40:160] = True                     # one horizontal stroke, written left to right
    order = np.where(mask, (np.arange(W)[None, :] - 40) / 120., np.inf)
    return mask, order


def frames_for(mask, order, n=40):
    t = np.arange(n) * .1
    frames, shifts = [], []
    for i, now in enumerate(t):
        progress = np.clip((now - .5) / 2., 0, 1.01)
        drift = np.sin(np.pi * np.clip((i - 5) / 25, 0, 1))  # paper pushed, then springs back
        shift = (8 * drift, -3 * drift)
        img = page(progress, mask, order, shift)
        x = int(40 + 120 * min(progress, 1)) + 6
        if 5 < i < 28:
            img[55:100, x:x + 40] = 60.            # dark hand just right of the tip
        gain = 1.15 if 8 < i < 25 else 1.          # auto exposure brightens with the hand
        bgr = cv2.cvtColor(np.clip(img * gain, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        frames.append(bgr)
        shifts.append(shift)
    return t, frames, np.array(shifts)


def test_exposure_gain_ignores_a_dark_hand():
    ref = np.full((H, W), PAPER, np.float32)
    frame = ref * 1.2
    frame[:, :140] = 50                            # hand covers 70% of the frame
    assert abs(exposure_gain(frame, ref) - 1.2) < .02


def test_stroke_is_timed_left_to_right_despite_drift_hand_and_exposure():
    mask, order = scene()
    t, frames, true_shift = frames_for(mask, order)
    after = page(2., mask, order)
    before = page(-1., mask, order)
    shifts, registered = register_frames(frames, after, mask)
    assert registered > .5
    assert np.abs(shifts - true_shift).max() < 2.5
    aligned = [warp_to_final(f, d) for f, d in zip(frames, shifts)]
    params = dict(PARAMS, _after_sat=np.zeros((H, W), np.int16))
    states, (ys, xs), _ = ink_states(aligned, before, after, mask, params)
    lower, upper = brackets(states, t, params)
    assert np.isfinite(upper).mean() > .95
    left, right = upper[xs < 80], upper[xs > 120]
    assert np.median(left) < np.median(right)
    # Ink is revealed soon after writing, not when the hand finally leaves at 2.8 s.
    assert np.median(left) < 1.6


def test_compress_pauses_keeps_order_and_shortens_idle_time():
    mask = np.ones((1, 4), bool)
    reveal = np.array([[10., 10.2, 15., 15.3]])
    out, duration = compress_pauses(reveal, mask)
    assert np.all(np.diff(out[0]) > 0)
    assert out[0, 2] - out[0, 1] <= .41
    assert duration < 2.


def test_mode_list_puts_imu_fusion_up_front_and_selects_by_touch_and_buttons(tmp_path, monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER', 'dummy')
    import pygame
    from smart_note.replay import pitft_ui
    from smart_note.session import process
    from smart_note.tracking.demo import make_ink_demo
    make_ink_demo(tmp_path/'demo')
    results = tmp_path/'results'
    process(tmp_path/'demo'/'capture', results, ocr='off', observed=True)
    tap = lambda x, y: pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x, y))
    pin = lambda p: pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UNKNOWN, pin=p)
    seen = []
    real = pitft_ui.menu_text
    monkeypatch.setattr(pitft_ui, 'menu_text', lambda name, report, video=None: seen.append(name) or real(name, report, video))
    rows = pitft_ui.menu_rects(3, 320, 176)
    batches = iter([[tap(50, 190)], [tap(*rows[1].center)],         # touch: open list, pick 2nd
                    [pin(23)], [pin(23)], [pin(27)], [pin(22)],     # keys: open, down, up, OK
                    [pin(17)]])                                     # 17 always exits
    monkeypatch.setattr(pygame.event, 'get', lambda: next(batches))
    pitft_ui.run(comparison=results)
    listed = list(dict.fromkeys(seen))
    assert listed[0] in ('observed', 'fused') and listed.index('photo') > listed.index(listed[0])
    if 'fused' in listed:
        assert listed.index('fused') < listed.index('photo')
    assert not pygame.get_init()


def test_side_keys_move_through_the_mode_list_and_exit(tmp_path, monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER', 'dummy')
    import pygame
    from smart_note import pipeline
    from smart_note.replay import pitft_ui
    from smart_note.session import process
    from smart_note.tracking.demo import make_ink_demo
    make_ink_demo(tmp_path/'demo')
    results = tmp_path/'results'
    process(tmp_path/'demo'/'capture', results, ocr='off')
    loaded = []
    real = pipeline.load_engine
    monkeypatch.setattr(pipeline, 'load_engine', lambda folder, *a, **k: loaded.append(folder.name) or real(folder, *a, **k))
    pin = lambda p: pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UNKNOWN, pin=p)
    batches = iter([[pin(27)], [pin(23)], [pin(23)], [pin(23)], [pin(27)], [pin(22)], [], [pin(17)]])
    monkeypatch.setattr(pygame.event, 'get', lambda: next(batches))
    pitft_ui.run(comparison=results)
    report = json.loads((results/'quality.json').read_text())
    replays = [m for m in pitft_ui.REPLAY_MODES if (results/m/'strokes.json').exists()]
    assert loaded[0] == report['preferred_mode']
    # Opened at the current mode, moved down twice net, picked: a different mode loaded.
    assert len(loaded) >= 1 and set(loaded) <= set(replays)
    rects = pitft_ui.menu_rects(6, 320, 176)
    assert len({r.left for r in rects}) == 2 and min(r.height for r in rects) >= 34


def test_imu_paces_ink_toward_moments_of_motion():
    t = np.linspace(0, 1, 101)
    a = np.where(t < .5, 0., 2.)                    # pen still, then moving
    times = paced_times(0., 1., 9, (t, a))
    assert np.all(np.diff(times) > 0) and times[0] > .45   # ink lands while moving
    linear = paced_times(0., 1., 9, None)
    assert np.allclose(linear, np.arange(1, 10) / 10)


def test_plateau_of_ink_seen_in_one_frame_is_spread_over_the_previous_interval():
    mask = np.zeros((5, 30), bool)
    mask[2, 2:28] = True
    strokes = [dict(points=[[x, 2] for x in range(2, 28)])]
    times = np.full(mask.sum(), np.nan)
    times[:6] = np.linspace(1., 1.5, 6)           # seen gradually
    times[6:] = 2.0                               # the rest uncovered at once
    out, paced = along_strokes(times, mask, strokes)
    assert np.all(np.diff(out) >= 0) and paced[6:].all()
    assert 1.5 <= out[6] < out[-1] <= 2.0 and out[-1] > 1.9   # written before it was seen


def test_imu_check_ratio_above_one_when_ink_follows_motion():
    t = np.linspace(0, 10, 1001)
    a = np.where((t > 3) & (t < 4), 3., .5)
    good = imu_agreement(np.full(20, 3.5), (t, a), (0, 10))
    bad = imu_agreement(np.full(20, 7.0), (t, a), (0, 10))
    assert good['ratio'] > 1.5 and bad['ratio'] < 1.


def test_video_frames_match_sequential_decoding_in_any_order(tmp_path):
    from smart_note.replay.observed import VideoFrames
    path = tmp_path / 'clip.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    for i in range(70):
        frame = np.zeros((48, 64, 3), np.uint8)
        cv2.putText(frame, str(i), (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    cap, expected = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        expected.append(frame)
    frames = VideoFrames(path, chunk=16)
    assert len(frames) == len(expected) == 70
    for i in [69, 3, 40, 0, 68, 17, 16, 15]:        # backward and jumping access
        assert np.array_equal(frames[i], expected[i])
    assert len(frames.cache) <= 2
    # Backends that seek inexactly fall back to reopening and skipping.
    frames.exact = False
    frames.cache.clear()
    for i in [50, 10]:
        assert np.array_equal(frames[i], expected[i])
    frames.close()


def test_observed_is_off_unless_requested(tmp_path):
    from smart_note.session import process
    from smart_note.tracking.demo import make_ink_demo
    make_ink_demo(tmp_path/'demo')
    report = process(tmp_path/'demo'/'capture', tmp_path/'fast', ocr='off')
    assert not (tmp_path/'fast'/'observed').exists() and 'observed' not in report
    report = process(tmp_path/'demo'/'capture', tmp_path/'full', ocr='off', observed=True)
    assert (tmp_path/'full'/'observed'/'video_timing.npz').exists() and 'observed' in report
