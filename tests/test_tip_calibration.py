import csv
import json

import cv2
import numpy as np
import pytest

from smart_note import tip_calibration as tc

DOT = np.array([300., 220.])
OFFSET = np.array([-60., -25.])
GAIN = np.array([[80., 10.], [-5., 70.]])
UP = np.array([.3, -.2, .93]) / np.linalg.norm([.3, -.2, .93])


def tilt(t, amount=1.):
    return amount * np.column_stack([.25 * np.sin(2 * np.pi * .7 * t), .2 * np.cos(2 * np.pi * .5 * t)])


def make_session(folder, gain=GAIN, dots=(DOT,), rock=1., noise=1., seed=0):
    rng = np.random.default_rng(seed)
    folder.mkdir()
    page = np.full((480, 640), 200, np.uint8)
    cv2.imwrite(str(folder / 'page_before.png'), page)
    after = page.copy()
    for dot in dots:
        cv2.circle(after, tuple(int(v) for v in dot), 2, 60, -1)
    cv2.imwrite(str(folder / 'page_after.png'), after)
    (folder / 'metadata.json').write_text(json.dumps(dict(page_before='page_before.png',
                                                          page_after='page_after.png')))
    basis = tc._basis(UP)
    t = np.arange(0, 5, 1 / 24.)
    angles = tilt(t, rock)
    led = DOT - OFFSET - angles @ gain.T + rng.normal(0, noise, (len(t), 2))
    away = (t < .9) | (t > 4.1)
    led[away] = [560., 420.]
    with open(folder / 'led.csv', 'w', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(['timestamp_ns', 'x_px', 'y_px', 'status'])
        for i, (stamp, (x, y)) in enumerate(zip(t, led)):
            if i % 7 == 3:
                out.writerow([int(stamp * 1e9), '', '', 'lost'])
            else:
                out.writerow([int(stamp * 1e9), f'{x:.2f}', f'{y:.2f}', 'ok'])
    (folder / 'imu').mkdir()
    ti = np.arange(-.2, 5.2, 1 / 200.)
    g = UP + tilt(ti, rock) @ basis
    g = 9.81 * g / np.linalg.norm(g, axis=1, keepdims=True) + rng.normal(0, .05, (len(ti), 3))
    with open(folder / 'imu' / 'imu.csv', 'w', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(['timestamp_ns', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
        for stamp, row in zip(ti, g):
            out.writerow([int((stamp + .2) * 1e9) - int(.2e9), *row, 0, 0, 0])
    return folder


def test_pivot_recovers_dot_offset_and_tilt_gain(tmp_path):
    session = make_session(tmp_path / 'cal')
    result = tc.calibrate_session(session)
    assert np.allclose(result['dot_px'], DOT, atol=.5)
    assert result['use_tilt']
    assert np.allclose(result['gain_px_per_rad'], GAIN, rtol=.15, atol=6)
    # The constant is the offset at the median rocking tilt; predictions must match.
    times = np.linspace(1.3, 3.7, 30)
    predicted = tc.offsets_at(result, session, times, 0.)
    assert np.abs(predicted - (OFFSET + tilt(times) @ GAIN.T)).max() < 3
    assert result['heldout_error_px']['tilt'] < .5 * result['heldout_error_px']['constant']
    assert 'Tip offset' in tc.summary(result)


def test_offset_independent_of_tilt_keeps_a_constant(tmp_path):
    result = tc.calibrate_session(make_session(tmp_path / 'cal', gain=np.zeros((2, 2)), noise=3.))
    assert not result['use_tilt']
    assert np.allclose(result['offset_px'], OFFSET, atol=1.5)


def test_constant_offset_without_imu_data(tmp_path):
    import shutil
    session = make_session(tmp_path / 'cal', gain=np.zeros((2, 2)))
    shutil.rmtree(session / 'imu')
    result = tc.calibrate_session(session)
    assert result['rocking_deg'] is None and not result['use_tilt']
    assert np.allclose(result['offset_px'], OFFSET, atol=1.5)
    assert 'no IMU data' in tc.summary(result)
    assert np.allclose(tc.offsets_at(result, session, np.array([1., 2.]), 0.), [OFFSET] * 2, atol=1.5)


def test_tip_survives_flaky_imu_reads(tmp_path):
    from smart_note.capture.record_video import TipCapture
    blank, dotted, _ = _pages()

    class Flaky(FlatReader):
        count = 0

        def read(self):
            Flaky.count += 1
            if Flaky.count % 4 == 0:
                raise OSError('[Errno 121] Remote I/O error')
            return super().read()

    class Dead:
        def __init__(self):
            raise OSError('[Errno 121] Remote I/O error')

    import time
    for reader, has_imu in ((Flaky, True), (Dead, False)):
        tip = TipCapture(tmp_path / reader.__name__, reader=reader)
        tip.press()
        for _ in range(10):
            tip.frame(blank, None)
        start = time.monotonic()
        while time.monotonic() - start < 2.6:
            tip.frame(dotted, tuple(DOT - OFFSET))
            time.sleep(1 / 30)
        tip.press()
        for _ in range(10):
            tip.frame(dotted, None)
        assert tip.label().startswith('TIP OK'), tip.label()
        assert tip.label().endswith('(no IMU)') != has_imu
        assert tip.read_errors > 0


def test_rejects_missing_or_ambiguous_dot(tmp_path):
    session = make_session(tmp_path / 'none', dots=())
    with pytest.raises(ValueError, match='No new dot'):
        tc.calibrate_session(session)
    session = make_session(tmp_path / 'two', dots=(DOT, DOT + [150, 60]))
    with pytest.raises(ValueError, match='More than one'):
        tc.calibrate_session(session)


def test_saved_calibration_is_found_from_a_recording(tmp_path):
    result = tc.calibrate_session(make_session(tmp_path / 'cal'))
    tc.save(result, tmp_path / tc.FILE)
    recording = make_session(tmp_path / 'writing_000001')
    loaded = tc.load(recording)
    assert loaded['offset_px'] == result['offset_px']
    times = np.array([1., 2., 3.])
    offsets = tc.offsets_at(loaded, recording, times, 0.)
    expected = OFFSET + tilt(times) @ GAIN.T
    assert np.abs(offsets - expected).max() < 6
    # A calibration stored with the recording wins over the shared one.
    tc.save(dict(result, offset_px=[1., 2.], use_tilt=False), recording / tc.FILE)
    assert tc.load(recording)['offset_px'] == [1., 2.]
    assert np.allclose(tc.offsets_at(tc.load(recording), recording, times, 0.), [[1, 2]] * 3)


def test_no_calibration_without_a_file(tmp_path):
    (tmp_path / 'writing_000001').mkdir()
    assert tc.load(tmp_path / 'writing_000001') is None


def test_observed_offset_vote_prefers_the_calibrated_offset():
    from smart_note.replay.observed import PARAMS, fit_offsets
    t = np.arange(0, 3, 1 / 24.)
    led = np.column_stack([t, 100 + 60 * t, 200 + 10 * np.sin(3 * t)])
    near, far = np.array([-6., 4.]), np.array([-70., -60.])
    xy, lower, upper = [], [], []
    for stamp, x, y in led:
        for offset in (near, far):
            xy.append([x, y] + offset)
            lower.append(stamp - .02)
            upper.append(stamp + .02)
    xy, lower, upper = np.array(xy), np.array(lower), np.array(upper)
    params = dict(PARAMS, offset_prior_sigma_px=40.)
    _, offsets = fit_offsets(led, lower, upper, xy, params)
    assert np.abs(np.median(offsets, axis=0) - near).max() <= 8


class FlatReader:
    def read(self):
        return (*(9.81 * UP + np.random.normal(0, .02, 3)), 0., 0., 0.)

    def close(self):
        pass


def _pages():
    blank = np.full((480, 640, 3), 200, np.uint8)
    dotted = blank.copy()
    cv2.circle(dotted, (300, 220), 2, (60, 60, 60), -1)
    with_pen = dotted.copy()
    cv2.line(with_pen, (300, 220), (420, 330), (40, 40, 50), 14)       # pen and hand still on the page
    cv2.circle(with_pen, (460, 360), 45, (120, 140, 170), -1)
    return blank, dotted, with_pen


def test_tip_button_waits_for_a_clear_view_at_both_presses(tmp_path):
    import time
    from smart_note.capture.record_video import TipCapture
    blank, dotted, with_pen = _pages()
    pen_lying = blank.copy()
    cv2.line(pen_lying, (380, 300), (560, 330), (40, 40, 50), 14)
    led = tuple(DOT - OFFSET)
    tip = TipCapture(tmp_path / 'data', reader=FlatReader)
    # First press while the pen still lies in view, as it often does.
    tip.press()
    for _ in range(20):
        tip.frame(pen_lying, led)
    assert tip.label() == 'TIP | Pen out of view first'
    for _ in range(10):
        tip.frame(blank, None)
    assert tip.label().endswith('Dot, rock, take pen away')
    start = time.monotonic()
    while time.monotonic() - start < 2.6:      # the user takes as long as they need
        tip.frame(with_pen, led)
        time.sleep(1 / 30)
    # Second press with the pen still on the page: nothing is photographed yet.
    tip.press()
    for _ in range(20):
        tip.frame(with_pen, None)              # LED hidden by the hand, pen still there
        tip.frame(dotted, led)
    assert tip.active and tip.label() == 'TIP | Move hand and pen out of view'
    for _ in range(10):
        tip.frame(dotted, None)
    assert not tip.active
    assert tip.label().startswith('TIP OK'), tip.label()
    saved = json.loads((tmp_path / 'data' / tc.FILE).read_text())
    assert np.allclose(saved['offset_px'], OFFSET, atol=1)
    take = tmp_path / 'data' / saved['source']
    assert tc.calibrate_session(take)['offset_px'] == saved['offset_px']


def test_one_press_is_enough_the_pen_leaving_ends_it(tmp_path):
    import time
    from smart_note.capture.record_video import TipCapture
    blank, dotted, with_pen = _pages()
    tip = TipCapture(tmp_path / 'data', reader=FlatReader)
    tip.press()
    for _ in range(40):                        # clean page, no pen yet: must not finish
        tip.frame(blank, None)
    assert tip.label().endswith('take pen away')
    start = time.monotonic()
    while time.monotonic() - start < 2.4:
        tip.frame(with_pen, tuple(DOT - OFFSET))
        time.sleep(1 / 30)
    for _ in range(6):                         # LED briefly hidden while rocking: keep going
        tip.frame(with_pen, None)
        tip.frame(with_pen, tuple(DOT - OFFSET))
    assert tip.active
    for _ in range(14):                        # pen taken away, view still
        tip.frame(dotted, None)
    assert not tip.active
    assert tip.label().startswith('TIP OK'), tip.label()


def test_tip_button_reports_a_missing_dot(tmp_path):
    from smart_note.capture.record_video import TipCapture
    blank, _, _ = _pages()
    tip = TipCapture(tmp_path, reader=FlatReader)
    tip.press()
    for _ in range(10):
        tip.frame(blank, None)
    tip.frame(blank, (10., 10.))
    tip.press()
    for _ in range(10):
        tip.frame(blank, None)
    assert tip.label() == 'TIP failed | No new dot found'
    assert not (tmp_path / tc.FILE).exists()


def test_hand_left_in_the_photo_is_named_as_such():
    blank, _, with_pen = _pages()
    gray = lambda image: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    with pytest.raises(ValueError, match='Hand or pen still'):
        tc.find_dot(gray(blank), gray(with_pen))


def test_dot_found_despite_exposure_shadow_and_a_hand_elsewhere():
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:480, :640]
    paper = 200 + rng.normal(0, 1.5, (480, 640))
    before = paper.copy()
    after = paper * .82                                         # auto exposure went darker
    after *= 1 - .35 * np.exp(-((xx - 380) ** 2 + (yy - 330) ** 2) / (2 * 90. ** 2))  # arm shadow
    cv2.circle(after, (300, 220), 2, 50, -1)                    # the dot
    cv2.circle(after, (600, 60), 50, 90, -1)                    # a hand at the edge of the view
    led = np.array([[300 + 60 + 15 * np.cos(a), 220 + 25 + 15 * np.sin(a)] for a in np.linspace(0, 6, 40)])
    dot = tc.find_dot(before.astype(np.float32), after.astype(np.float32), led)
    assert np.allclose(dot, [300, 220], atol=1)


def test_tip_key_and_touch_button():
    import pygame as pg
    from types import SimpleNamespace
    from smart_note.capture.record_video import guided_input

    def run(event, tip=True, ready=True):
        return guided_input(SimpleNamespace(events=lambda size: [event]), (320, 240), ready, False, True, tip)
    assert run(pg.event.Event(pg.KEYDOWN, key=pg.K_UNKNOWN, pin=27)) == ('tip', False)
    assert run(pg.event.Event(pg.KEYDOWN, key=pg.K_UNKNOWN, pin=27), tip=False) == (None, True)
    assert run(pg.event.Event(pg.KEYDOWN, key=pg.K_UNKNOWN, pin=27), ready=False) == (None, True)
    # Four buttons: Start, CAL, TIP, Cancel.
    assert run(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=(200, 220)))[0] == 'tip'
    assert run(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=(120, 220)))[0] == 'cal'
    assert run(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=(300, 220)))[0] == 'cancel'
