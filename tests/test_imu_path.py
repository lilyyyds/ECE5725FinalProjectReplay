import csv

import numpy as np
import pytest

from smart_note.replay.imu_path import ImuPath, load_path, plane_view, writing_window


def write_path(path, t, p_m, active):
    names = ['linear_m_s2', 'gyro_rad_s', 'velocity_m_s', 'position_m']
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['timestamp_ns', *[f'{n}_{a}' for n in names for a in 'xyz'], 'pen_candidate', 'active'])
        for i, stamp in enumerate(t):
            writer.writerow([round(stamp*1e9), *[0.]*9, *p_m[i], -1, int(active[i])])
    return path


def circle(tmp_path, plane='xy', moving=(.5, 2.5)):
    t = np.arange(0, 3, .01)
    angle = 2*np.pi*np.clip((t - moving[0]) / (moving[1] - moving[0]), 0, 1)
    a, b = .02*np.cos(angle) - .02, .02*np.sin(angle)       # 2 cm radius, starts at 0
    zero = np.zeros_like(t)
    p = np.column_stack([a, b, zero] if plane == 'xy' else [a, zero, b])
    active = (t >= moving[0]) & (t <= moving[1])
    return write_path(tmp_path/'imu_filtered.csv', t, p, active), t


def test_path_keeps_the_moving_samples_in_cm(tmp_path):
    path, _ = circle(tmp_path)
    t, p = load_path(path)
    assert t[0] == 0 and np.allclose(p[0], 0)
    assert t[-1] == pytest.approx(2.6, abs=.02)             # 0.5..2.5 s padded 0.3 s
    assert np.ptp(p[:, 0]) == pytest.approx(4, abs=.05) and np.ptp(p[:, 1]) == pytest.approx(4, abs=.05)


def test_path_is_cut_to_the_writing_on_the_camera_clock(tmp_path):
    path, _ = circle(tmp_path)
    report = dict(traced=dict(start_s=1., end_s=2.), sync=dict(first_imu_minus_camera_ms=-200.))
    assert writing_window(report) == (1., 2.)
    t, _ = load_path(path, report)
    # Camera started 0.2 s after the IMU's first sample: writing is 1.2..2.2 s on the IMU clock.
    assert t[-1] == pytest.approx(1.6, abs=.02)
    fused = dict(fusion=dict(start_s=1., span_s=.5))
    assert writing_window(fused) == (1., 1.5) and writing_window({}) is None


def test_auto_plane_is_seen_from_above_on_a_table_and_upright_on_a_wall(tmp_path):
    flat = plane_view(np.column_stack([np.cos(np.linspace(0, 6, 50)), np.sin(np.linspace(0, 6, 50)), np.zeros(50)]))
    assert np.ptp(flat, 0) == pytest.approx([2, 2], abs=.05)
    wall = np.column_stack([np.cos(np.linspace(0, 6, 50)), np.zeros(50), 3*np.sin(np.linspace(0, 6, 50))])
    view = plane_view(wall)
    assert np.ptp(view[:, 1]) == pytest.approx(6, abs=.05)  # gravity stays 'up'


def test_replay_draws_the_path_as_time_passes(tmp_path):
    path, _ = circle(tmp_path)
    engine = ImuPath(path)
    inked = lambda image: int((image.min(axis=2) < 200).sum())
    start, half, done = engine.frame(0.), engine.frame(engine.duration/2), engine.frame(engine.duration)
    assert inked(start) < inked(half) < inked(done)
    red = (done[:, :, 2] > 180) & (done[:, :, 1] < 80) & (done[:, :, 0] < 80)
    assert red.any() and not ((half[:, :, 2] > 180) & (half[:, :, 1] < 80) & (half[:, :, 0] < 80)).any()
    engine.restart()
    engine.advance(engine.duration + 1)
    assert engine.position == engine.duration and not engine.playing


def test_studio_lists_imu_only_and_switches_to_the_photo_from_it(tmp_path, monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER', 'dummy')
    import pygame
    from smart_note.replay import imu_path, pitft_ui
    from smart_note.session import process
    from smart_note.tracking.demo import make_ink_demo
    make_ink_demo(tmp_path/'demo')
    results = tmp_path/'results'
    process(tmp_path/'demo'/'capture', results, ocr='off')
    (results/'imu_filtered.csv').unlink(missing_ok=True)
    circle(results)
    seen, drawn = [], []
    real_text, real_frame = pitft_ui.menu_text, imu_path.ImuPath.frame
    monkeypatch.setattr(pitft_ui, 'menu_text', lambda name, report, video=None: seen.append(name) or real_text(name, report, video))
    monkeypatch.setattr(imu_path.ImuPath, 'frame', lambda self, *a: drawn.append(1) or real_frame(self, *a))
    key = lambda name: [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_1 + list(dict.fromkeys(seen)).index(name))]
    pin = lambda p: [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UNKNOWN, pin=p)]
    batches = iter([lambda: pin(23), lambda: key('imu'), lambda: [], lambda: pin(23), lambda: key('photo'),
                    lambda: [], lambda: pin(17)])
    monkeypatch.setattr(pygame.event, 'get', lambda: next(batches)())
    pitft_ui.run(comparison=results)
    assert list(dict.fromkeys(seen))[-1] == 'imu'
    assert drawn
    assert not pygame.get_init()
