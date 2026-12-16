import csv

import numpy as np
import pytest

from smart_note.replay.imu_path import LEGEND, ImuPath, load_path, plane_view, positions, writing_window


def write_path(path, t, p_m, active, linear=None):
    names = ['linear_m_s2', 'gyro_rad_s', 'velocity_m_s', 'position_m']
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['timestamp_ns', *[f'{n}_{a}' for n in names for a in 'xyz'], 'pen_candidate', 'active'])
        for i, stamp in enumerate(t):
            accel = [0.]*3 if linear is None else list(linear[i])
            writer.writerow([round(stamp*1e9), *accel, *[0.]*6, *p_m[i], -1, int(active[i])])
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
    t, p, clock = load_path(path)
    assert t[0] == 0 and np.allclose(p[0], 0) and clock[0] == pytest.approx(.4)
    assert t[-1] == pytest.approx(2.4, abs=.02)             # 0.5..2.5 s, 0.1 s before and 0.3 s after
    assert np.ptp(p[:, 0]) == pytest.approx(4, abs=.05) and np.ptp(p[:, 1]) == pytest.approx(4, abs=.05)


def test_path_is_cut_to_the_writing_on_the_camera_clock(tmp_path):
    path, _ = circle(tmp_path)
    report = dict(traced=dict(start_s=1., end_s=2.), sync=dict(first_imu_minus_camera_ms=-200.))
    assert writing_window(report) == (1., 2.)
    t, _, _ = load_path(path, report)
    # Camera started 0.2 s after the IMU's first sample: writing is 1.2..2.2 s on the IMU clock.
    assert t[-1] == pytest.approx(1.4, abs=.02)
    fused = dict(fusion=dict(start_s=1., span_s=.5))
    assert writing_window(fused) == (1., 1.5) and writing_window({}) is None


def test_auto_plane_is_seen_from_above_on_a_table_and_upright_on_a_wall(tmp_path):
    flat, on_table, angle = plane_view(np.column_stack([np.cos(np.linspace(0, 6, 50)), np.sin(np.linspace(0, 6, 50)), np.zeros(50)]))
    assert np.ptp(flat, 0) == pytest.approx([2, 2], abs=.05) and on_table and angle < 1
    wall = np.column_stack([np.cos(np.linspace(0, 6, 50)), np.zeros(50), 3*np.sin(np.linspace(0, 6, 50))])
    view, on_table, angle = plane_view(wall)
    assert np.ptp(view[:, 1]) == pytest.approx(6, abs=.05)  # gravity stays 'up'
    assert not on_table and angle == pytest.approx(90, abs=1)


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


def sound_heard(during, until=3.):
    at = np.arange(0, until, .01)
    return dict(t=at, on=(at >= during[0]) & (at <= during[1]), info=dict(pen_heard=True))


def test_pen_sound_draws_the_path_thick_on_paper_and_thin_in_the_air(tmp_path):
    path, _ = circle(tmp_path)
    plain = ImuPath(path)
    assert plain.legend() == ['auto plane: table, 0 deg, 1 cm grid']
    engine = ImuPath(path)
    engine.hear(sound_heard((1., 2.)))                       # heard for 1 s of 0.4..2.8 s
    assert engine.contact is not None and .3 < engine.heard_share < .5
    assert engine.contact[np.searchsorted(engine.clock, 1.5)] and not engine.contact[np.searchsorted(engine.clock, .5)]
    assert engine.legend()[1] == 'thick = pen heard on paper'
    strong = lambda image: int((image[LEGEND:].min(axis=2) < 120).sum())   # faded in-air lines excluded
    assert strong(engine.frame(engine.duration)) < .8 * strong(plain.frame(plain.duration))
    far = ImuPath(path)
    far.hear(sound_heard((1., 1.1)))                         # a mic away from the pen hears a tap
    assert far.contact is None and far.legend()[1].startswith('mic heard') and far.legend()[1].endswith('not used')
    silent = ImuPath(path)
    silent.hear(None)
    assert silent.legend()[1] == 'no pen sound recorded'


def test_tapping_switches_the_high_pass_filter_and_drift_grows_without_it(tmp_path):
    t = np.arange(0, 6, .01)
    linear = np.column_stack([.05 + .5*np.sin(2*np.pi*t), .5*np.cos(2*np.pi*t), np.zeros_like(t)])  # circles plus bias
    path = write_path(tmp_path/'imu_filtered.csv', t, np.zeros((len(t), 3)), np.ones(len(t), bool), linear)
    engine = ImuPath(path, dict(processing=dict(highpass_hz=.15)))
    assert engine.filters == [.15, .075, .30, 0.] and engine.filter_name == 'HP 0.15 Hz'
    extents, grids = {}, {}
    for _ in engine.filters:
        engine.next_filter()
        extents[engine.filter_name], grids[engine.filter_name] = engine.extent.max(), engine.grid_cm
    assert engine.filter_name == 'HP 0.15 Hz'                # back to the recorded one
    assert extents['no high-pass'] > 5 * extents['HP 0.3 Hz']
    assert grids['no high-pass'] > grids['HP 0.3 Hz'] == 1   # a coarser grid on long drift
    stored_only = ImuPath(circle(tmp_path/'..')[0])           # no acceleration: nothing to recompute
    assert stored_only.filters == [.15]
    assert engine.legend()[-1] == 'tap: next filter'         # the hint left the Studio top bar
    assert stored_only.legend() == ['auto plane: table, 0 deg, 1 cm grid']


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
    seen, drawn, switched = [], [], []
    real_text, real_frame = pitft_ui.menu_text, imu_path.ImuPath.frame
    monkeypatch.setattr(pitft_ui, 'menu_text', lambda name, report, video=None: seen.append(name) or real_text(name, report, video))
    monkeypatch.setattr(imu_path.ImuPath, 'frame', lambda self, *a: drawn.append(1) or real_frame(self, *a))
    monkeypatch.setattr(imu_path.ImuPath, 'next_filter', lambda self: switched.append(1))
    key = lambda name: [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_1 + list(dict.fromkeys(seen)).index(name))]
    pin = lambda p: [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UNKNOWN, pin=p)]
    drawing = lambda: [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(160, 100))]
    batches = iter([lambda: pin(23), lambda: key('imu'), lambda: [], drawing, lambda: pin(23), lambda: key('photo'),
                    lambda: [], drawing, lambda: pin(17)])
    monkeypatch.setattr(pygame.event, 'get', lambda: next(batches)())
    pitft_ui.run(comparison=results)
    assert list(dict.fromkeys(seen))[-1] == 'imu'
    assert drawn
    assert switched == [1]                                   # the tap on Photo changed nothing
    assert not pygame.get_init()


def test_top_bar_tags_show_the_sensors_each_mode_uses(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    import pygame
    from smart_note.replay.pitft_ui import SENSOR_COLOURS, draw_sensors, fit_status, sensors_used
    report = dict(traced=dict(tip_source='led', mic=True), observed=dict(imu_used=True),
                  fusion=dict(method='image_imu_activity'))
    assert sensors_used('traced', report) == ['CAM', 'LED', 'MIC']
    assert sensors_used('traced', dict(traced=dict(tip_source='led_gyro', mic=True))) == ['CAM', 'LED', 'IMU', 'MIC']
    assert sensors_used('observed', report) == ['CAM', 'LED', 'IMU']
    assert sensors_used('observed', {}) == ['CAM', 'LED']
    assert sensors_used('fused', report) == ['CAM', 'IMU']                       # IMU timing only
    assert sensors_used('fused', dict(fusion=dict(method='led_gyro_tip'))) == ['CAM', 'LED', 'IMU']
    assert sensors_used('video', report) == ['CAM', 'LED']
    assert sensors_used('photo', report) == sensors_used('ocr', report) == ['CAM']
    assert sensors_used('imu', report) == ['IMU'] and sensors_used('imu', report, mic=True) == ['IMU', 'MIC']
    assert fit_status('Observed | paper 100% | IMU check 1.07', lambda text: len(text) < 25) == 'Observed | paper 100%'
    assert fit_status('Video done - Observed ready', lambda text: False) == 'Video done - Observed ready'
    pygame.init()
    try:
        bar = pygame.Surface((320, 25))
        left = draw_sensors(bar, pygame.font.Font(None, 15), ['IMU'], 316)
        assert 180 < left < 260                                  # about 100 px of tags on the right
        colours = {tuple(bar.get_at((x, y)))[:3] for x in range(320) for y in range(25)}
        assert SENSOR_COLOURS['IMU'] in colours and SENSOR_COLOURS['CAM'] not in colours
    finally:
        pygame.quit()


def test_imu_only_integrates_from_the_first_ink_not_from_the_hand_moving_in(tmp_path):
    t = np.arange(0, 4, .01)
    linear = np.zeros((len(t), 3))
    linear[(t > .5) & (t < 1.)] = [2., 0, 0]                 # the hand moving into the view,
    linear[(t > 1.) & (t < 1.5)] = [-1.6, 0, 0]              # with 0.2 m/s left as drift
    write = (t >= 2.) & (t <= 3.)
    linear[write, 1] = .005 * (2*np.pi)**2 * np.cos(2*np.pi*(t[write] - 2))   # writing: 1 cm back and forth
    path = write_path(tmp_path/'imu_filtered.csv', t, np.zeros((len(t), 3)), np.ones(len(t), bool), linear)
    report = dict(traced=dict(start_s=2., end_s=3.), sync=dict(first_imu_minus_camera_ms=0.))
    engine = ImuPath(path, report)
    assert engine.clock[0] == pytest.approx(1.9, abs=.011)
    engine.show_filter(engine.filters.index(0.))             # no high-pass: nothing hides a carried velocity
    # From rest at the first ink: the approach's leftover 0.2 m/s (22 cm over the
    # writing if integrated from the start of the take) leaves no drift.
    assert np.ptp(engine.xy, 0).max() < 3
    whole = positions(engine._all_t, engine._linear, 0.)[engine._keep]
    assert np.ptp(whole[:, 0]) > 15


def test_a_take_with_only_imu_data_opens_on_imu_only(tmp_path, monkeypatch):
    """A standalone IMU recording (no camera): no photo or text to list, and the
    stated writing window replaces Traced's or Fused's."""
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER', 'dummy')
    import json
    import pygame
    from smart_note.replay import pitft_ui
    circle(tmp_path)
    report = dict(preferred_mode='imu', writing_window_s=[1., 2.], sync=dict(first_imu_minus_camera_ms=0.),
                  imu=dict(actual_hz=100.))
    (tmp_path/'quality.json').write_text(json.dumps(report))
    assert writing_window(report) == (1., 2.)
    assert load_path(tmp_path/'imu_filtered.csv', report)[0][-1] == pytest.approx(1.4, abs=.02)   # 0.9..2.3 s
    seen = []
    real = pitft_ui.menu_text
    monkeypatch.setattr(pitft_ui, 'menu_text', lambda name, report, video=None: seen.append(name) or real(name, report, video))
    tap = lambda x, y: pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x, y))
    pin = lambda p: pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UNKNOWN, pin=p)
    batches = iter([[], [tap(50, 190)], [], [pin(17)]])
    monkeypatch.setattr(pygame.event, 'get', lambda: next(batches))
    pitft_ui.run(comparison=tmp_path, menu=pitft_ui.DEMO_MODES)
    assert list(dict.fromkeys(seen)) == ['imu'] and not pygame.get_init()
