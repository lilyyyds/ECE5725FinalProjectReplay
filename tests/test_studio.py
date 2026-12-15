import json
import numpy as np
import pytest
from smart_note.session import quality, refine, process
from smart_note.tracking.demo import make_ink_demo
from smart_note.pipeline import load_engine


def test_rates_and_gap():
    stats = quality(np.array([.1, .11, .14]), 100)
    assert stats['actual_hz'] == pytest.approx(50)
    assert stats['estimated_missing_slots'] == 2
    assert stats['max_gap_ms'] == pytest.approx(30)


def test_fusion_is_local_and_uses_activity():
    times = np.array([[.1, .2, .2, .2, .2, np.inf, .2, .2, .6]])
    t = np.arange(71) / 100
    activity = np.zeros_like(t)
    activity[11:15] = 1
    early = refine(times, t, activity)
    late = refine(times, t, np.roll(activity, 5))
    assert .1 < early[0, 2] < late[0, 2] < .2
    assert np.array_equal(early[0, 5:], times[0, 5:])
    assert np.array_equal(refine(times, t, activity*0), times)
    assert np.array_equal(refine(times, t[::10], activity[::10]), times)


def test_session(tmp_path):
    make_ink_demo(tmp_path/'demo')
    src = tmp_path/'demo'/'capture'
    imu = src/'imu'
    imu.mkdir()
    meta = dict(monotonic_origin_ns=0, status='completed', requested_hz=100)
    (imu/'metadata.json').write_text(json.dumps(meta))
    (imu/'imu.csv').write_text('timestamp_ns,ax,ay,az,gx,gy,gz\n'+''.join(
        f'{i*10000000},0,0,9.81,0,0,1\n' for i in range(305)))
    out = tmp_path/'results'
    report = process(src, out)
    assert report['fusion']['method']=='image_imu_activity'
    assert report['fusion']['uses_led'] is False
    assert report['imu']['actual_hz'] == pytest.approx(100)
    assert (out/'motion.csv').exists()
    for mode in ('image','video','fused'):
        engine = load_engine(out/mode)
        assert np.array_equal(engine.frame(engine.duration)[engine.mask],engine.image[engine.mask])
    # The IMU timeline is independent of the delay in video visibility.
    image = load_engine(out/'image')
    fused = load_engine(out/'fused')
    assert np.isfinite(fused.reveal_times[fused.mask]).all()
    assert image.duration == pytest.approx(report['fusion']['span_s'])
    assert all(a[1]==pytest.approx(b[0]) for a,b in zip(image.windows,image.windows[1:]))
    meta['monotonic_origin_ns'] = 100
    (imu/'metadata.json').write_text(json.dumps(meta))
    report = process(src,tmp_path/'other')
    assert 'origin' in report['fusion']['reason']
    assert not (tmp_path/'other'/'fused').exists()


def test_guided_capture_to_comparison(tmp_path, monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER','dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER','dummy')
    import pygame
    import cv2
    from smart_note.capture import record_video
    from smart_note.cli import main

    class Camera:
        def __init__(self,*args):
            self.index = 0

        def read(self):
            self.index += 1
            frame = np.full((80,120,3), 255, np.uint8)
            cv2.putText(frame,'A',(75,55),cv2.FONT_HERSHEY_SIMPLEX,1,(25,25,25),2)
            if self.index == 1:
                assert not (tmp_path/'session').exists()
                pygame.event.post(pygame.event.Event(pygame.FINGERDOWN, x=.25, y=.9))
            if self.index >= 11:
                cv2.line(frame, (20,15), (20,60), (20,20,20), 4)
            if self.index == 11:
                pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN,button=1,pos=(80,220)))
            if self.index > 13:
                raise RuntimeError('Finish button did not stop capture')
            return frame

        def close(self):
            pass

    monkeypatch.setattr(record_video,'CameraStream',Camera)
    from smart_note.replay import pitft_ui
    opened = []
    decisions = []
    monkeypatch.setattr('smart_note.studio.review_video', lambda path,*args: decisions.append(path))
    monkeypatch.setattr(pitft_ui,'run',lambda *a,**kw:opened.append(kw))
    from smart_note.capture import record_imu
    def missing_sensor(address):
        raise OSError('Disconnected')
    monkeypatch.setattr(record_imu, 'ISM330Reader', missing_sensor)
    assert main(['studio','--with-imu','--out',str(tmp_path/'session')]) == 0
    metadata = json.loads((tmp_path/'session'/'metadata.json').read_text())
    assert metadata['frames'] == 12 and metadata['imu_status'] == 'error'
    folder = tmp_path/'session'
    before = cv2.imread(str(folder/metadata['page_before']),0)
    after = cv2.imread(str(folder/metadata['page_after']),0)
    assert before[30,20]==255 and after[30,20]==20
    assert np.array_equal(before[:,70:],after[:,70:]) and before[:,70:].min()==25
    mask = load_engine(folder/'results/image').mask
    assert mask[30,20] and not mask[:,70:].any()
    assert (tmp_path/'session'/'results'/'video'/'video_timing.npz').exists()
    assert (tmp_path/'session'/'quality.json').exists()
    assert len(opened) == 1 and decisions == [tmp_path/'session']


def test_display_switch_and_exit(tmp_path, monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER', 'dummy')
    import pygame
    from smart_note.replay import pitft_ui
    make_ink_demo(tmp_path/'demo')
    results = tmp_path/'comparison'
    process(tmp_path/'demo'/'capture', results)
    events = iter([(50,190), (160,220), (260,190)])
    def controls():
        return [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=next(events))]
    monkeypatch.setattr(pygame.event, 'get', controls)
    pitft_ui.run(comparison=results)
    assert not pygame.get_init()


def test_preview_cancel_no_files_or_imu(tmp_path, monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER','dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER','dummy')
    import pygame
    from smart_note.capture import record_video, record_imu

    class Camera:
        def __init__(self, *args):
            pass

        def read(self):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
            return np.zeros((240,320,3), np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(record_video,'CameraStream',Camera)
    monkeypatch.setattr(record_imu,'ISM330Reader',lambda address: pytest.fail('Preview opened IMU'))
    record_video.record_video(tmp_path/'session', guided=True, with_imu=True)
    assert not (tmp_path/'session').exists()


def test_touch_rotation_and_button_edges():
    from smart_note.controls import map_touch, Buttons
    assert map_touch(.25, .75, (321,241), 270) == (80,60)
    assert map_touch(.25, .75, (321,241), 90) == (240,180)
    keys = Buttons()
    assert keys.update({17}, 0) == [17]
    assert keys.update({17}, .5) == []
    keys.update(set(), .51)
    assert keys.update({17}, .52) == []
    keys.update(set(), .7)
    assert keys.update({22}, .8) == [22]


def test_gpio_actions_and_hidden_controls():
    import pygame
    from smart_note.capture.record_video import guided_input
    from types import SimpleNamespace
    def press(pin, ready=False, hidden=False):
        event = pygame.event.Event(pygame.KEYDOWN,key=pygame.K_UNKNOWN,pin=pin)
        return guided_input(SimpleNamespace(events=lambda size: [event]), (320,240), ready, hidden)
    assert press(17,True) == ('primary',False)
    assert press(17) == (None,False)
    assert press(22,True) == (None,False)
    assert press(22) == ('primary',False)
    assert press(23,hidden=True) == ('cancel',True)
    assert press(27) == (None,True)


def test_evdev_single_press_per_contact():
    from smart_note.controls import Controls
    from types import SimpleNamespace as Obj
    controls = Controls(device='sdl',gpio=False)
    controls.codes = Obj(EV_ABS=3, EV_SYN=0, SYN_REPORT=0, EV_KEY=1, BTN_TOUCH=330, ABS_MT_TRACKING_ID=57)
    controls.axes = {0:(0,Obj(min=0,max=239)),1:(1,Obj(min=0,max=319))}
    raw = [(3,0,220),(3,1,239),(1,330,1),(0,0,0),(3,0,221),(0,0,0),
           (1,330,0),(0,0,0),(3,1,79),(1,330,1),(0,0,0)]
    controls.device = Obj(read=lambda: (Obj(type=t,code=c,value=v) for t,c,v in raw))
    assert list(controls._direct((320,240))) == [(80,220),(240,221)]


def test_full_view_preserves_raw_frame():
    import pygame
    from smart_note.capture.record_video import overlay
    pygame.font.init()
    screen = pygame.Surface((320,240))
    frame = np.full((480,640,3), (30,80,160), np.uint8)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pygame.display,'flip',lambda: None)
        overlay(screen,frame,'Ready','Start')
        assert screen.get_at((0,0))[:3] == (160,80,30)
        assert screen.get_at((319,239))[:3] == (160,80,30)
        assert screen.get_at((20,210))[:3] != (160,80,30)
        overlay(screen,frame,'Ready','Start',True)
        assert screen.get_at((20,210))[:3] == (160,80,30)
        assert np.all(frame == (30,80,160))


def test_open_shows_a_processed_recording_without_recording(tmp_path, monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER', 'dummy')
    import pytest
    from smart_note import studio as studio_module
    from smart_note.cli import parser
    session = tmp_path/'demo'/'capture'
    make_ink_demo(tmp_path/'demo')
    process(session, session/'results')
    shown = []
    monkeypatch.setattr(studio_module.pitft_ui, 'run', lambda **kw: shown.append(kw['comparison']))
    monkeypatch.setattr(studio_module, '_run', lambda *a: pytest.fail('must not start recording'))
    args = parser().parse_args(['studio', '--open', str(session), '--no-gpio', '--touch-device', 'sdl'])
    studio_module.studio(args)
    assert shown == [session/'results']
    with pytest.raises(ValueError):
        studio_module.processed_results(tmp_path)
    (session/'results'/'quality.json').write_text('')
    with pytest.raises(ValueError, match='incomplete'):
        studio_module.processed_results(session)


def test_calibrate_tip_records_fits_saves_then_continues(tmp_path, monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER', 'dummy')
    from smart_note import studio as studio_module
    from smart_note.cli import parser
    from test_tip_calibration import make_session
    takes, screens, runs = [], [], []

    def record(args, controls, folder, cal_state, hint='Write now'):
        takes.append((folder, hint))
        make_session(folder)
        return dict(latest_photo='page_after.png')

    monkeypatch.setattr(studio_module, '_record', record)
    monkeypatch.setattr(studio_module, 'choice_screen',
                        lambda args, controls, lines, labels: screens.append(lines) or 0)
    monkeypatch.setattr(studio_module, '_run', lambda args, controls, cal_state: runs.append(cal_state))
    args = parser().parse_args(['studio', '--calibrate-tip', '--with-imu', '--green-led', '--out',
                                str(tmp_path/'data'/'writing_000001'), '--no-gpio', '--touch-device', 'sdl'])
    studio_module.studio(args)
    assert takes[0][0].name.startswith('tipcal_') and takes[0][1] != 'Write now'
    saved = json.loads((tmp_path/'data'/'tip_calibration.json').read_text())
    assert saved['source'] == takes[0][0].name
    assert screens[0][0] == 'Tip calibration saved'
    assert runs == [{}]


def test_calibrate_tip_needs_led_and_imu(tmp_path):
    from smart_note import studio as studio_module
    from smart_note.cli import parser
    args = parser().parse_args(['studio', '--calibrate-tip', '--no-gpio'])
    with pytest.raises(ValueError, match='--green-led'):
        studio_module.calibrate_tip(args, None, tmp_path, {})


def test_choice_screen_answers_gpio_buttons(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER', 'dummy')
    import pygame as pg
    from smart_note import studio as studio_module
    from smart_note.cli import parser

    class Buttons:
        def __init__(self, pin):
            self.pin = pin

        def events(self, size):
            return [pg.event.Event(pg.KEYDOWN, key=0, pin=self.pin)]

    args = parser().parse_args(['studio', '--no-gpio'])
    lines = ['Tip calibration failed', 'More than one new mark: make a single dot on clean paper']
    labels = ['Write (17)', 'Again (22)', 'Quit (27)']
    assert studio_module.choice_screen(args, Buttons(22), lines, labels) == 1
    assert studio_module.choice_screen(args, Buttons(23), lines, labels) is None
