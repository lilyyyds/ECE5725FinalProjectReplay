import json

import numpy as np
import pytest

from smart_note.replay.tip_fusion import contacts, fuse, writing_pass
from smart_note.replay.led_motion import transfer
from smart_note.pipeline import load_engine
from smart_note.session import process
from smart_note.tracking.demo import make_ink_demo


def test_lift_does_not_timestamp_a_crossed_stroke():
    skeleton = np.zeros((100, 640), bool)
    skeleton[50, 10:31] = skeleton[50, 80:101] = True
    skeleton[40:61, 55] = True
    x = np.arange(10, 101, 2)
    t = np.arange(len(x)) * .01
    track = np.column_stack([t, x, np.full_like(t, 50), np.zeros_like(t)])
    imu = np.zeros((len(t), 15))
    imu[:, 0] = t
    state, _ = contacts(track, track[:, 1:3], skeleton, imu)
    assert state[0] == state[-1] == 1
    assert state[len(t)//2] == 0
    track[state != 1, 1:3] = np.nan
    times, dist = transfer(track, np.eye(2, 3), skeleton)
    assert dist[50, 55] > 8
    assert not ((times > .18) & (times < .28)).any()


def test_missing_led_and_uncorrelated_gyro_rejected():
    t = np.arange(50) * .04
    led = np.column_stack([t, 200+100*t, 100+30*np.sin(7*t)])
    imu = np.zeros((201, 15))
    imu[:, 0] = np.arange(201)*.01
    ink = np.zeros((480, 640), bool)
    with pytest.raises(ValueError, match='Weak gyro'):
        fuse(led, imu, ink, ink, 0, 1.9)
    led[10:19, 1:] = np.nan             # 0.36 s gap, e.g. moving to the next line
    assert len(writing_pass(led, 0, 1.9, 640)) == 50
    led[5:25, 1:] = np.nan              # LED seen in only 60 % of the pass
    with pytest.raises(ValueError, match='continuity'):
        writing_pass(led, 0, 1.9, 640)


def test_automatic_offset_and_right_to_left_motion():
    t = np.arange(51) * .04 + .3
    u = t-.3
    led = np.column_stack([t, 400-100*u, 220+40*np.cos(np.pi*u)])
    imu = np.zeros((261, 15))
    imu[:, 0] = np.arange(261) * .01
    imu[:, 4] = 1.
    imu[:, 5] = -np.sin(np.pi*(imu[:,0]-.3))
    skeleton = np.zeros((480, 640), bool)
    x = np.arange(140, 341)
    y = np.rint(190+40*np.cos(np.pi*(340-x)/100)).astype(int)
    skeleton[y,x] = True
    times, support, info, _ = fuse(led, imu, skeleton, skeleton, .3, 2.3)
    assert info['median_tip_offset_px'] == pytest.approx([-60,-30], abs=3)
    assert support[skeleton].mean() > .95
    assert times[230,340] < times[150,240] < times[230,140]


def test_bad_led_preserves_imu_replay(tmp_path, monkeypatch):
    make_ink_demo(tmp_path/'demo')
    src = tmp_path/'demo'/'capture'
    meta = json.loads((src/'metadata.json').read_text())
    meta['direction_marker'] = 'green_led'
    (src/'metadata.json').write_text(json.dumps(meta))
    stamps = np.loadtxt(src/'frames.csv', skiprows=1, delimiter=',')[:,1]
    (src/'led.csv').write_text('timestamp_ns,x_px,y_px,status\n'+''.join(
        f'{int(t)},,,lost\n' for t in stamps))
    def fake_analyze(folder, output):
        np.savetxt(output/'imu_filtered.csv', np.zeros((2,15)), delimiter=',', header='imu')
        return dict(camera=dict(span_s=3.)), (np.arange(301)/100, np.ones(301))
    monkeypatch.setattr('smart_note.session.analyze', fake_analyze)
    out = tmp_path/'out'
    report = process(src, out, ocr='off')
    assert report['preferred_mode'] == 'fused'
    assert 'Too few LED' in report['fusion']['tip_fallback_reason']
    engine = load_engine(out/'fused')
    assert np.isfinite(engine.reveal_times[engine.mask]).all()


def test_opening_pass_requires_motion_and_visibility():
    from smart_note.replay.tip_fusion import recover_lead
    skeleton = np.zeros((110,110),bool)
    skeleton[15:56,30] = True
    skeleton[55,30:61] = True
    t = np.arange(17)*.02
    points = np.array([(30,y) for y in range(15,56,5)]+[(x,55) for x in range(35,71,5)],float)
    track = np.column_stack([t,points,np.zeros(len(t))])
    state = (np.arange(len(t))>=15).astype(int)
    gyro = np.vstack([np.diff(points,axis=0)/.02,[0,0]])
    xy = points+[13.,-6.]
    assert recover_lead(track,xy,state,skeleton,skeleton,-gyro) is None
    track[3,3] = 3
    assert recover_lead(track,xy,state,skeleton,skeleton,gyro) is None
    track[3,3] = 0
    assert recover_lead(track,xy,state,skeleton,skeleton,gyro)
    assert state.all() and np.allclose(xy[0],points[0])
