import json
import numpy as np
import pytest

from smart_note.replay.pacing import imu_window, map_order, image_pacing
from smart_note.session import process
from smart_note.pipeline import load_engine
from smart_note.tracking.demo import make_ink_demo


def test_imu_pause_and_speed_without_led():
    t = np.arange(401)/100
    activity = np.zeros_like(t)
    activity[50:150] = 1.
    activity[250:350] = 3.
    grid,progress,info = imu_window((t,activity),[],4.)
    assert info['window_source']=='activity'
    assert len(info['pauses_s'])==1
    a,b = info['pauses_s'][0]
    assert a<1.6 and b>2.4
    mask = np.ones((1,501),bool)
    times = map_order(mask,np.arange(501)[None,:],grid,progress)
    assert not ((times>a)&(times<b)).any()
    assert (times>2.).sum()>2*(times<2.).sum()
    assert np.all(np.diff(times.ravel())>=0)
    assert imu_window((t,np.zeros_like(t)),[],4.) is None
    assert imu_window((t[::150],activity[::150]),[],4.) is None  # 1.5 s gaps
    hiccup = np.ones(len(t),bool)
    hiccup[300:311] = False                                       # one 0.12 s gap, as in take 019
    assert imu_window((t[hiccup],activity[hiccup]),[],4.) is not None


def test_handling_before_and_after_taps():
    t = np.arange(700)/100
    activity = np.zeros_like(t)
    activity[50:110] = 6.
    activity[200:480] = 1.
    activity[620:680] = 1.
    _,_,info = imu_window((t,activity),[1.,2.2,4.6],7.)
    assert 2.1<=info['start_s']<2.2
    assert info['end_s']==pytest.approx(4.6)


def test_no_sensor_image_scales_with_path_length():
    def length(n):
        return image_pacing([dict(points=[[0,0],[n,0]])],None)
    assert length(500)['duration_s']==2*length(250)['duration_s']
    assert length(500)['pause_s']==0


def test_imu_complete_even_without_video_or_led(tmp_path):
    make_ink_demo(tmp_path/'demo')
    src = tmp_path/'demo/capture'
    imu = src/'imu'
    imu.mkdir()
    (imu/'metadata.json').write_text(json.dumps(dict(monotonic_origin_ns=0,
        status='completed',requested_hz=100)))
    (imu/'imu.csv').write_text('timestamp_ns,ax,ay,az,gx,gy,gz\n'+''.join(
        f'{i*10000000},0,0,9.81,0,0,{int(30<i<220)}\n' for i in range(300)))
    import cv2
    photo = cv2.imread(str(src/'handwriting_000.png'),0)
    cv2.imwrite(str(src/'blank.png'),np.full_like(photo,255))
    meta = json.loads((src/'metadata.json').read_text())
    meta.update(page_before='blank.png',page_after='handwriting_000.png',
                direction_marker='green_led')
    (src/'metadata.json').write_text(json.dumps(meta))
    for name in ['missing_led','no_led','missing_video']:
        if name=='missing_video':
            (src/'video.avi').rename(src/'retained.avi')
        dest = tmp_path/name
        report = process(src,dest,ocr='off',use_led=name!='no_led')
        assert report['preferred_mode']=='fused'
        engine = load_engine(dest/'fused')
        assert np.array_equal(np.isfinite(engine.reveal_times),engine.mask)
        if name=='missing_led':
            assert 'led_error' in report
            baseline = engine.reveal_times
        else:
            assert np.array_equal(baseline,engine.reveal_times)
        if name=='missing_video':
            assert report['fusion']['without_video_time']==int(engine.mask.sum())
