import csv
import json
import cv2
import numpy as np
import pytest
from smart_note.tracking.color_tip import ColorTipTracker, motion_rows
from smart_note.tracking.video import track_video
from smart_note.replay.video_timing import attach_video_timing
from smart_note.pipeline import build, load_engine


def frame_at(point=None):
    image = np.full((80, 120, 3), 255, np.uint8)
    if point is not None:
        cv2.circle(image, point, 5, (0, 220, 0), -1)
    return image


def test_color_tracking_lost_jump_and_ambiguity():
    tracker = ColorTipTracker(max_jump=20)
    assert np.allclose(tracker.detect(frame_at((20, 30)))['point'], [20, 30])
    assert tracker.detect(frame_at((100, 30)))['status'] == 'lost'
    assert tracker.detect(frame_at())['point'] is None
    ambiguous = frame_at((20, 30))
    cv2.circle(ambiguous, (80, 30), 5, (0, 220, 0), -1)
    assert ColorTipTracker().detect(ambiguous)['status'] == 'ambiguous'


def test_motion_does_not_bridge_missing_samples():
    rows = [dict(timestamp_ns=i*100000000, x_px=x, y_px=y, tracked=x is not None, pen_down=1)
            for i, (x,y) in enumerate([(0,0),(3,4),(None,None),(9,12),(12,16)])]
    result = motion_rows(rows)
    assert result[1]['speed_px_s'] == pytest.approx(50)
    assert result[1]['direction_deg'] == pytest.approx(53.130102)
    assert result[2]['speed_px_s'] is None
    assert result[3]['speed_px_s'] is None
    assert result[4]['speed_px_s'] == pytest.approx(50)


def test_video_timing_preserves_pause_and_does_not_bridge_pen_up(tmp_path):
    photo = np.full((80, 120, 3), 255, np.uint8)
    photo[30, 10:101] = 20
    cv2.imwrite(str(tmp_path / 'photo.png'), photo)
    build(tmp_path/'photo.png',tmp_path/'replay', min_area=1)
    folder=tmp_path/'tracking'
    folder.mkdir()
    (folder/'metadata.json').write_text(json.dumps({'width':120,'height':80}))
    rows=[(0,10,30,1),(100000000,30,30,1),(200000000,50,30,0),
          (300000000,70,30,0),(400000000,80,30,1),(500000000,100,30,1)]
    with (folder/'trajectory.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['timestamp_ns','x_px','y_px','tracked','pen_down'])
        writer.writerows([(*row[:3],1,row[3]) for row in rows])
    report=attach_video_timing(tmp_path/'replay',folder,same_view=True,radius=1,max_gap=.15)
    engine=load_engine(tmp_path/'replay')
    assert engine.duration == .5
    assert np.all(engine.frame(.3)[30,45:65] == 255)
    assert np.all(engine.frame(.5)[30,85:95] == 20)
    assert np.all(engine.frame(.2)[30,85:95] == 255)
    assert report['coverage_fraction'] < .8
    with pytest.raises(ValueError, match='measured'):
        load_engine(tmp_path/'replay', imu='anything.csv')


def test_video_recording_sidecar_preserves_real_times(tmp_path):
    from smart_note.capture.record_video import VideoSession
    output = tmp_path/'session'
    session = VideoSession(output, fps=30, origin_ns=1000)
    session.write(frame_at((10,30)), 100000000, 1)
    session.write(frame_at((20,30)), 200000000, 0)
    session.save_photo(frame_at())
    session.close()
    report=track_video(output/'video.avi',tmp_path/'tracking',timestamps=output/'frames.csv')
    assert report['duration_s'] == pytest.approx(.1)
    with (tmp_path/'tracking'/'trajectory.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert [r['pen_down'] for r in rows] == ['1','0']
    assert float(rows[1]['speed_px_s']) == pytest.approx(100,abs=4)
    assert (output/'handwriting_000.png').exists()
    with pytest.raises(FileExistsError):
        VideoSession(output)


def test_missing_timestamps_and_unknown_contact_are_not_invented(tmp_path):
    with pytest.raises(ValueError, match='timestamps'):
        track_video('not_needed.avi', tmp_path/'out')


def test_video_demo_end_to_end_and_pause(tmp_path):
    from smart_note.cli import main
    assert main(['video-demo','--out',str(tmp_path/'demo')]) == 0
    engine=load_engine(tmp_path/'demo'/'replay')
    assert np.array_equal(engine.frame(.9),engine.frame(1.2))
    assert np.array_equal(engine.frame(engine.duration)[engine.mask],engine.image[engine.mask])
    assert main(['order',str(tmp_path/'demo'/'replay'),'--ids','0']) == 1
    assert main(['export',str(tmp_path/'demo'/'replay'),'--out',str(tmp_path/'frames'),'--fps','2']) == 0


def test_timestamp_duplicates_and_truncated_sidecar_rejected(tmp_path):
    from smart_note.tracking.video import read_timestamps
    path=tmp_path/'frames.csv'
    path.write_text('frame,timestamp_ns,pen_down\n0,10,1\n1,10,1\n')
    with pytest.raises(ValueError,match='increasing'):
        read_timestamps(path)
    from smart_note.capture.record_video import VideoSession
    session=VideoSession(tmp_path/'capture')
    session.write(frame_at((20,30)),0,1)
    session.write(frame_at((25,30)),100000000,1)
    session.close()
    path.write_text('frame,timestamp_ns,pen_down\n0,0,1\n1,100000000,1\n2,200000000,1\n')
    with pytest.raises(ValueError,match='truncated'):
        track_video(tmp_path/'capture'/'video.avi',tmp_path/'tracking',timestamps=path)
    assert not (tmp_path/'tracking').exists()


def test_calibration_rejects_degenerate_points():
    from smart_note.replay.video_timing import calibrate
    source=[[0,0],[100,0],[100,80],[0,80]]
    target=[[10,20],[210,20],[210,180],[10,180]]
    matrix=calibrate(source,target)
    mapped=matrix @ [50,40,1]
    assert np.allclose(mapped[:2]/mapped[2],[110,100])
    with pytest.raises(ValueError):
        calibrate([[0,0],[1,1],[2,2],[3,3]],target)


def test_unknown_and_lost_observations_leave_ink_unobserved(tmp_path):
    photo=np.full((40,100,3),255,np.uint8)
    photo[20,10:91]=20
    cv2.imwrite(str(tmp_path/'photo.png'),photo)
    build(tmp_path/'photo.png',tmp_path/'replay',min_area=1)
    tracking=tmp_path/'tracking'
    tracking.mkdir()
    (tracking/'metadata.json').write_text(json.dumps({'width':100,'height':40}))
    (tracking/'trajectory.csv').write_text('timestamp_ns,x_px,y_px,tracked,pen_down\n'
        '0,10,20,1,1\n10000000,,,0,1\n20000000,50,20,1,-1\n30000000,90,20,1,1\n')
    attach_video_timing(tmp_path/'replay',tracking,same_view=True,radius=1)
    engine=load_engine(tmp_path/'replay')
    assert np.all(engine.frame(engine.duration)[20,20:80] == 255)
    with pytest.raises(FileExistsError):
        attach_video_timing(tmp_path/'replay',tracking,same_view=True)


def test_between_frame_contact_events_do_not_connect(tmp_path):
    from smart_note.capture.record_video import VideoSession
    capture=VideoSession(tmp_path/'capture')
    capture.write(frame_at((20,30)),0,1)
    capture.write(frame_at((40,30)),100000000,1)
    capture.close()
    contact=tmp_path/'contact.csv'
    contact.write_text('timestamp_ns,pen_down\n0,1\n30000000,0\n80000000,1\n')
    track_video(tmp_path/'capture'/'video.avi',tmp_path/'tracking',
                timestamps=tmp_path/'capture'/'frames.csv',contacts=contact)
    with (tmp_path/'tracking'/'trajectory.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert rows[1]['segment_start'] == '1'


def test_live_capture_preserves_frames_after_camera_fault(tmp_path,monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER','dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER','dummy')
    from smart_note.capture import record_video as module
    class Camera:
        closed=False
        def __init__(self,*args): self.frames=0
        def read(self):
            self.frames += 1
            if self.frames == 4: raise RuntimeError('Camera disconnected')
            return frame_at((20+self.frames,30))
        def close(self): Camera.closed=True
    monkeypatch.setattr(module,'CameraStream',Camera)
    with pytest.raises(RuntimeError,match='disconnected'):
        module.record_video(tmp_path/'capture',backend='opencv',size=(120,80),display_size=(320,240))
    metadata=json.loads((tmp_path/'capture'/'metadata.json').read_text())
    assert metadata['camera_settings']['exposure'] == {'status': 'auto'}
    assert metadata['status'] == 'error'
    assert metadata['frames'] == 3
    assert Camera.closed
    report=track_video(tmp_path/'capture'/'video.avi',tmp_path/'tracked',
                       timestamps=tmp_path/'capture'/'frames.csv')
    assert report['frames'] == 3


def test_homography_applies_crop_and_resize(tmp_path):
    photo=np.full((80,120,3),255,np.uint8)
    photo[30:33,30:71]=20
    cv2.imwrite(str(tmp_path/'photo.png'),photo)
    build(tmp_path/'photo.png',tmp_path/'replay',crop=[20,20,80,40],min_area=1,max_size=40)
    tracking=tmp_path/'tracking'
    tracking.mkdir()
    (tracking/'metadata.json').write_text(json.dumps({'width':120,'height':80}))
    (tracking/'trajectory.csv').write_text('timestamp_ns,x_px,y_px,tracked,pen_down\n'
                                          '0,20,21,1,1\n100000000,60,21,1,1\n')
    report=attach_video_timing(tmp_path/'replay',tracking,homography=[[1,0,10],[0,1,10],[0,0,1]],radius=2)
    assert report['coverage_fraction'] > .95
    assert load_engine(tmp_path/'replay').image.shape[:2] == (20,40)


def test_live_multiple_contact_events_create_segment_break(tmp_path,monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER','dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER','dummy')
    import pygame
    from smart_note.capture import record_video as module
    class Camera:
        def __init__(self,*args): self.frames=0
        def read(self):
            self.frames+=1
            if self.frames==1:
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN,key=pygame.K_SPACE))
            elif self.frames==2:
                for _ in range(2):
                    pygame.event.post(pygame.event.Event(pygame.KEYDOWN,key=pygame.K_SPACE))
            else:
                pygame.event.post(pygame.event.Event(pygame.QUIT))
            return frame_at((10+self.frames*15,30))
        def close(self): pass
    monkeypatch.setattr(module,'CameraStream',Camera)
    module.record_video(tmp_path/'capture',backend='opencv',size=(120,80),display_size=(320,240))
    track_video(tmp_path/'capture'/'video.avi',tmp_path/'tracked',timestamps=tmp_path/'capture'/'frames.csv')
    with (tmp_path/'tracked'/'trajectory.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert rows[0]['pen_down']==rows[1]['pen_down']=='1'
    assert rows[1]['segment_start']=='1'


class FakePicamera:
    """Stands in for Picamera2: records the controls the stream sets."""
    def __init__(self, controls, af_ok=True):
        self.camera_controls = dict.fromkeys(controls)
        self.set = {}
        self.af_ok = af_ok

    def set_controls(self, controls):
        self.set.update(controls)

    def autofocus_cycle(self):
        return self.af_ok

    def capture_metadata(self):
        return dict(ExposureTime=12000, AnalogueGain=2.5, ColourGains=(1.8, 1.4), LensPosition=3.7, AfState=2)


def stream_with(fake):
    from smart_note.capture.record_video import CameraStream
    stream = object.__new__(CameraStream)
    stream.backend, stream.camera, stream.settings = 'picamera2', fake, {}
    return stream


def test_camera_focuses_on_the_page_and_locks_exposure(monkeypatch):
    import smart_note.capture.record_video as module
    monkeypatch.setattr(module.time, 'sleep', lambda s: None)
    new = FakePicamera(['AfMode', 'LensPosition', 'ExposureTimeMode', 'AnalogueGainMode', 'AwbEnable'])
    stream = stream_with(new)
    assert stream.focus('auto') == dict(mode='auto', status='ok', lens_position=3.7)
    assert new.set['AfMode'] == module.AF_AUTO
    assert stream.focus('4') == dict(mode='manual', status='ok', lens_position=4.0)
    assert new.set['AfMode'] == module.AF_MANUAL and new.set['LensPosition'] == 4.0
    locked = stream.lock_exposure()
    assert locked['status'] == 'locked' and locked['exposure_us'] == 12000
    assert new.set['ExposureTimeMode'] == new.set['AnalogueGainMode'] == module.MANUAL
    assert new.set['AwbEnable'] is False and new.set['ColourGains'] == (1.8, 1.4)
    # Older libcamera uses AeEnable; cameras without a focus motor skip focusing.
    old = FakePicamera(['AeEnable'])
    stream = stream_with(old)
    assert stream.focus('auto')['status'] == 'camera has no autofocus'
    assert stream.lock_exposure()['status'] == 'locked' and old.set['AeEnable'] is False
    assert 'AwbEnable' not in old.set and 'AfMode' not in old.set


def test_failed_or_far_focus_scan_uses_the_last_good_lens(monkeypatch, tmp_path):
    import smart_note.capture.record_video as module
    monkeypatch.setattr(module.time, 'sleep', lambda s: None)
    memory = tmp_path / 'camera_focus.json'
    good = FakePicamera(['AfMode', 'LensPosition'])
    stream = stream_with(good)
    stream.focus_memory = memory
    assert stream.focus('auto')['status'] == 'ok'               # 3.7 dioptres is saved
    lost = FakePicamera(['AfMode', 'LensPosition'])
    lost.capture_metadata = lambda: dict(LensPosition=8.8)      # 'succeeded' at 11 cm
    stream = stream_with(lost)
    stream.focus_memory = memory
    result = stream.focus('auto')
    assert result['status'] == 'scan failed, used saved lens' and result['scan_lens_position'] == 8.8
    assert lost.set['AfMode'] == module.AF_MANUAL and lost.set['LensPosition'] == 3.7


def test_camera_problems_never_stop_recording(monkeypatch):
    import smart_note.capture.record_video as module
    monkeypatch.setattr(module.time, 'sleep', lambda s: None)
    broken = FakePicamera(['AfMode', 'AeEnable'], af_ok=False)
    stream = stream_with(broken)
    result = stream.focus('auto')
    assert result['status'] == 'scan failed, used default lens' and broken.set['LensPosition'] == 2.6
    broken.set_controls = lambda controls: (_ for _ in ()).throw(RuntimeError('control rejected'))
    assert stream.focus('5')['status'] == 'error'
    assert stream.lock_exposure()['status'] == 'error'
    opencv = stream_with(None)
    opencv.backend = 'opencv'
    assert opencv.focus('auto') == dict(mode='off')
    assert opencv.lock_exposure()['status'] == 'not supported by this backend'


def test_focus_option_rejects_nonsense():
    from smart_note.cli import parser
    assert parser().parse_args(['studio', '--focus', '4.5']).focus == '4.5'
    assert parser().parse_args(['studio']).focus == 'auto' and parser().parse_args(['studio']).exposure == 'lock'
    with pytest.raises(SystemExit):
        parser().parse_args(['studio', '--focus', 'sharp'])
