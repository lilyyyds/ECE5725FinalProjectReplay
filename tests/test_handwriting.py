import cv2
import numpy as np

from smart_note.capture.record_video import led_preview
from smart_note.replay.handwriting import join_strokes, stroke_timing
from smart_note.vision.extract_strokes import trace_strokes
from smart_note.tracking.color_tip import ColorTipTracker


def test_cross_continues_through_intersection():
    mask = np.zeros((21,21),bool)
    mask[:,10] = mask[10,:] = True
    strokes = join_strokes(trace_strokes(mask))
    assert len(strokes)==2
    assert all(len(s['points'])==21 for s in strokes)
    assert all(np.all(np.diff(s['points'],axis=0)==np.diff(s['points'],axis=0)[0]) for s in strokes)


def test_led_reverses_ambiguous_stroke_only_with_continuous_track():
    mask = np.zeros((9,51),bool)
    mask[3:6,1:50] = True
    times = np.where(mask,1.,np.inf)
    times[3,12] = np.inf
    strokes = [dict(points=[[i,4] for i in range(1,50)])]
    led = np.array([[.84+.03*i,80-5*i,15] for i in range(6)])
    result,cues = stroke_timing(times,strokes,mask,led)
    assert cues==1
    assert np.all(np.diff(result[4,1:50])<0)
    assert result[3,20]==result[5,20]
    assert np.array_equal(np.isfinite(result),np.isfinite(times))
    led[2,1:] = np.nan
    assert stroke_timing(times,strokes,mask,led)[1]==0
    times[mask] = np.broadcast_to(np.arange(51)*.01,times.shape)[mask]
    times[:,25:] += .5
    result,cues = stroke_timing(times,strokes,mask,led)
    assert result[4,25]-result[4,24]>.45


def test_led_overlay_preserves_camera_frame():
    frame = np.full((80,120,3),255,np.uint8)
    cv2.circle(frame,(35,40),2,(0,255,0),-1)
    original = frame.copy()
    observation = ColorTipTracker(min_area=2).detect(frame)
    assert observation['point']==[35.,40.]
    assert not np.array_equal(led_preview(frame,observation),original)
    assert np.array_equal(frame,original)


def test_green_halo_tracks_bright_center_instead_of_small_reflection():
    from smart_note.tracking.color_tip import GreenLEDTracker
    tracker = GreenLEDTracker()
    for x in [110,185,190]:
        frame = np.full((180,260,3),135,np.uint8)
        cv2.circle(frame,(50,80),3,(0,255,0),-1)
        cv2.circle(frame,(x,100),22,(0,250,0),-1)
        cv2.circle(frame,(x+2,97),11,(255,255,255),-1)
        obs = tracker.detect(frame)
        assert obs['area']>400 and obs['point']==[x+2.,97.]
    frame[:]=135
    cv2.circle(frame,(95,100),18,(255,255,255),-1)
    assert tracker.detect(frame)['point'] is None


def test_retrack_keeps_live_log_and_frame_clock(tmp_path):
    from smart_note.capture.record_video import VideoSession
    from smart_note.tracking.video import retrack_led
    from smart_note.replay.handwriting import read_led
    src = tmp_path/'in'
    dest = tmp_path/'out'
    dest.mkdir()
    session = VideoSession(src)
    for i in range(4):
        frame = np.full((120,160,3),130,np.uint8)
        cv2.circle(frame,(60+4*i,60),20,(0,240,0),-1)
        cv2.circle(frame,(60+4*i,60),10,(255,255,255),-1)
        session.write(frame,9000+i*42000000,-1)
    session.close()
    (src/'led.csv').write_text('original')
    retrack_led(src,dest)
    rows = read_led(dest)
    assert np.allclose(rows[:,0],np.arange(4)*.042)
    assert np.allclose(rows[:,1],60+np.arange(4)*4,atol=2)
    assert (src/'led.csv').read_text()=='original'
