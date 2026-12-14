"""Motion and local visibility checks without text or OCR."""
import cv2
import numpy as np

from smart_note.replay.local_passes import bridge_return, visible_by, writing_visit


def test_isolated_mark_travel_and_conflicting_evidence():
    draw = dict(start_s=.1,end_s=.2,gyro=.83,error_px=2,cost=3,video_penalty=0)
    travel = dict(start_s=.21,end_s=.26,gyro=.37,error_px=2,cost=6,video_penalty=0)
    assert writing_visit(dict(forward=travel,reverse=draw))==(draw,travel)
    assert writing_visit(dict(forward=draw,reverse=travel))==(draw,travel)
    assert writing_visit(dict(forward=travel,reverse=dict(draw,video_penalty=3))) is None
    assert writing_visit(dict(forward=dict(travel,gyro=.9),reverse=draw)) is None


def test_local_match_requires_two_consecutive_frames(monkeypatch):
    final = np.full((110,110),220,np.uint8)
    cv2.circle(final,(55,55),12,100,3)
    shifted = np.roll(final,(6,-7),axis=(0,1))
    frames = [shifted,np.full_like(final,220),shifted,shifted]

    class Capture:
        i = -1
        def grab(self):
            self.i += 1
            return True
        def retrieve(self):
            return True,cv2.cvtColor(frames[self.i],cv2.COLOR_GRAY2BGR)
        def release(self):
            pass

    monkeypatch.setattr(cv2,'VideoCapture',lambda _:Capture())
    regions = {0:(np.array([[43,43],[67,67]]),0,1)}
    assert visible_by('test',np.arange(4)*.04,final,regions)=={0:.08}


def test_bridge_requires_gyro_and_does_not_override_lift():
    track = np.zeros((12,4))
    track[:,0] = np.arange(12)*.01
    xy = np.column_stack([np.full(12,10.),20-np.arange(12)])
    gyro = np.gradient(xy,.01,axis=0)
    loop = np.array([[10,10],[15,15],[10,20],[5,15],[10,10]])
    for sign,value in [(1,-1),(-1,-1),(1,0)]:
        state = np.ones(12,int)
        state[1:-1] = value
        result = bridge_return(track,xy,gyro*sign,state,loop,0,.13,4)
        assert bool(result)==(value==-1 and sign==1)
        assert state[5]==(1 if result else value)
