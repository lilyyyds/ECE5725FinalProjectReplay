"""Checks for long single-line replays, with no transcript."""
import numpy as np

from smart_note.replay.tip_fusion import writing_pass
from smart_note.replay.sequence_fit import crossbar_return, rotate_to_entry, directed_segments
from smart_note.replay.edge_track import recover_edge


def test_late_acceleration_keeps_earlier_writing():
    t = np.arange(65)*.04
    x = np.arange(65,dtype=float)
    x[:16] *= 14
    x[16:] += 212
    x[32:] += 30
    led = np.column_stack([t,x,t*0])
    assert writing_pass(led,0,2.4,640,[.03,.3])[0,0]==0


def test_gyro_confirms_return_across_straight_path():
    xy = np.column_stack([np.r_[40:0:-5,0:41:5],np.zeros(17)])
    t = np.arange(17)*.02
    gyro = np.gradient(xy,.02,axis=0)
    line = xy[:9]
    p,u,v = crossbar_return(line,0,8,t,xy,gyro,t[-1])
    assert p[0,0]==0 and p[-1,0]==40 and u==8 and v==16
    assert crossbar_return(line,0,8,t,xy,-gyro,t[-1]) is None
    assert crossbar_return(line,0,8,t,xy,gyro,.18) is None


def test_closed_path_enters_on_previous_endpoint():
    t = np.linspace(0,2*np.pi,33)
    ring = np.rint(np.column_stack([10*np.cos(t),10*np.sin(t)])).astype(int)
    result = rotate_to_entry(ring,[0,10])
    assert np.array_equal(result[0],result[-1])
    assert np.array_equal(result[0],[0,10])


def test_earlier_downstroke_precedes_left_to_right_bar():
    sk = np.zeros((80,100),bool)
    sk[10:61,45] = True
    sk[30,20:71] = True
    xy = np.vstack([np.linspace([45,10],[45,60],25),[[np.nan,np.nan]],
                    np.linspace([20,30],[70,30],25)])
    t = np.arange(len(xy))*.01
    gyro = np.nan_to_num(np.gradient(xy,.01,axis=0))
    hits = directed_segments(sk,t,xy,gyro)
    assert hits[0][1][0,1]<hits[0][1][-1,1]
    assert hits[-1][1][0,0]<hits[-1][1][-1,0]


def test_moving_carrier_predicts_marker_outside_frame(monkeypatch):
    rng = np.random.default_rng(45)
    texture = rng.integers(0,255,(70,50,3),np.uint8)
    t = np.arange(40)*.04
    x = np.r_[np.linspace(480,620,21),np.arange(625,720,5)].astype(int)
    frames = []
    for center in x:
        frame = np.zeros((240,800,3),np.uint8)
        frame[57:127,center-99:center-49] = texture
        frames.append(frame[:,:640])

    class FakeCapture:
        i = -1
        def grab(self):
            self.i += 1
            return self.i<len(frames)
        def retrieve(self):
            return True,frames[self.i]
        def release(self):
            pass

    monkeypatch.setattr('cv2.VideoCapture',lambda _:FakeCapture())
    led = np.column_stack([t,x,np.full_like(x,120)])
    led[x>=640,1:] = np.nan
    recovered,meta = recover_edge('test',led,640,0,t[-1])
    assert len(meta['frames'])>=10
    assert recovered[26,1]==x[26] and np.isnan(led[26,1])
