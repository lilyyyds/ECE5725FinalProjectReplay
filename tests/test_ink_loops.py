import cv2
import numpy as np
import pytest

from smart_note.replay.ink_loops import follow_loops
from smart_note.replay.led_motion import transfer


def oval(direction):
    ink = np.zeros((100,120), np.uint8)
    skeleton = ink.copy()
    cv2.ellipse(ink,(60,50),(24,16),0,0,360,1,7)
    cv2.ellipse(skeleton,(60,50),(24,16),0,0,360,1,1)
    theta = np.pi + direction*np.linspace(0,2*np.pi,41)
    xy = np.column_stack([60+24*np.cos(theta),50+14*np.sin(theta)])
    track = np.column_stack([np.arange(41)*.01,xy,np.zeros(41)])
    return ink>0,skeleton>0,track,xy,np.ones(41,int)


@pytest.mark.parametrize('sign,label', [(-1,'counterclockwise'),(1,'clockwise')])
def test_recover_return_without_reversing_lower_arc(sign,label):
    ink, skeleton, track, xy, state = oval(sign)
    state[27:32] = 0
    xy[27:32,1] += -sign*6
    turns = follow_loops(ink,skeleton,track,xy,state)
    assert turns[0][2] == label
    assert state.all()
    track[:,1:3] = xy
    times,_ = transfer(track,np.eye(2,3),ink)
    assert np.isinf(times[~ink]).all()
    assert times[50-sign*16,60] < times[50,84] < times[50+sign*16,60]


def test_ignore_gap_long_lift_and_open_arc():
    for case in ('gap','lift','arc'):
        ink,skeleton,track,xy,state = oval(-1)
        if case == 'gap':
            xy[20] = np.nan
            track[20,3] = 3
        elif case == 'lift':
            state[13:30] = 0
        else:
            xy[21:] = xy[19::-1]
        assert not follow_loops(ink,skeleton,track,xy,state)
