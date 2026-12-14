import cv2
import numpy as np
import pytest

from smart_note.replay.frame_evidence import observe, constrain


@pytest.mark.parametrize("occlusion", [False, True])
def test_page_shift_and_persistent_reveal(monkeypatch, occlusion):
    paper = np.full((110,170),180,np.uint8)
    final = paper.copy()
    final[45:70,45:50] = 145
    final[65:70,45:95] = 145
    mask = final!=paper
    frames = [paper]*8
    shifted = np.roll(final, (4,6),axis=(0,1))
    # Register on the first stroke before adding the second stroke.
    partial = shifted.copy()
    partial[:,73:] = 180
    frames.extend([partial]*3)
    if occlusion:
        covered = shifted.copy()
        covered[20:90,25:130] = 43
        frames.extend([covered]*4)
    frames.extend([shifted]*5)

    class Video:
        def read(self):
            return True, cv2.cvtColor(frames.pop(0),cv2.COLOR_GRAY2BGR)

        def release(self):
            pass

    monkeypatch.setattr(cv2,'VideoCapture',lambda _: Video())
    data = observe('test',np.arange(len(frames))*.04,mask,final,.32,.65)
    right = np.nonzero(mask)[1]>78
    # The first clear frame after a broad moving object can be vetoed.
    seen = data['visible_ink'][right]
    if occlusion:
        assert np.all((seen>=.60)&(seen<=.64))
        assert not data['direct_change'][right].any()
    else:
        assert np.allclose(seen,.44)
        assert data['direct_change'][right].all()
    assert np.all(data['frame_alignment'][-1,:2]==[6,4])


def test_sensor_clock_veto_and_single_pen_order():
    times = np.linspace(0,1,101)
    track = np.zeros((101,4))
    track[:,0] = times
    xy = np.column_stack([times*100,np.zeros_like(times)])
    state = np.ones(101)
    state[40:51] = 0
    mask = np.ones((1,640),bool)
    mask[:,35:] = False
    original = np.full(mask.shape,np.inf)
    original[mask] = times[:35]+.04
    nib = np.column_stack([original[mask],xy[:35]])
    evidence = dict(camera_index=np.arange(35),frame_alignment=np.ones((35,4)),
                    last_blank=times[:35]-.005,visible_ink=times[:35]+.005,
                    direct_change=np.ones(35,bool))
    first = original.copy()
    second = np.full_like(first,np.inf)
    stats = constrain(first,second,nib,mask,track,xy+100,state,evidence)
    assert stats['matched_pixels']==0 and np.array_equal(first,original)
    stats = constrain(first,second,nib,mask,track,xy,state,evidence)
    assert stats['adjusted_pixels']>0
    assert np.all(np.diff(nib[:,0])>0)
    assert np.all(first[mask]<.40)
    assert np.isinf(first[~mask]).all()
