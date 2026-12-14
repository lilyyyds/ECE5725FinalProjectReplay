import cv2
import numpy as np

from smart_note.replay.connected import bridge_contact, shape_passes
from smart_note.replay.replay_engine import ReplayEngine


def test_turn_must_have_sensor_agreement_and_tracking():
    t = np.arange(19)*.01
    xy = np.column_stack([300+18*np.cos(t*30),210+12*np.sin(t*30)])
    track = np.column_stack([t,xy,np.zeros(len(t))])
    gyro = np.gradient(xy,axis=0)*100
    ink = np.zeros((480,640),np.uint8)
    cv2.ellipse(ink,(300,210),(18,12),0,0,360,1,4)
    state = np.ones(len(t))
    state[2:-2] = 0
    assert not bridge_contact(track,xy,-gyro,state,ink)
    track[8,3] = 2
    assert not bridge_contact(track,xy,gyro,state,ink)
    track[8,3] = 0
    assert len(bridge_contact(track,xy,gyro,state,ink))==1
    assert state.all()


def test_two_pass_opacity_preserves_the_original():
    photo = np.full((5,5,3),55,np.uint8)
    mask = np.eye(5,dtype=bool)
    engine = ReplayEngine.from_timing(photo,mask,np.ones((5,5)),3)
    engine.return_times = np.full((5,5),2.)
    engine.first_share = np.full((5,5),.5)
    assert (engine.frame(.9)==255).all()
    assert (engine.frame(1.4)[mask]==155).all()
    assert (engine.frame(3)[mask]==55).all()
    assert (engine.frame(3)[~mask]==255).all()


def test_ocr_cannot_create_an_unobserved_stroke():
    ink = np.zeros((100,200),bool)
    ink[:,80:90] = True
    ink[15,10:190] = True
    track = np.zeros((60,4))
    track[:,0] = np.arange(60)*.01
    state = np.ones(60)
    slots = np.where(ink,.35,np.inf)
    for hint in [None,dict(text='apple',score=.5),dict(text='apple',score=.99)]:
        before = slots.copy()
        second,share,events = shape_passes(slots,ink,track,track[:,1:3],track[:,1:3],state,hint)
        assert not events and np.array_equal(before,slots)
        assert np.isinf(second).all() and (share==1).all()
