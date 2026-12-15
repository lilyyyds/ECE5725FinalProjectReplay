import numpy as np
from smart_note.replay.pen_order import schedule
from smart_note.replay.paper import ink_density


def test_single_pass_has_no_returning_edges_or_ink_during_lift():
    mask = np.zeros((32,70),bool)
    mask[10:17,5:65] = True
    skeleton = np.zeros_like(mask)
    skeleton[13,5:65] = True
    raw = np.full(mask.shape,np.inf)
    raw[10:17,5:65] = np.linspace(0,1,60)
    raw[10,5:65] = np.linspace(1,0,60)
    raw[13,32] = .02
    t = np.linspace(0,1,101)
    track = np.column_stack([t,t*60,t*0,t*0])
    state = np.ones(len(t))
    state[40:50] = 0
    result = schedule(skeleton,mask,raw,track,state)
    assert np.all(np.diff(result[13,5:65])>=0)
    assert np.all(result[10:17,5:65]==result[13,5:65])
    assert np.isinf(result[~mask]).all()
    assert not ((result>.4)&(result<.49)).any()


def test_density_preserves_dark_center_without_a_hard_edge():
    image = np.full((51,51,3),200,np.uint8)
    image[:,20:31] = 195
    image[:,23:28] = 160
    density = ink_density(image,image[:,:,0]<200)
    assert 0<=density[24,20]<.2
    assert .7<density[24,25]<=1
    assert density[24,8]==0


def test_crossbar_uses_return_after_repositioning_in_both_directions():
    from smart_note.replay.pen_order import _crossing
    path = np.array([[0,0],[40,0]])
    clock = np.arange(21)*.01
    for sign in [1,-1]:
        x = 20 + sign*(np.abs(clock-.10)*400-20)
        xy = np.column_stack([x,np.zeros_like(x)])
        gyro = np.diff(xy,axis=0)/.01
        valid = np.ones(len(x),bool)
        hit = _crossing(path,(clock,xy,gyro,valid),0)
        assert hit[0]>=.10 and sign*hit[3]>35 and sign*hit[4]>35
        assert _crossing(path,(clock,xy,-gyro,valid),0) is None


def test_branch_covered_on_first_visit_without_growing_the_mask():
    import cv2
    sk = np.zeros((70,70),np.uint8)
    sk[10:61,35] = sk[35,10:61] = 1
    ink = cv2.dilate(sk,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))>0
    raw = np.full(sk.shape,np.inf)
    raw[10:61,35] = np.linspace(0,.4,51)
    raw[35,10:61] = np.linspace(.6,1,51)
    t = np.arange(101)/100
    track = np.column_stack([t,t*60,0*t,0*t])
    times = schedule(sk>0,ink,raw,track,np.ones(101))
    assert np.isinf(times[~ink]).all()
    assert (times[34:37,34:37]<.55).all()


def test_weak_timing_on_a_crossbar_defaults_to_left_to_right():
    from smart_note.replay.pen_order import _direction
    bar = np.array([[x, 50 + x // 10] for x in range(10, 50)])      # gentle slope, open
    raw = np.full((100, 100), np.nan)
    # A hover pass makes the right end look slightly earlier: weak, backward vote.
    raw[bar[:, 1], bar[:, 0]] = 1 - .0005 * np.arange(len(bar))
    out = _direction(bar, raw)
    assert out[0, 0] < out[-1, 0]
    # Clear timing still wins: a crossbar measured right to left stays that way.
    raw[bar[:, 1], bar[:, 0]] = 1 - .02 * np.arange(len(bar))
    out = _direction(bar, raw)
    assert out[0, 0] > out[-1, 0]
    # Vertical strokes keep the timing vote, because upstrokes are common in cursive.
    stem = np.array([[30, y] for y in range(10, 50)])
    raw[:] = np.nan
    raw[stem[:, 1], stem[:, 0]] = 1 - .0005 * np.arange(len(stem))
    out = _direction(stem, raw)
    assert out[0, 1] > out[-1, 1]
