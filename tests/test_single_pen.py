import numpy as np
import pytest

from smart_note.replay.single_pen import serialize


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("gap", [0, -1])
def test_two_simultaneous_marks_and_return_have_one_local_nib(reverse, gap):
    first = np.full((40,130), np.inf)
    ramp = np.linspace(.05,.85,30)
    if reverse:
        ramp = ramp[::-1]
    first[8:13,7:37] = ramp
    first[24:29,82:112] = ramp
    repeat = np.full_like(first, np.inf)
    repeat[8:13,7:37] = ramp+.10
    share = np.where(np.isfinite(repeat),.4,1.)
    clock = np.linspace(0,1,101)
    state = np.ones_like(clock)
    state[(clock>=.4)&(clock<=.6)] = gap
    path = serialize(first, repeat, share, clock, state, 4)
    assert np.all(np.diff(path[:,0])>0)
    assert np.all((path[:,0]<.4)|(path[:,0]>.6))
    visits = np.stack([first,repeat])
    assert np.isfinite(first).sum()==300
    assert np.all(first[np.isfinite(repeat)]<repeat[np.isfinite(repeat)])
    for t,_,_,_ in path:
        _,y,x = np.nonzero(visits==t)
        assert np.hypot(np.ptp(x),np.ptp(y))<=8


def test_outside_contact_endpoints_are_trimmed():
    first = np.array([[0.,.8,1.]])
    path = serialize(first,np.full_like(first,np.inf),np.ones_like(first),
                     np.arange(5)/4,np.array([-1,1,1,1,0]),4)
    assert path[0,0]==.25 and path[-1,0]==.75


@pytest.mark.parametrize("side", [1,-1])
def test_tight_turn_visits_opposite_sides_in_sequence(side):
    from smart_note.replay.single_pen import entering_turns
    entry = np.column_stack([np.arange(10,24),np.full(14,30)])
    path = np.column_stack([np.full(35,23),np.arange(10,45)])
    ink = np.zeros((50,50),bool)
    ink[8:45,19:28] = True
    ink[29:32,10:24] = True
    first = np.where(ink,.2,np.inf)
    first[30,10:23] = .1
    first[39:43,23] = .36
    second = np.full_like(first,np.inf)
    share = np.ones_like(first)
    hint = dict(turn_s=.23,outbound_side=side)
    entering_turns([(entry,path,20,hint)],ink,first,second,share)
    assert first[30,10]<first[20,23+2*side]<first[10,23]<first[20,23-2*side]
    assert first[20,23]<second[20,23]
    assert np.all(share[~np.isfinite(second)]==1)
    assert np.array_equal(np.isfinite(first),ink)


def test_overlap_revisits_crossing_without_a_gap_at_the_turn():
    from smart_note.replay.single_pen import _turn_curves, _overlap
    entry = np.array([[8,32],[20,32]])
    path = np.column_stack([np.full(32,20),np.arange(12,44)])
    turn = dict(turn_s=.2,outbound_side=1)
    args = (entry,path,20,turn,6.)
    rise,fall = _turn_curves(*args)
    assert np.allclose(rise[-1],fall[0])
    assert rise[70,0]>fall[26,0]
    first,second,weight = _overlap(np.array([[20,32],[20,22]]),*args,0.,.4)
    assert np.all(first<.2) and np.all(second>.2) and np.isfinite(second).all()
    assert np.all((weight>0)&(weight<1))
