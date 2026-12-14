"""Text-independent tests for the sensor route."""
import numpy as np

from smart_note.replay.sensor_route import (
    attitude_adjustment, line_groups, resolve_contacts, row_transfers,
    sensor_order, visit_times, anchor_lines,
)


def samples(n):
    track = np.zeros((n,4))
    track[:,0] = np.arange(n)*.01
    return track


def test_relative_rotation_reduces_projected_drift_only_with_gyro():
    track = samples(150)
    imu = np.zeros((len(track),7))
    imu[:,0] = track[:,0]
    imu[:,5] = 1.
    ink = np.zeros((100,640),bool)
    ink[40,10:190] = True
    xy = np.column_stack([np.arange(150)+20,40+6*(track[:,0]-.745)])
    shift,angles = attitude_adjustment(track,xy,imu,0,ink)
    assert abs(angles[-1,1]-1.49)<.01
    assert np.max(abs(xy[:,1]+shift[:,1]-40))<.2
    assert not attitude_adjustment(track,xy,imu[:3],0,ink)[0].any()


def test_ambiguous_contact_requires_both_ink_and_motion():
    track = samples(15)
    ink = np.zeros((100,640),bool)
    ink[40,20:36] = True
    xy = np.column_stack([20+np.arange(15),np.full(15,40.)])
    state = np.zeros(15,int)
    state[[0,-1]] = 1
    gyro = np.tile([100.,0.],(15,1))
    for connected,sign in [(True,1),(True,-1),(False,1)]:
        ink[40,27] = connected
        result = state.copy()
        repairs = resolve_contacts(track,xy.copy(),result,np.ones(15),sign*gyro,ink)
        accepted = connected and sign==1
        assert bool(repairs)==accepted
        assert np.all(result[1:-1]==(1 if accepted else -1))


def test_airborne_return_and_row_clocks():
    track = samples(60)
    ink = np.zeros((150,640),bool)
    ink[25,100:120] = ink[100,10:30] = True
    xy = np.column_stack([np.r_[100:120,120:20:-5,10:30],np.r_[np.full(40,25),np.full(20,100)]])
    state = np.ones(60,int)
    state[20:40] = 0
    assert not row_transfers(track,xy*[1,0],state.copy(),ink)
    breaks = row_transfers(track,xy,state,ink)
    assert len(breaks)==1
    raw = np.full(ink.shape,np.inf)
    raw[ink] = track[state==1,0]
    groups = line_groups(ink,raw,breaks)
    times = raw.copy()
    times[ink] *= .4
    anchor_lines(times,raw,ink,groups,breaks,track[:,0])
    assert times[ink & (groups==0)].max()<=breaks[0][0]
    assert times[ink & (groups==1)].min()>=breaks[0][1]


def test_reversal_requires_matching_gyro_and_no_crossbar():
    track = samples(25)
    xy = np.column_stack([np.full(25,30.),np.r_[10:70:5,70:5:-5]])
    gyro = np.gradient(xy,.01,axis=0)
    ink = np.zeros((100,640),bool)
    ink[10:71,28:33] = True
    raw = np.full(ink.shape,np.inf)
    raw[ink] = (np.nonzero(ink)[0]-10)*.004
    for sign,cues in [(1,[]),(-1,[]),(1,[dict(entry=[30,10])])]:
        second = np.full_like(raw,np.inf)
        times = raw.copy()
        events = visit_times(times,raw,ink,track,xy,np.ones(25),second,
                             np.ones_like(raw),gyro*sign,cues)
        assert bool(events)==(sign==1 and not cues)
        if events:
            assert times[20,30]<times[60,30]<=second[60,30]<second[20,30]


def test_approach_precedes_closed_cycle_only_with_sensor_support():
    track = samples(30)
    path = np.column_stack([np.full(30,30),np.arange(30)+10])
    ring = np.rint([[30+8*np.sin(a),47+8*np.cos(a)] for a in np.linspace(0,2*np.pi,41)]).astype(int)
    lead = np.array([[5,12],[30,10]])
    raw = np.full((100,640),.25)
    for sign in (1,-1):
        paths = [lead,ring,path[::-1]]
        motion = track[:,0],path,np.tile([0,100*sign],(30,1)),np.ones(30,bool)
        sensor_order(paths,raw,np.zeros_like(raw),motion,track,[])
        assert np.array_equal(paths[1],path)==(sign==1)
