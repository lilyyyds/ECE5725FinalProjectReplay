import numpy as np
import pytest

from smart_note.replay.path_votes import choose


def rank(reverse=False, conflict=None):
    clock = np.linspace(0,1.1,111)
    x = np.arange(10,61)
    upper = np.column_stack([x,np.full_like(x,10)])
    lower = upper + [0,60]
    xy = np.vstack([upper,np.zeros((9,2)),lower])
    gyro = np.tile([100.,0.],(len(clock),1))
    mask = np.zeros((80,80),bool)
    mask[[10,70],10:61] = True
    raw = np.full(mask.shape,np.inf)
    times = np.r_[clock[:51],clock[60:]]
    raw[mask] = times
    video = times.copy()
    if conflict=='video':
        video += .55
    if conflict=='gyro':
        gyro *= -1
    ev = dict(last_blank=video-.03,visible_ink=video+.03,direct_change=np.ones(len(times),bool))
    paths = [lower,upper[::-1] if reverse else upper]
    decisions = []
    choose(paths,raw,(clock,xy,gyro,np.ones(len(clock),bool)),np.zeros(len(clock)),mask,ev,decisions)
    return paths,decisions


def test_reverse_and_reorder_independent_passes():
    paths,decisions = rank(reverse=True)
    assert [p[0].tolist() for p in paths]==[[10,10],[10,70]]
    assert {v['kind'] for v in decisions if v['changed']}=={'direction','order'}


@pytest.mark.parametrize('conflict',['video','gyro'])
def test_conflicting_evidence_preserves_original_route(conflict):
    paths,decisions = rank(reverse=True,conflict=conflict)
    assert not any(v['changed'] for v in decisions)
    assert paths[0][0,1]==70 and paths[1][0,0]==60
