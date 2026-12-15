"""Studio timing estimates on the camera clock. No marker is needed here."""
import numpy as np


def _runs(active):
    changes = np.flatnonzero(np.diff(np.r_[False,active,False].astype(int)))
    return changes.reshape(-1,2)


def movement(t,activity):
    """Smooth over 80 ms, bridging brief dips but leaving sustained rests at zero."""
    if len(t)<3:
        return np.zeros_like(t)
    width = min(len(t),max(1,round(.08/np.median(np.diff(t)))))
    rate = np.convolve(np.clip(activity,0,4),np.ones(width)/width,'same')
    quiet = rate<=.25
    for a,b in _runs(quiet):
        if a and b<len(t) and t[b]-t[a]<.12:
            rate[a:b] = np.interp(t[a:b],t[[a-1,b]],rate[[a-1,b]])
    return np.maximum(rate-.25,0)


def imu_window(signals,taps,duration):
    """Bracket motion by plausible impacts, with an energy-only fallback."""
    if signals is None:
        return None
    t,activity = signals
    valid = (t>=0)&(t<=duration)
    t,activity = t[valid],activity[valid]
    if len(t)<3 or np.diff(t).max()>1.2:             # gaps up to MAX_GAP_S are interpolated
        return None
    rate = movement(t,activity)
    bursts = [(t[a],t[b-1]) for a,b in _runs(rate>0) if t[b-1]-t[a]>=.10]
    if not bursts:
        return None
    start,stop = bursts[0][0],bursts[-1][1]
    candidates = [v for v in taps if start-.1<=v<=stop+.1]
    # A strong isolated rotation while bringing the pen into view can mimic contact.
    if len(candidates)>=3 and candidates[1]-candidates[0]>.75:
        prior = activity[(t>=candidates[0]-.25)&(t<=candidates[0])]
        if prior.size and prior.mean()>4:
            candidates = candidates[1:]
    source = 'activity'
    if candidates and candidates[0]<stop-.25:
        start = max(start,candidates[0]-.08)
        source = 'tap_and_activity'
        if candidates[-1]-candidates[0]>=.5:
            # Ignore late handling after a rest following the last impact.
            burst_end = next((b for a,b in bursts if a-.1<=candidates[-1]<=b+.1),stop)
            if burst_end-candidates[-1]<1.5:
                stop = min(stop,candidates[-1])
    select = (t>=start)&(t<=stop)
    grid,rate = t[select],rate[select]
    if len(grid)<3 or rate.sum()==0:
        return None
    # Each interval is weighted by its actual duration, not sample count.
    steps = np.diff(grid)*(rate[:-1]+rate[1:])*.5
    moving = np.flatnonzero(steps>0)
    if not len(moving):
        return None
    lo,hi = moving[0],moving[-1]+1
    grid,steps = grid[lo:hi+1],steps[lo:hi]
    cumulative = np.r_[0.,np.cumsum(steps)]
    pauses = [[float(grid[a]),float(grid[b])] for a,b in _runs(steps==0)]
    info = dict(start_s=float(grid[0]),end_s=float(grid[-1]),span_s=float(grid[-1]-grid[0]),
                pauses_s=pauses,window_source=source)
    return grid,cumulative/cumulative[-1],info


def map_order(mask,order,grid,progress):
    """Invert cumulative travel. No ink is assigned inside a flat interval."""
    ranks = order[mask]
    span = float(np.ptp(ranks))
    fractions = (ranks-ranks.min())/span if span else np.full_like(ranks,.5)
    result = np.full(mask.shape,np.inf)
    result[mask] = np.interp(fractions,progress,grid)
    return result


def image_pacing(strokes,window):
    """Use the motion span only. Without sensors estimate time from path length."""
    if window is not None:
        return dict(duration_s=window[2]['span_s'],source='imu_span',pause_s=0.)
    length = sum(max(1.,float(np.linalg.norm(np.diff(s['points'],axis=0),axis=1).sum()))
                 for s in strokes)
    return dict(duration_s=max(.35,length/240.),source='path_length',pause_s=0.)
