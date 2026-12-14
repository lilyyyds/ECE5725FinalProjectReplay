"""Studio playback estimates. Keep original ink and observation timestamps intact."""
import csv
import cv2
import numpy as np


def join_strokes(strokes):
    """Pair nearly straight continuations at skeleton intersections."""
    paths = [s['points'] for s in strokes]
    junctions = {}
    for i,path in enumerate(paths):
        if len(path) < 2 or path[0] == path[-1]:
            continue
        for side in (0,1):
            start,near = (path[0],path[min(5,len(path)-1)]) if not side else (path[-1],path[max(0,len(path)-6)])
            v = np.subtract(near,start)
            junctions.setdefault(tuple(start),[]).append(((i,side),v/max(1,np.linalg.norm(v))))
    pairs = {}
    for ends in junctions.values():
        choices = sorted((u@v,a,b) for a,u in ends for b,v in ends if a < b)
        for dot,a,b in choices:
            if dot < -.65 and a not in pairs and b not in pairs:
                pairs[a],pairs[b] = b,a
    used = set()
    result = []
    for cyclic in (False,True):
        for i in range(len(paths)):
            for side in (0,1):
                edge = (i,side)
                if i in used or (edge in pairs and not cyclic):
                    continue
                points = []
                while edge and edge[0] not in used:
                    k,end = edge
                    used.add(k)
                    segment = paths[k][::-1] if end else paths[k]
                    points.extend(segment[1:] if points else segment)
                    edge = pairs.get((k,1-end))
                if sum(points[-1]) < sum(points[0]):
                    points.reverse()
                result.append(points)
    result.sort(key=lambda pts:(min(p[0] for p in pts),min(p[1] for p in pts)))
    return [dict(id=i,points=pts) for i,pts in enumerate(result)]


def read_led(folder):
    with (folder/'led.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    origin = int(rows[0]['timestamp_ns'])
    return np.array([[(int(r['timestamp_ns'])-origin)/1e9,
                      float(r['x_px'] or 'nan'),float(r['y_px'] or 'nan')] for r in rows])


def led_direction(led, start, end, vector):
    """Use local displacement only. Never project LED coordinates onto paper."""
    if led is None or np.linalg.norm(vector) < 5:
        return 0
    window = led[led[:,0].searchsorted(start-.18):led[:,0].searchsorted(end,side='right')]
    if len(window)<4 or not np.isfinite(window).all() or np.diff(window[:,0]).max()>.12:
        return 0
    shift = window[-2:,1:].mean(axis=0)-window[:2,1:].mean(axis=0)
    length = np.linalg.norm(shift)
    if length < 4 or length < .55*np.linalg.norm(np.diff(window[:,1:],axis=0),axis=1).sum():
        return 0
    cosine = shift@vector/(length*np.linalg.norm(vector))
    return int(np.sign(cosine)) if abs(cosine)>.75 else 0


def stroke_timing(times, strokes, mask, led=None):
    """Assign each observed cross-section a shared time along the stroke."""
    centers = np.zeros(mask.shape,np.uint8)
    for stroke in strokes:
        x,y = np.asarray(stroke['points']).T
        centers[y,x] = 1
    _, labels = cv2.distanceTransformWithLabels(1-centers,cv2.DIST_L2,5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    _, components = cv2.connectedComponents(mask.astype(np.uint8))
    owners = np.zeros(labels.max()+1,np.int32)
    owners[labels[centers>0]] = components[centers>0]
    observed = np.isfinite(times) & (owners[labels]==components) & mask
    ids = labels[observed]
    values = times[observed]
    # Median observation across the width suppresses early shadows and late edges.
    order = np.lexsort((values,ids))
    counts = np.bincount(ids,minlength=len(owners))
    stamps = np.full(len(owners),np.inf)
    mid = counts.cumsum()-counts//2-1
    stamps[counts>0] = values[order[mid[counts>0]]]
    output = np.full_like(stamps,np.inf)
    cues = 0
    for stroke in strokes:
        points = np.asarray(stroke['points'])
        keys = labels[points[:,1],points[:,0]]
        keep = np.isfinite(stamps[keys])
        keys,points = keys[keep],points[keep]
        if len(keys)<5:
            continue
        t = stamps[keys]
        n = max(1,len(t)//5)
        delta = np.median(t[-n:])-np.median(t[:n])
        direction = np.sign(delta)
        if abs(delta)<.045 and np.ptp(t)<.35:
            cue = led_direction(led,t.min(),t.max(),points[-1]-points[0])
            if cue:
                direction = cue
                cues += 1
        if direction<0:
            keys,t = keys[::-1],t[::-1]
        # Preserve pauses. Interpolate simultaneous runs only over a short window.
        smooth = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(t,2,mode='edge'),5),axis=1)
        breaks = np.flatnonzero(np.abs(np.diff(smooth))>.15)+1
        for group in np.split(np.arange(len(keys)),breaks):
            segment = smooth[group]
            if len(segment)<3:
                continue
            anchors = np.maximum.accumulate(segment)
            ends = np.r_[np.flatnonzero(np.diff(anchors)>0),len(group)-1]
            lead = min(.22,len(group)/220.)
            if group[0]:
                lead = 0.
            curve = np.interp(np.arange(len(group)),np.r_[-1,ends],
                              np.r_[max(0.,anchors[0]-lead),anchors[ends]])
            np.minimum.at(output,keys[group],curve)
    result = times.copy()
    valid = observed & np.isfinite(output[labels])
    result[valid] = output[labels[valid]]
    return result,cues


def estimate_line(led,signals,taps,mask,order_times,observed):
    """Estimate pacing only for a broad, coherent LED pass with late ink visibility.

    A tap candidate bounds the start, LED travel estimates progress along the
    line and integrated activity adjusts pace. Neither signal locates the tip.
    """
    if led is None or not taps or signals is None:
        return None
    t,activity = signals
    x,y,w,h = cv2.boundingRect(mask.astype(np.uint8))
    if w < max(40,2*h) or not np.isfinite(observed).any():
        return None
    # Ignore motion into the writing area before the first possible contact.
    track = led[np.isfinite(led).all(axis=1)]
    for tap in taps:
        start = track[:,0].searchsorted(tap-.08)
        window = track[start:]
        if len(window)<12 or window[0,0]>tap+.08:
            continue
        gaps = np.flatnonzero(np.diff(window[:,0])>.18)
        if len(gaps):
            window = window[:gaps[0]+1]
        if len(window)<12:
            continue
        # Trim approach from the right, then discard a fast exit out of frame.
        early = window[:,0] <= tap+.65
        left = np.argmin(window[early,1])
        if window[0,1]-window[left,1] > .15*w:
            window = window[left:]
        speed = np.linalg.norm(np.diff(window[:,1:],axis=0),axis=1)/np.diff(window[:,0])
        leaving = np.flatnonzero((speed[:-1]>3*w)&(speed[1:]>3*w))
        if len(leaving):
            window = window[:leaving[0]+1]
        if len(window)<12:
            continue
        marker = np.median(np.lib.stride_tricks.sliding_window_view(
            np.pad(window[:,1],2,mode='edge'),5),axis=1)
        end = int(np.argmax(marker))
        if end<11 or window[end,0]-window[0,0]<.5:
            continue
        path = marker[:end+1]-marker[0]
        if not .55*w<=path[-1]<=1.45*w or path[-1]<.60*np.abs(np.diff(path)).sum():
            continue
        if np.ptp(window[:end+1,2]) > max(h, .5*w):
            continue
        begin,finish = window[0,0],window[end,0]
        # Prefer measured timing whenever most ink appeared during the pass.
        if np.median(observed[np.isfinite(observed)])<=finish+.3:
            continue
        use = (t>=begin)&(t<=finish)
        grid = t[use]
        if len(grid)<10 or np.diff(grid).max()>.05 or grid[-1]-grid[0]<.95*(finish-begin):
            continue
        from .pacing import movement, map_order
        rate = movement(grid,activity[use])
        energy = np.r_[0.,np.cumsum((rate[1:]+rate[:-1])*.5*np.diff(grid))]
        if energy[-1]<.15*(finish-begin):
            continue
        travel = np.interp(grid,window[:end+1,0],np.maximum.accumulate(path)/path[-1])
        # Ignore LED jitter when the IMU indicates a sustained pause.
        travel = np.r_[0.,np.cumsum(np.where(np.diff(energy)>0,np.diff(travel),0))]
        if travel[-1]<=0:
            continue
        progress = .65*travel/travel[-1] + .35*energy/energy[-1]
        inferred = map_order(mask,order_times,grid,progress)
        return inferred,dict(method='estimated_line_progress',start_s=float(grid[0]),
                             end_s=float(grid[-1]),led_travel_px=float(path[-1]),
                             warning='Estimated left-to-right stroke order and pace. Contact is unverified.')
    return None
