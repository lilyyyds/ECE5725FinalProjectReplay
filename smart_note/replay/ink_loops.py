"""Match closed ink contours to complete, directed turns of the tracked pen."""
import cv2
import numpy as np

from .pacing import _runs


def _length(points):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def _sample(points, length, at):
    return np.column_stack([np.interp(at, length, axis) for axis in points.T])


def _match(ring, xy, track, radius):
    # Compare equally spaced arc samples in both directions and every phase.
    length = _length(ring)
    total = length[-1]
    count = 32
    grid = np.arange(count)
    ref = _sample(ring, length, total*grid/count)
    templates = ref[(grid[:, None, None] + np.array([1,-1])[None,:,None]*grid) % count]
    templates = templates.reshape(-1,count,2)
    center = ref.mean(axis=0)
    span = np.ptp(ref, axis=0)
    near = (np.abs(xy-center) <= span*.65+2*radius).all(axis=1)
    best = None
    for lo, hi in _runs(near):
        if hi-lo < 8:
            continue
        arc = _length(xy[lo:hi])
        for i in range(hi-lo-7):
            start = lo+i
            first = max(i+7, np.searchsorted(arc, arc[i]+total*.69))
            for j in range(first, hi-lo):
                end = lo+j
                size = arc[j]-arc[i]
                if size > total*1.4:
                    break
                if np.linalg.norm(xy[start]-xy[end]) > max(radius*3, span.min()*.6):
                    continue
                if (track[start:end+1,3] == 0).sum() < 4 or (track[start:end+1,3] == 3).any():
                    continue
                observed = _sample(xy[lo:hi], arc, arc[i]+size*grid/count)
                delta = observed-templates
                error = np.sqrt(np.mean(np.sum(delta**2,axis=2),axis=1))
                k = int(np.argmin(error))
                if error[k] > .35*span.min() or error[1-k%2::2].min() < 1.35*error[k]:
                    continue
                cost = error[k] + .12*abs(size-total)
                if best is None or cost < best[0]:
                    best = cost, start, end, k
    if best is None:
        return None
    _, start, end, k = best
    # The speed profile comes from the tracked path, including the return arc.
    travel = _length(xy[start:end+1])
    phase = k//2/count
    direction = 1 if k%2 == 0 else -1
    at = total*((phase + direction*travel/travel[-1]) % 1)
    curve = _sample(ring, length, at)
    return start, end, curve


def follow_loops(ink, skeleton, track, xy, state):
    """Recover short false lifts inside a turn. Never cross a tracking break."""
    mask = ink.astype(np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or not skeleton.any():
        return []
    radius = max(1, round(float(np.median(cv2.distanceTransform(mask, cv2.DIST_L2, 5)[skeleton]))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    loops = []
    for hole, node in zip(contours, hierarchy[0]):
        if node[3] < 0 or cv2.contourArea(hole) < 4*radius**2:
            continue
        interior = cv2.drawContours(np.zeros_like(mask), [hole], 0, 1, -1)
        band = cv2.dilate(interior, kernel)
        boundary = cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
        ring = np.vstack([boundary[:,0],boundary[0,0]]).astype(float)
        match = _match(ring, xy, track, radius)
        if match is None:
            continue
        i,j,curve = match
        if any(i <= b and j >= a for a,b,_ in loops):
            continue
        if any(track[i+b-1,0]-track[i+a,0] > .10 for a,b in _runs(state[i:j+1]!=1)):
            continue
        if (state[i:j+1]==1).mean() < .60:
            continue
        xy[i:j+1] = curve
        state[i:j+1] = 1
        clockwise = cv2.contourArea(curve.astype(np.float32), oriented=True)>0
        loops.append((i,j,'clockwise' if clockwise else 'counterclockwise'))
    return loops
