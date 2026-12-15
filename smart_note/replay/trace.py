"""Traced mode: match the measured tip path onto the ink, like map matching a GPS track.

The tip position measured from the LED (and the gyro) has the right motion but
is off by 10-20 px, the size of the parts of a letter. Giving every ink pixel
the time of the nearest tip sample therefore mixes up neighbouring strokes
(the loop of a g before its bowl). Here the pen may only move along the ink
centreline, continuously, in the direction the tip moved; leaving the ink
(pen up) and landing elsewhere costs extra. A hidden Markov model with one
state per centreline pixel plus an "air" state is decoded with Viterbi
(Newson and Krumm 2009 do the same for GPS on roads). The order then comes
only from the measurement: a T written as cross bar first, or the stem first,
or in one stroke with a loop, replays the way it was written.

Inputs are in final-photo coordinates: tip times and positions, the ink mask,
and optionally the video brackets (each ink pixel was blank at `lower` and
inked at `upper`).
"""
import heapq

import cv2
import numpy as np

PARAMS = dict(
    sigma_px=7.,          # tip position error after the slow offset correction
    radius_px=34.,        # farthest move along the ink between two samples
    step_px=5.,           # tolerance between ink and tip displacement per step
    detour_px=8.,         # penalty scale for going round instead of straight
    pen_up=4.5,           # log cost to lift or land the pen
    air=-3.2,             # log likelihood of being in the air, per sample
    early=-6.,            # pen on ink the video shows as still blank
    late=-2.5,            # pen on ink the video already shows (retracing, or passing over)
    offset_sigma_s=.8,    # time scale of the slow LED-to-tip offset drift
    offset_reach_px=22.,  # samples farther than this from ink do not pull the offset
    rate_hz=50.,          # samples are thinned to this rate
    write_speed=550.,     # px/s (640 px wide): faster than this is moving in the air
)


def contact_from_speed(t, tip, scale, params=PARAMS):
    """Pen on paper is slow; sweeping the pen into view or to the next word is fast."""
    if len(t) < 3:
        return np.full(len(t), .8)
    v = np.gradient(tip, t, axis=0)
    speed = np.linalg.norm(v, axis=1)
    k = np.ones(5) / 5
    speed = np.convolve(np.pad(speed, 2, mode='edge'), k, 'valid')
    limit = params['write_speed'] * scale
    return np.clip(.9 - .85 * (speed - limit) / limit, .05, .9)


def centreline(mask):
    """1 px wide centreline of the ink, as pixel coordinates (x, y)."""
    from ..vision.extract_ink import skeletonize
    skeleton = skeletonize(mask)
    ys, xs = np.nonzero(skeleton)
    return np.column_stack([xs, ys]).astype(float), skeleton


def neighbours(coords, radius):
    """For each centreline pixel, every pixel within `radius` along the line and its distance."""
    index = {(int(x), int(y)): i for i, (x, y) in enumerate(coords)}
    steps = [(dx, dy, np.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    adjacent = [[(index[(int(x) + dx, int(y) + dy)], w) for dx, dy, w in steps
                 if (int(x) + dx, int(y) + dy) in index] for x, y in coords]
    lists = []
    for source in range(len(coords)):
        best = {source: 0.}
        heap = [(0., source)]
        while heap:
            d, i = heapq.heappop(heap)
            if d > best.get(i, np.inf):
                continue
            for j, w in adjacent[i]:
                nd = d + w
                if nd <= radius and nd < best.get(j, np.inf):
                    best[j] = nd
                    heapq.heappush(heap, (nd, j))
        lists.append(best)
    width = max(len(b) for b in lists)
    idx = np.full((len(coords), width), -1, np.int32)
    dist = np.full((len(coords), width), np.inf)
    for i, best in enumerate(lists):
        idx[i, :len(best)] = list(best)
        dist[i, :len(best)] = list(best.values())
    return idx, dist, adjacent


def _path(adjacent, a, b, radius):
    """Pixels on the shortest centreline path from a to b (inclusive)."""
    best, parent = {a: 0.}, {a: None}
    heap = [(0., a)]
    while heap:
        d, i = heapq.heappop(heap)
        if i == b:
            break
        if d > best[i]:
            continue
        for j, w in adjacent[i]:
            nd = d + w
            if nd <= radius + 2 and nd < best.get(j, np.inf):
                best[j], parent[j] = nd, i
                heapq.heappush(heap, (nd, j))
    if b not in parent:
        return [a, b]
    out = [b]
    while out[-1] != a:
        out.append(parent[out[-1]])
    return out[::-1]


def _smooth(t, values, sigma, rate=50.):
    """Gaussian sum over time (not normalised), on a uniform grid for speed."""
    grid = np.arange(t[0], t[-1] + .5 / rate, 1 / rate)
    binned = np.bincount(np.clip(np.rint((t - t[0]) * rate).astype(int), 0, len(grid) - 1),
                         weights=values, minlength=len(grid))
    half = int(3 * sigma * rate)
    kernel = np.exp(-.5 * (np.arange(-half, half + 1) / (sigma * rate)) ** 2)
    smooth = np.convolve(binned, kernel, 'same') if len(binned) >= len(kernel) else \
        np.convolve(np.pad(binned, half), kernel, 'valid')[:len(binned)]
    return np.interp(t, grid, smooth)


def correct_offset(t, tip, coords, shape, params=PARAMS):
    """Remove the slow drift between tip and ink (LED yaw, paper shift) by local ICP in time."""
    occupied = np.ones(shape, np.uint8)
    xs, ys = coords[:, 0].astype(int), coords[:, 1].astype(int)
    occupied[ys, xs] = 0
    label_of = np.zeros(shape, np.int32)
    _, labels = cv2.distanceTransformWithLabels(occupied, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    label_of[ys, xs] = np.arange(len(coords))
    lookup = np.zeros(labels.max() + 1, np.int32)
    lookup[labels[ys, xs]] = np.arange(len(coords))
    h, w = shape
    scale = w / 640.
    fixed = tip.copy()
    for _ in range(3):
        px = np.clip(np.rint(fixed[:, 0]).astype(int), 0, w - 1)
        py = np.clip(np.rint(fixed[:, 1]).astype(int), 0, h - 1)
        nearest = coords[lookup[labels[py, px]]]
        residual = nearest - fixed
        d = np.linalg.norm(residual, axis=1)
        weight = np.exp(-.5 * (d / (params['offset_reach_px'] * scale)) ** 2)
        weight[d > 2 * params['offset_reach_px'] * scale] = 0
        wsum = _smooth(t, weight, params['offset_sigma_s'])
        drift = np.column_stack([_smooth(t, weight * residual[:, a], params['offset_sigma_s'])
                                 for a in range(2)]) / np.maximum(wsum, 1e-6)[:, None]
        fixed = fixed + np.where(wsum[:, None] > 1e-3, drift, 0.)
    return fixed


def decode(t, tip, coords, idx, dist, lower=None, upper=None, contact=None, params=PARAMS, scale=1.):
    """Viterbi over centreline pixels plus air. Returns the state per sample (-1 for air)."""
    n, s = len(t), len(coords)
    sigma = params['sigma_px'] * scale
    valid = idx >= 0
    safe = np.where(valid, idx, 0)
    score = np.full(s + 1, -np.inf)
    score[s] = 0.
    back = np.zeros((n, s + 1), np.int32)
    offsets = coords[safe] - coords[:, None, :]          # displacement from i to its neighbour
    for k in range(n):
        d2 = np.sum((coords - tip[k]) ** 2, axis=1)
        emit = -.5 * d2 / sigma ** 2
        if lower is not None:
            emit = emit + np.where(np.isfinite(lower) & (t[k] < lower - .1), params['early'], 0.)
            emit = emit + np.where(np.isfinite(upper) & (t[k] > upper + .3), params['late'], 0.)
        air = params['air']
        if contact is not None:
            # Probability that the pen is on the paper at this sample.
            emit = emit + np.log(contact[k])
            air += np.log(1 - contact[k])
        if k == 0:
            new = np.r_[emit + score[s] - params['pen_up'], air]
            back[k] = s
            score = new
            continue
        move = tip[k] - tip[k - 1]
        gap = max(1., (t[k] - t[k - 1]) / .04)
        # From i to idx[i, j]; scores are gathered for the destination below.
        error = np.linalg.norm(offsets - move, axis=2)
        detour = dist - np.linalg.norm(offsets, axis=2)
        trans = -(error / (params['step_px'] * scale * gap)) - detour / (params['detour_px'] * scale)
        trans = np.where(valid, trans, -np.inf)
        # Push from every source to its neighbours, keeping the best per destination.
        cand = (score[:s, None] + trans).ravel()
        dest = safe.ravel()
        order = np.lexsort((-cand, dest))
        first = np.r_[True, dest[order][1:] != dest[order][:-1]]
        best = np.full(s, -np.inf)
        arg = np.full(s, s, np.int32)
        chosen = order[first]
        best[dest[chosen]] = cand[chosen]
        arg[dest[chosen]] = chosen // idx.shape[1]
        land = score[s] - params['pen_up']
        landed = land > best
        best = np.where(landed, land, best)
        arg = np.where(landed, s, arg)
        top = int(np.argmax(score[:s]))
        lift = score[top] - params['pen_up']
        new = np.r_[best + emit, max(lift, score[s]) + air]
        back[k, :s] = arg
        back[k, s] = top if lift > score[s] else s
        score = new
    state = np.empty(n, np.int32)
    state[-1] = int(np.argmax(score))
    for k in range(n - 1, 0, -1):
        state[k - 1] = back[k, state[k]]
    return np.where(state == s, -1, state)


SIMILAR = 1.2    # runs within 20% of each other count as equally good
FITS_S = 1.     # a silent pass's time must lie this close to the heard ink around it
SILENT_RUN = .35  # with the microphone, runs heard less than this are only a fallback (take 24: sweeps .13-.29, writing mostly > .5)


def visit_times(t, state, adjacent, radius, sound=None):
    """Time each centreline pixel was written, from the matched path.

    A pixel may be passed more than once: retracing inside a letter (up the
    stem of an n), but also bringing the pen to the next word or line, which
    can graze ink that is written only later (take 24: the tops of "my" when
    moving from line 1 to line 2, the h of "Yeah" while landing). Writing is
    a long continuous run along the ink; such passes are short. So each pixel
    takes its time from the run that covers the most ink (counted twice when
    the pen was heard throughout), and the first time within that run.

    Returns (times, fallback). With the microphone, runs in which the pen was
    never heard go to `fallback` only: such ink is first timed from the
    heard ink it connects to, and takes the silent run's time only when it
    connects to none (a light, quick e).
    """
    n = len(adjacent)
    heard = np.zeros(len(t), bool) if sound is None else np.nan_to_num(sound) >= .5
    split = sound is not None and heard.any()
    best = {False: (np.full(n, -1.), np.full(n, np.inf)), True: (np.full(n, -1.), np.full(n, np.inf))}
    k = 0
    while k < len(t):
        if state[k] < 0:
            k += 1
            continue
        end = k
        while end + 1 < len(t) and state[end + 1] >= 0:
            end += 1
        times = {state[k]: t[k]}
        for j in range(k + 1, end + 1):
            path = _path(adjacent, state[j - 1], state[j], radius)
            for i, p in enumerate(path):
                stamp = t[j - 1] + (t[j] - t[j - 1]) * i / max(1, len(path) - 1)
                if stamp < times.get(p, np.inf):
                    times[p] = stamp
        share = heard[k:end + 1].mean()
        best_score, best_time = best[split and share < SILENT_RUN]
        score = len(times) * (1. + share)
        for p, stamp in times.items():
            if score > best_score[p] * SIMILAR:            # clearly the better run
                best_score[p], best_time[p] = score, stamp
            elif score * SIMILAR >= best_score[p]:          # about as good: the earlier one
                best_score[p] = max(score, best_score[p])
                best_time[p] = min(stamp, best_time[p])
        k = end + 1
    return best[False][1], best[True][1]


def spread(first, adjacent, steps=None):
    """Untimed centreline takes the time of the nearest timed pixel along the
    line, at most `steps` pixels away (None: any distance). In place."""
    from collections import deque
    hops = np.where(np.isfinite(first), 0, -1)
    queue = deque(np.flatnonzero(hops == 0))
    while queue:
        i = queue.popleft()
        if steps is not None and hops[i] >= steps:
            continue
        for j, _ in adjacent[i]:
            if hops[j] < 0:
                hops[j] = hops[i] + 1
                first[j] = first[i] + 1e-3
                queue.append(j)
    return first


def components(inside, adjacent):
    """Connected groups of centreline pixels where `inside` is set."""
    seen = ~inside.copy()
    for start in np.flatnonzero(inside):
        if seen[start]:
            continue
        seen[start] = True
        part, stack = [start], [start]
        while stack:
            i = stack.pop()
            for j, _ in adjacent[i]:
                if not seen[j]:
                    seen[j] = True
                    part.append(j)
                    stack.append(j)
        yield np.array(part)


def trace(t, tip, mask, lower=None, upper=None, xy=None, contact=None, params=PARAMS, sound=None):
    """Reveal time per ink pixel from a matched pen path. Returns (times, info).

    `sound` is a contact prior from the microphone at the tip times (NaN where
    there is none): hearing the pen overrides the speed rule (fast cursive),
    silence lowers the chance that the pen is writing.
    """
    h, w = mask.shape
    scale = w / 640.
    coords, skeleton = centreline(mask)
    if len(coords) < 5 or len(t) < 5:
        raise ValueError('Too little ink or tip data to trace')
    ok = np.isfinite(tip).all(axis=1)
    t, tip = t[ok], tip[ok]
    contact = None if contact is None else contact[ok]
    sound = None if sound is None else np.asarray(sound, float)[ok]
    keep, last = [], -np.inf
    for k, stamp in enumerate(t):
        if stamp - last >= .98 / params['rate_hz']:
            keep.append(k)
            last = stamp
    t, tip = t[keep], tip[keep]
    contact = None if contact is None else contact[keep]
    sound = None if sound is None else sound[keep]
    fixed = correct_offset(t, tip, coords, mask.shape, params)
    moving = contact_from_speed(t, fixed, scale, params)
    contact = moving if contact is None else np.minimum(contact, moving)
    if sound is not None:
        heard = np.isfinite(sound) & (sound >= .5)
        quiet = np.isfinite(sound) & (sound < .5)
        contact = np.where(heard, np.maximum(contact, np.nan_to_num(sound)), contact)
        contact = np.where(quiet, np.minimum(contact, np.nan_to_num(sound, nan=1.)), contact)
    lo = up = None
    if lower is not None and xy is not None:
        at = np.full(mask.shape, -1, np.int64)
        at[xy[:, 1].astype(int), xy[:, 0].astype(int)] = np.arange(len(xy))
        k = at[coords[:, 1].astype(int), coords[:, 0].astype(int)]
        lo = np.where(k >= 0, lower[np.maximum(k, 0)], np.nan)
        up = np.where(k >= 0, upper[np.maximum(k, 0)], np.nan)
    idx, dist, adjacent = neighbours(coords, params['radius_px'] * scale)
    state = decode(t, fixed, coords, idx, dist, lo, up, contact, params, scale)
    first, fallback = visit_times(t, state, adjacent, params['radius_px'] * scale, sound)
    visited = np.isfinite(first) | np.isfinite(fallback)
    # Ink the path missed takes the time of the heard ink it continues along the
    # line (take 24: the middle of the m in "me"). Lines joined to no heard ink
    # keep a silent pass's time only where it lies within FITS_S of the nearest
    # heard ink: the light e of "Yeah", written between its Y and a, does; ink
    # grazed while moving on (the h of "Yeah" 4 s early, part of the m in "me"
    # 7 s late) does not and is left to the image fill. Ink farther than two
    # sample steps from heard ink is marked `silent`, for the video to time.
    steps = int(2 * params['radius_px'] * scale)
    near = spread(first.copy(), adjacent, steps)
    spread(first, adjacent)
    heard_px = np.isfinite(first)
    hx, hy = coords[heard_px, 0].astype(int), coords[heard_px, 1].astype(int)
    for part in components(~heard_px, adjacent):
        fb = fallback[part]
        if not np.isfinite(fb).any():
            continue
        if heard_px.any():
            canvas = np.full(mask.shape, 255, np.uint8)
            canvas[coords[part, 1].astype(int), coords[part, 0].astype(int)] = 0
            gap = cv2.distanceTransform(canvas, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[hy, hx]
            around = first[heard_px][gap <= gap.min() + params['radius_px'] * scale / 3]
            fb = np.where((fb >= around.min() - FITS_S) & (fb <= around.max() + FITS_S), fb, np.inf)
        first[part] = fb
    spread(first, adjacent)
    timed = np.isfinite(first)
    silent = ~np.isfinite(near) if sound is not None else np.zeros(len(first), bool)
    canvas = np.ones(mask.shape, np.uint8)
    cx, cy = coords[timed, 0].astype(int), coords[timed, 1].astype(int)
    canvas[cy, cx] = 0
    if not timed.any():
        raise ValueError('Matched path never touched the ink')
    _, labels = cv2.distanceTransformWithLabels(canvas, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.full(labels.max() + 1, np.inf)
    lookup[labels[cy, cx]] = first[timed]
    times = np.where(mask, lookup[labels], np.inf)
    # Every centreline pixel, timed or not, says whether ink near it is silent.
    canvas = np.ones(mask.shape, np.uint8)
    ax, ay = coords[:, 0].astype(int), coords[:, 1].astype(int)
    canvas[ay, ax] = 0
    _, nearest = cv2.distanceTransformWithLabels(canvas, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    quiet = np.zeros(nearest.max() + 1, bool)
    quiet[nearest[ay, ax]] = silent
    lifts = int(np.sum((state[1:] < 0) & (state[:-1] >= 0)))
    info = dict(method='traced_path', samples=int(len(t)), centreline_px=int(len(coords)),
                reached_fraction=float(visited.mean()), timed_fraction=float(timed.mean()),
                pen_lifts=lifts, on_ink_fraction=float((state >= 0).mean()),
                sound_heard_fraction=None if sound is None else float(np.mean(np.nan_to_num(sound) >= .5)),
                offset_correction_px=float(np.median(np.linalg.norm(fixed - tip, axis=1))),
                start_s=float(np.min(first[timed])), end_s=float(np.max(first[timed])))
    # Ink no heard pass came near: the caller prefers the video's time for it.
    return times, info, dict(state=state, coords=coords, tip=fixed, t=t, silent=mask & quiet[nearest])


def global_offset(points, mask, search_px=130):
    """LED-to-tip offset that puts the most LED samples on the ink centreline."""
    coords, skeleton = centreline(mask)
    h, w = mask.shape
    scale = w / 640.
    distance = cv2.distanceTransform((~skeleton).astype(np.uint8), cv2.DIST_L2, 5)
    near = (distance <= 4 * scale).astype(np.float32)
    points = points[np.isfinite(points).all(axis=1)]
    best, offset = -1., np.zeros(2)
    for step, centre, reach in ((6, np.zeros(2), search_px * scale), (2, None, 8 * scale)):
        centre = offset if centre is None else centre
        grid = np.arange(-reach, reach + 1e-6, step * scale)
        for dx in grid:
            for dy in grid:
                p = points + centre + (dx, dy)
                x, y = np.rint(p[:, 0]).astype(int), np.rint(p[:, 1]).astype(int)
                inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                hits = near[y[inside], x[inside]].sum()
                if hits > best:
                    best, offset = hits, centre + (dx, dy)
    return offset, float(best / max(len(points), 1))
