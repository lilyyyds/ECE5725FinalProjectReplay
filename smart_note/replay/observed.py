"""Observed replay: time each ink pixel from the video, then refine with the LED.

The final photo says WHERE the ink is. The video says WHEN it appeared, but only
inside a bracket [last seen blank, first seen inked], because the hand and the
sensor board hide the tip while it writes. The LED, shifted by a fitted
LED-to-tip offset, picks the moment inside that bracket when the tip passed.

Design choices for a blurry, auto-exposed camera:
* Every frame is divided by a robust gain against the final photo, then by a
  smooth local gain measured on nearby clean paper. This removes auto exposure
  and soft hand shadows, which are larger than the ink contrast itself.
* Pixels much darker (or more colorful) than both the start and the final page
  are occluded: they are skipped, never treated as ink or as paper.
* Ink state is a score s = (before - frame) / (before - after), averaged over a
  small patch inside the mask: 0 is blank paper, 1 is final ink.

No thresholds depend on the particular word written. All are in gray levels
or seconds and are collected in PARAMS.
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

PARAMS = dict(
    occlusion_margin=14.,      # gray levels darker than both references -> occluded
    occlusion_saturation=40,   # HSV saturation above the final photo -> skin or board
    occlusion_grow_px=5,       # dilate occluders so their blurred edges are skipped
    occluder_min_px=7,         # dark areas narrower than this are ink, not occluders
    ink_slack_px=2,            # ink may sit this far off its mask (local page squeeze)
    min_contrast=6.,           # ink pixels with weaker before/after contrast are not scored
    ink_score=.62,             # score above this is inked
    blank_score=.30,           # score below this is blank paper
    settle_fraction=.8,        # after the reveal, this share of known frames must stay inked
    min_ink_frames=2,
    led_radius_px=18.,         # tip must pass this close to a pixel to retime it
    offset_window_s=2.5,       # LED-to-tip offset is refitted on this time scale
    offset_search_px=130,
    max_hidden_s=.6,           # fresh ink is rarely hidden longer than this behind the board
)


def _gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def exposure_gain(gray, reference, valid=None, q=85):
    """Auto-exposure gain of a frame against a reference page.

    A hand can cover most of the frame and is darker than paper, so the median
    ratio is biased; a high percentile still lands on visible paper."""
    ratio = gray / np.maximum(reference, 1)
    ratio = ratio[valid] if valid is not None else ratio.ravel()
    return max(float(np.percentile(ratio, q)), 1e-3)


def register_frames(frames, after, new_ink, min_cc=.85, min_texture=300, border=.06, max_step_px=6.,
                    max_shift_px=45.):
    """Per-frame translation from final-photo coordinates to frame coordinates.

    The writing hand pushes the paper by up to ~40 px and it often springs back,
    so one page transform is not enough. Tracking runs backward from the end,
    where the clean page matches the final photo. The template is a running
    page estimate: it starts as the final photo and every registered frame
    overwrites its unoccluded pixels, so ink not yet written disappears from
    the template as we go back in time. When the page already holds enough
    older writing, that static texture is used instead, which is more robust.
    Unmatched frames are interpolated in time.
    """
    h, w = after.shape
    inner = np.zeros((h, w), bool)
    by, bx = int(h * border), int(w * border)
    inner[by:h - by, bx:w - bx] = True       # ignore objects at the frame edge
    # Stop when the correlation gains less than 1e-3 per step. A tighter stop
    # (1e-4) took 2-3x longer and moved the estimate by about 0.5 px, the
    # same as running more iterations: the extra work was not more accurate.
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-3)
    shifts = np.full((len(frames), 2), np.nan)
    page = after.astype(np.float32).copy()
    zone = cv2.dilate(new_ink.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    # With enough older writing, match on it alone: new ink is still changing.
    # Older writing means thin dark strokes on the paper, not big objects
    # (desk, clip, camera mount) that may stay put while the paper slides.
    strokes = cv2.morphologyEx(after.astype(np.float32), cv2.MORPH_BLACKHAT,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 8
    strokes = cv2.dilate(strokes.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    old_only = inner & strokes & (cv2.dilate(new_ink.astype(np.uint8), np.ones((15, 15), np.uint8)) == 0)
    still_page = cv2.GaussianBlur(after.astype(np.float32), (0, 0), 2)
    still_grad = np.hypot(cv2.Sobel(still_page, cv2.CV_32F, 1, 0), cv2.Sobel(still_page, cv2.CV_32F, 0, 1))
    use_old = int(((still_grad > 12) & old_only).sum()) >= 2 * min_texture
    last = np.eye(2, 3, dtype=np.float32)
    accepted = None
    for i in range(len(frames) - 1, -1, -1):
        gray = _gray(frames[i]).astype(np.float32)
        gray /= exposure_gain(gray, page)
        aligned = cv2.warpAffine(gray, last, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REPLICATE)
        occ = cv2.morphologyEx((np.abs(aligned - page) > 25).astype(np.uint8), cv2.MORPH_OPEN,
                               np.ones((5, 5), np.uint8))
        free = (cv2.dilate(occ, np.ones((15, 15), np.uint8)) == 0) & (old_only if use_old else inner)
        if use_old:
            template, grad = still_page, still_grad
        else:
            template = cv2.GaussianBlur(page, (0, 0), 2)
            grad = np.hypot(cv2.Sobel(template, cv2.CV_32F, 1, 0), cv2.Sobel(template, cv2.CV_32F, 0, 1))
        if (not use_old and free.mean() < .2) or int(((grad > 12) & free).sum()) < min_texture:
            continue
        free8 = free.astype(np.uint8)
        blurred = cv2.GaussianBlur(gray, (0, 0), 2)
        fill = np.where(free, blurred, float(np.median(blurred)))
        tm = np.where(free, template, float(np.median(template)))
        (dx, dy), _ = cv2.phaseCorrelate(tm.astype(np.float32), fill.astype(np.float32))
        for init in (last, np.array([[1, 0, dx], [0, 1, dy]], np.float32)):
            try:
                cc, warp = cv2.findTransformECC(template, blurred, init.copy(), cv2.MOTION_TRANSLATION,
                                                criteria, free8, 1)
            except cv2.error:
                continue
            limit = 15. if accepted is None else min(max_step_px * (accepted - i), 20.)
            if (cc >= min_cc and np.abs(warp[:, 2] - last[:, 2]).max() <= limit
                    and np.abs(warp[:, 2]).max() <= max_shift_px):
                last, accepted = warp, i
                shifts[i] = warp[:, 2]
                if use_old:
                    break
                # Refresh the page estimate where this frame clearly shows paper or ink.
                reg = cv2.warpAffine(gray, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_REPLICATE)
                # Only new ink changes over time; going back it turns lighter.
                still = (cv2.dilate((reg < page - 12).astype(np.uint8),
                                    np.ones((15, 15), np.uint8)) == 0)
                lighter = zone & still & (reg > page + 6) & (reg < page + 40)
                page = np.where(lighter, reg, page)
                break
    ok = np.isfinite(shifts[:, 0])
    if not ok.any():
        return np.zeros((len(frames), 2)), 0.
    idx = np.arange(len(frames))
    for a in range(2):
        shifts[:, a] = np.interp(idx, idx[ok], shifts[ok, a])
    return shifts, float(ok.mean())


def saturation_reference(frames, step=3, scale=2):
    """Per-pixel saturation of the bare page (paper and ink): a low percentile
    over time, not the median, because a hand resting on one part of the page
    for most of the take would otherwise become the reference there (take 23:
    the right side, where skin then never stood out as an occluder).

    The saved page photos are grayscale, so the color reference comes from the
    video. Saturation is smooth, so a half-size stack keeps memory small."""
    h, w = frames[0].shape[:2]
    picks = range(0, len(frames), step)
    sats = np.empty((len(picks), (h + scale - 1) // scale, (w + scale - 1) // scale), np.uint8)
    for k, i in enumerate(picks):
        # Copy the small slice so the full-size HSV image can be freed at once.
        sats[k] = cv2.cvtColor(frames[i][::scale, ::scale], cv2.COLOR_BGR2HSV)[..., 1]
    low = len(picks) // 10                     # 10th percentile, in place of uint8
    small = np.partition(sats, low, axis=0)[low]
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.int16)


def warp_to_final(frame, shift):
    m = np.array([[1, 0, -shift[0]], [0, 1, -shift[1]]], np.float32)
    return cv2.warpAffine(frame, m, (frame.shape[1], frame.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def normalize(frame_bgr, before, after, ink, params=PARAMS):
    """Return (corrected gray, occluded mask) for one frame, in final-photo exposure."""
    gray = _gray(frame_bgr).astype(np.float32)
    lo = np.minimum(before, after)
    # Global gain from pixels that look like paper in both references.
    paper = ~ink
    gray /= exposure_gain(gray, after, paper)
    occluded = gray < lo - params['occlusion_margin']
    # Hands, pen and IMU board are wide; ink is thin. Fresh ink reads darker than
    # the dry ink of the reference (take 23: 78 against 102), and ink a pixel or
    # two off its mask lands on paper: neither may hide the stroke it belongs to.
    k = params['occluder_min_px']
    occluded = cv2.morphologyEx(occluded.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) > 0
    if frame_bgr.ndim == 3:
        sat = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)[..., 1].astype(np.int16)
        occluded |= sat > params['_after_sat'] + params['occlusion_saturation']
    k = 2 * params['occlusion_grow_px'] + 1
    occluded = cv2.dilate(occluded.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    # Local gain on clean paper removes soft shadows next to the hand.
    weight = (paper & ~occluded).astype(np.float32)
    num = cv2.GaussianBlur(gray * weight, (0, 0), 12)
    den = cv2.GaussianBlur(after * weight, (0, 0), 12)
    local = np.where(den > 1, num / np.maximum(den, 1e-3), 1.)
    gray /= np.clip(local, .5, 2.)
    return gray, occluded


def ink_states(frames, before, after, mask, params=PARAMS):
    """Per frame and ink pixel: 1 inked, 0 blank, -1 unknown. Also per-frame occlusion."""
    # The page is registered as one piece, but under a resting hand part of it
    # can be squeezed by 2-3 px (take 23: the right side, while the left was
    # still in place), which moves thin ink off its mask. So each pixel reads
    # the darkest value within `ink_slack_px` - in the frame and, to compare
    # like with like, in both references.
    r = params['ink_slack_px']
    near = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    before_n, after_n = cv2.erode(before, near), cv2.erode(after, near)
    contrast = before_n - after_n
    scored = mask & (before - after >= params['min_contrast']) & (contrast >= params['min_contrast'])
    ys, xs = np.nonzero(mask)
    states = np.full((len(frames), len(ys)), -1, np.int8)
    for i in range(len(frames)):
        gray, occ = normalize(frames[i], before, after, mask, params)
        gray = cv2.erode(gray, near)      # occluders are grown by more than r, so none leaks in
        score = np.where(scored & ~occ, (before_n - gray) / np.maximum(contrast, 1), 0).astype(np.float32)
        w = (scored & ~occ).astype(np.float32)
        # Patch average inside the mask suppresses blur and sensor noise.
        num = cv2.boxFilter(score * w, -1, (5, 5), normalize=False)
        den = cv2.boxFilter(w, -1, (5, 5), normalize=False)
        avg = np.where(den >= 3, num / np.maximum(den, 1e-6), np.nan)
        s = avg[ys, xs]
        known = np.isfinite(s) & ~occ[ys, xs]
        st = np.full(len(ys), -1, np.int8)
        st[known & (s >= params['ink_score'])] = 1
        st[known & (s <= params['blank_score'])] = 0
        states[i] = st
    return states, (ys, xs), None


def brackets(states, t, params=PARAMS, block=1024):
    """For every pixel: (lower, upper) bound on when it was written, inf if never settled.

    upper = first inked frame after which inked dominates known frames.
    lower = last blank frame before upper (or -inf if never seen blank).
    Pixels are processed in blocks to keep the frame x pixel temporaries small.
    """
    n = states.shape[1]
    lower, upper = np.full(n, -np.inf), np.full(n, np.inf)
    idx = np.arange(len(t))[:, None]
    count = np.int16 if len(t) < 32000 else np.int32   # frame counts must not overflow
    for a in range(0, n, block):
        st = states[:, a:a + block]
        ink_after = np.cumsum((st == 1)[::-1], axis=0, dtype=count)[::-1]
        known_after = np.cumsum((st >= 0)[::-1], axis=0, dtype=count)[::-1]
        settled = (st == 1) & (ink_after >= params['min_ink_frames']) & \
                  (ink_after >= params['settle_fraction'] * np.maximum(known_after, 1))
        any_settled = settled.any(axis=0)
        first = np.argmax(settled, axis=0)
        upper[a:a + block] = np.where(any_settled, t[first], np.inf)
        blank_before = (st == 0) & (idx < first[None, :])
        has_blank = blank_before.any(axis=0)
        last_blank = len(t) - 1 - np.argmax(blank_before[::-1], axis=0)
        lower[a:a + block] = np.where(has_blank, t[last_blank], -np.inf)
    return lower, upper


def fit_offsets(led, lower, upper, xy, params=PARAMS):
    """Vote for the LED-to-tip offset in sliding windows. Returns times and offsets."""
    good = np.isfinite(upper) & (upper - lower <= params['max_hidden_s'])
    ok = np.isfinite(led[:, 1])
    lt, lp = led[ok, 0], led[ok, 1:]
    if good.sum() < 20 or len(lt) < 10:
        return None
    r = params['offset_search_px']
    votes, stamps = [], []
    for i in np.flatnonzero(good):
        a, b = np.searchsorted(lt, [lower[i], upper[i]])
        if b - a < 1 or b - a > 20:
            continue
        for k in range(a, b):
            d = xy[i] - lp[k]
            if np.all(np.abs(d) <= r):
                votes.append(d)
                stamps.append(lt[k])
    if len(votes) < 30:
        return None
    votes, stamps = np.array(votes), np.array(stamps)
    centers = np.arange(lt[0], lt[-1] + .5, .5)
    offsets = []
    for c in centers:
        sel = np.abs(stamps - c) <= params['offset_window_s'] / 2
        if sel.sum() < 30:
            offsets.append([np.nan, np.nan])
            continue
        hist, xe, ye = np.histogram2d(votes[sel, 0], votes[sel, 1], bins=2 * r // 4,
                                      range=[[-r, r], [-r, r]])
        hist = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), 1.5)
        sigma = params.get('offset_prior_sigma_px')
        if sigma:
            # A calibrated offset is the origin here: prefer peaks near it without capping them.
            cx, cy = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
            hist *= np.exp(-(cx[:, None] ** 2 + cy[None, :] ** 2) / (2 * sigma ** 2))
        j, k = np.unravel_index(np.argmax(hist), hist.shape)
        offsets.append([(xe[j] + xe[j + 1]) / 2, (ye[k] + ye[k + 1]) / 2])
    offsets = np.array(offsets)
    valid = np.isfinite(offsets[:, 0])
    if not valid.any():
        return None
    for axis in range(2):
        offsets[:, axis] = np.interp(centers, centers[valid], offsets[valid, axis])
    return centers, offsets


def refine_with_led(led, lower, upper, xy, offsets, params=PARAMS):
    """Pick a writing time for each pixel from its video bracket and the LED.

    Reliable pixels (seen blank shortly before they were seen inked) keep their
    reveal time unless the shifted LED passed within `led_radius_px` inside the
    bracket. Pixels that stayed hidden for long, typically under the hand until
    it left, get a time only if the LED passed them; otherwise they are NaN and
    are interpolated along the stroke later. Source: 0 none, 1 video, 2 LED.
    """
    reliable = np.isfinite(upper) & (upper - lower <= params['max_hidden_s'])
    times = np.where(reliable, upper, np.nan)
    source = reliable.astype(np.int8)
    if offsets is None:
        return times, source, None, reliable
    centers, off = offsets
    ok = np.isfinite(led[:, 1])
    lt = led[ok, 0]
    tip = led[ok, 1:] + np.column_stack([np.interp(lt, centers, off[:, a]) for a in range(2)])
    for i in np.flatnonzero(np.isfinite(upper)):
        lo = lower[i] if np.isfinite(lower[i]) else lt[0]
        a, b = np.searchsorted(lt, [lo - .05, upper[i] + .02])
        if b <= a:
            continue
        d = np.linalg.norm(tip[a:b] - xy[i], axis=1)
        near = np.flatnonzero(d <= params['led_radius_px'])
        if not len(near):
            continue
        # The hand hovers before writing and moves on afterwards, so the last
        # pass before the reveal is the writing pass, not the closest one.
        run = near[np.r_[0, np.flatnonzero(np.diff(near) > 1) + 1][-1]:]
        k = run[np.argmin(d[run])]
        times[i] = lt[a + k]
        source[i] = 2
    return times, source, tip, reliable


def read_activity(session, results):
    """IMU motion activity (dimensionless) on the video clock, or None without an IMU."""
    path = Path(results) / 'motion.csv'
    if not path.exists():
        return None
    rows = list(csv.DictReader(open(path)))
    origin = int(next(csv.DictReader(open(Path(session) / 'frames.csv')))['timestamp_ns']) / 1e9
    t = np.array([int(r['timestamp_ns']) for r in rows]) / 1e9 - origin
    a = np.array([float(r['activity']) for r in rows])
    if len(t) < 10 or np.any(np.diff(t) <= 0):
        return None
    return t, np.maximum(a, 0.)


def paced_times(start, end, n, activity, floor=.05):
    """n increasing times from start to end, spaced by IMU motion rather than evenly.

    The pen covers more ink while the wrist moves, so equal steps of integrated
    activity mean roughly equal ink distance. A small floor keeps the mapping
    defined while the pen is still. Without an IMU this is linear.
    """
    u = (np.arange(1, n + 1)) / (n + 1)
    if activity is None or not end > start:
        return start + u * (end - start)
    t, a = activity
    grid = np.unique(np.r_[start, t[(t > start) & (t < end)], end])
    level = np.interp(grid, t, a) + floor
    cum = np.r_[0., np.cumsum((level[1:] + level[:-1]) * .5 * np.diff(grid))]
    return np.interp(u * cum[-1], cum, grid)


def along_strokes(times_px, mask, strokes, upper_px=None, lower_px=None, activity=None, max_gap_s=3.,
                  max_spread_s=.6):
    """Make time monotone along each centerline and fill unknown runs.

    Runs of centerline points with no time are filled between their neighbours,
    paced by IMU activity. A run at the end of a stroke ends at the moment its
    ink was uncovered; a run at the start begins no earlier than its last blank
    sighting. Gaps longer than `max_gap_s` are left to the caller. Returns the
    per-pixel time and a per-pixel flag for IMU-paced fills.
    """
    ys, xs = np.nonzero(mask)
    centers = np.zeros(mask.shape, np.uint8)
    for s in strokes:
        p = np.asarray(s['points'])
        centers[p[:, 1], p[:, 0]] = 1
    _, labels = cv2.distanceTransformWithLabels(1 - centers, cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    lab = labels[ys, xs]
    n_labels = labels.max() + 1

    def per_point(values):
        out = np.full(n_labels, np.nan)
        ok = np.isfinite(values)
        if ok.any():
            order = np.lexsort((values[ok], lab[ok]))
            keys, vals = lab[ok][order], values[ok][order]
            starts = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
            ends = np.r_[starts[1:], len(keys)]
            out[keys[starts]] = [np.median(vals[i:j]) for i, j in zip(starts, ends)]
        return out

    point_time = per_point(times_px)
    point_upper = per_point(upper_px) if upper_px is not None else np.full(n_labels, np.nan)
    point_lower = per_point(lower_px) if lower_px is not None else np.full(n_labels, np.nan)
    paced = np.zeros(n_labels, bool)
    for s in strokes:
        p = np.asarray(s['points'])
        keys = labels[p[:, 1], p[:, 0]]
        t = point_time[keys]
        fin = np.isfinite(t)
        if fin.sum() < 3:
            continue
        idx = np.arange(len(t))
        if np.polyfit(idx[fin], t[fin], 1)[0] < 0:
            keys, t, fin = keys[::-1], t[::-1], fin[::-1]
        # Isotonic (pool adjacent violators) on the observed values.
        out = []
        for v in t[fin]:
            out.append([v, 1])
            while len(out) > 1 and out[-2][0] > out[-1][0]:
                v2, n2 = out.pop()
                out[-1] = [(out[-1][0] * out[-1][1] + v2 * n2) / (out[-1][1] + n2), out[-1][1] + n2]
        mono = np.concatenate([[v] * n for v, n in out])
        filled = np.interp(idx, idx[fin], mono)
        anchors = idx[fin]
        # Interior runs: between two anchors.
        for i, j in zip(anchors[:-1], anchors[1:]):
            if j - i > 1 and 0 < filled[j] - filled[i] <= max_gap_s:
                filled[i + 1:j] = paced_times(filled[i], filled[j], j - i - 1, activity)
                paced[keys[i + 1:j]] = True
        # Trailing run: written after the last anchor, before it was uncovered.
        last = anchors[-1]
        if last < len(t) - 1:
            end = np.nanmin(point_upper[keys[last + 1:]]) if np.isfinite(point_upper[keys[last + 1:]]).any() else np.nan
            if np.isfinite(end) and 0 < end - filled[last] <= max_gap_s:
                filled[last + 1:] = paced_times(filled[last], end, len(t) - last - 1, activity)
                paced[keys[last + 1:]] = True
        # Leading run: written before the first anchor, after it was last seen blank.
        first = anchors[0]
        if first > 0:
            begin = np.nanmax(point_lower[keys[:first]]) if np.isfinite(point_lower[keys[:first]]).any() else np.nan
            if np.isfinite(begin) and 0 < filled[first] - begin <= max_gap_s:
                filled[:first] = paced_times(begin, filled[first], first, activity)
                paced[keys[:first]] = True
        # Plateaus: a block of ink first seen in one frame (the board moved
        # away) was written since the previous distinct time. Spread it over
        # that interval, at the IMU's pace, so replay does not jump.
        k = 0
        while k < len(filled):
            e = k
            while e + 1 < len(filled) and filled[e + 1] == filled[k]:
                e += 1
            if e - k >= 2 and k > 0 and np.isfinite(filled[k]):
                begin = max(filled[k - 1], filled[k] - max_spread_s)
                if filled[k] > begin:
                    filled[k:e + 1] = paced_times(begin, filled[k], e - k + 2, activity)[1:]
                    paced[keys[k:e + 1]] = True
            k = e + 1
        point_time[keys] = filled
    result = point_time[lab]
    return np.where(np.isfinite(result), result, np.nan), paced[lab]


def imu_agreement(times, activity, span, window=.12):
    """Does ink appear while the pen moves harder than usual?

    Compares mean IMU activity around measured ink times with the mean over the
    writing span. A ratio above 1 means the video and the IMU agree on when the
    writing happened; about 1 means the IMU adds no timing evidence here.
    """
    if activity is None or not len(times):
        return None
    t, a = activity
    inside = (t >= span[0]) & (t <= span[1])
    if not inside.any():
        return None
    near = np.array([a[(t >= v - window) & (t <= v + window)].mean() for v in times
                     if ((t >= v - window) & (t <= v + window)).any()])
    base = float(a[inside].mean())
    return dict(ink_activity=float(near.mean()), span_activity=base,
                ratio=float(near.mean() / base) if base > 0 else None)


def compress_pauses(reveal, mask, max_pause=.8, kept=.4, lead=.3):
    """Playback times: start at the first ink and shorten idle gaps.

    Long gaps are the hand resting or moving away, not writing. The measured
    times stay in `observed_times`; only the playback clock is compressed.
    """
    fin = mask & np.isfinite(reveal)
    values = np.unique(reveal[fin])
    gaps = np.diff(values)
    cut = np.r_[0., np.cumsum(np.where(gaps > max_pause, gaps - kept, 0.))]
    mapped = values - values[0] - cut + lead
    out = np.full(reveal.shape, np.inf)
    out[fin] = np.interp(reveal[fin], values, mapped)
    return out, float(mapped[-1] + .5)


class VideoFrames:
    """Random access to video frames without holding the whole video in memory.

    Frames are decoded in chunks and only the most recent chunks are kept, so a
    backward pass decodes each chunk once. MJPEG frames are all key frames, so
    seeking is exact; a self-check falls back to reopening and skipping when a
    backend seeks inexactly.
    """

    def __init__(self, path, chunk=32, keep=2):
        self.path, self.chunk, self.keep = str(path), chunk, keep
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise ValueError(f'Cannot open video: {path}')
        self.count = self._count()
        self.cache = {}
        self.exact = True
        if self.count > 2:
            first = self._chunk(0)[1].copy()
            self.cache.clear()
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 1)
            ok, frame = self.cap.read()
            self.exact = ok and np.array_equal(frame, first)

    def _count(self):
        # The container's count can be wrong; count by grabbing, which skips decoding.
        cap, n = cv2.VideoCapture(self.path), 0
        while cap.grab():
            n += 1
        cap.release()
        return n

    def _seek(self, index):
        if self.exact:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        else:
            self.cap.release()
            self.cap = cv2.VideoCapture(self.path)
            for _ in range(index):
                self.cap.grab()

    def _chunk(self, start):
        if start not in self.cache:
            self._seek(start)
            frames = []
            for _ in range(min(self.chunk, self.count - start)):
                ok, frame = self.cap.read()
                if not ok:
                    raise ValueError('Video ended early while reading frames')
                frames.append(frame)
            while len(self.cache) >= self.keep:
                self.cache.pop(next(iter(self.cache)))
            self.cache[start] = frames
        return self.cache[start]

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        start = index - index % self.chunk
        return self._chunk(start)[index - start]

    def close(self):
        self.cap.release()


def active_frames(frames, t, pad_s=.5, keep_tail=6, min_run=3):
    """Indices of the frames worth scoring: while a hand, pen or board is in
    view, padded by `pad_s`, plus the last `keep_tail` frames (the clean final
    page used as the reference). Before the hand comes in, and after it has
    gone until Finish is pressed, the page only shows what the first and last
    frames already show; skipping those frames saves a third of the work on a
    short take (take 28: 259 of 377 frames are active)."""
    n = len(frames)
    if n < 2 * keep_tail:
        return np.arange(n)

    def small(frame):
        g = _gray(frame)
        return cv2.resize(g, (g.shape[1] // 4, g.shape[0] // 4), interpolation=cv2.INTER_AREA).astype(np.float32)

    first, last = small(frames[0]), small(frames[n - 1])
    k = np.ones((3, 3), np.uint8)

    def changed(g, ref):
        g = g / exposure_gain(g, ref)
        return cv2.morphologyEx((np.abs(g - ref) > 25).astype(np.uint8), cv2.MORPH_OPEN, k).mean()

    busy = np.zeros(n, bool)
    for i in range(n):
        g = small(frames[i])
        # Differs from both ends: something is over the page. Ink alone, or
        # paper pushed and left there, differs from one end only.
        busy[i] = changed(g, first) > .01 and changed(g, last) > .01
    # Ignore single-frame flickers: a run of `min_run` frames starts and ends it.
    runs = np.convolve(busy, np.ones(min_run), 'valid') >= min_run
    if not runs.any():
        return np.arange(n)
    start = int(np.flatnonzero(runs)[0])
    end = int(np.flatnonzero(runs)[-1]) + min_run - 1
    lo = int(np.searchsorted(t, t[start] - pad_s))
    hi = int(np.searchsorted(t, t[end] + pad_s, side='right'))
    return np.union1d(np.arange(lo, min(hi, n)), np.arange(n - keep_tail, n))


class Subset:
    """Some of the frames of a video, in order."""

    def __init__(self, frames, index):
        self.frames, self.index = frames, index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, j):
        return self.frames[int(self.index[j])]


def video_reference(frames, photo, count=6):
    """Median of the last registered frames, in the photo's exposure."""
    tail = []
    for i in range(max(0, len(frames) - count), len(frames)):
        gray = _gray(frames[i]).astype(np.float32)
        tail.append(gray / exposure_gain(gray, photo))
    return np.median(tail, axis=0).astype(np.float32)


class Registered:
    """Frames moved onto the final photo, warped only when requested."""

    def __init__(self, frames, shifts):
        self.frames, self.shifts = frames, shifts

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        return warp_to_final(self.frames[index], self.shifts[index])


def read_session(folder):
    folder = Path(folder)
    rows = list(csv.DictReader(open(folder / 'frames.csv')))
    t = np.array([int(r['timestamp_ns']) for r in rows]) / 1e9
    origin = t[0]
    led = None
    if (folder / 'led.csv').exists():
        lr = list(csv.DictReader(open(folder / 'led.csv')))
        led = np.array([[int(r['timestamp_ns']) / 1e9 - origin, float(r['x_px'] or 'nan'),
                         float(r['y_px'] or 'nan')] for r in lr])
    frames = VideoFrames(folder / 'video.avi')
    if len(frames) != len(t):
        raise ValueError('Video frame count does not match frames.csv')
    return t - origin, frames, led


def observed_timing(session, results, out=None, params=PARAMS, use_led=True, use_imu=True):
    """Build reveal_times for an existing processed session. Returns (reveal map, report)."""
    session, results = Path(session), Path(results)
    t, frames, led = read_session(session)
    src = results / 'image'
    mask = cv2.imread(str(src / 'ink_mask.png'), 0) > 0
    meta = json.loads((session / 'metadata.json').read_text())
    after_bgr = cv2.imread(str(session / (meta.get('page_after') or meta['latest_photo'])))
    if after_bgr is None:
        raise ValueError('Final page photo unavailable')
    after = _gray(after_bgr).astype(np.float32)
    before = cv2.imread(str(results / 'aligned_before.png'), 0).astype(np.float32)
    params = dict(params)
    params['_after_sat'] = saturation_reference(frames)
    used = active_frames(frames, t)
    t_all, t = t, t[used]
    shifts, registered = register_frames(Subset(frames, used), after, mask)
    aligned = Registered(Subset(frames, used), shifts)
    # Skipped frames hold the nearest scored frame's paper position (for the LED).
    shifts_all = np.column_stack([np.interp(np.arange(len(t_all)), used, shifts[:, a]) for a in range(2)])
    # Score ink against the video's own last frames (hands out by then): a photo
    # averaged over several frames shows sharp, thin ink lighter than any single frame.
    after = video_reference(aligned, after)
    states, (ys, xs), _ = ink_states(aligned, before, after, mask, params)
    frames.close()
    lower, upper = brackets(states, t, params)
    if led is not None:
        # LED pixels are in camera coordinates; move them onto the paper.
        led = led.copy()
        led[:, 1:] -= shifts_all
    xy = np.column_stack([xs, ys]).astype(float)
    from .. import tip_calibration
    camera_led = led
    calibration = tip_calibration.load(session) if (use_led and led is not None) else None
    prior = np.zeros(2)
    offset_source = None
    if calibration is not None:
        origin = int(next(csv.DictReader(open(session / 'frames.csv')))['timestamp_ns']) / 1e9
        measured = tip_calibration.offsets_at(calibration, session, led[:, 0], origin)
        measured *= mask.shape[1] / calibration.get('image_width', mask.shape[1])
        # The offset that puts the LED path on the ink, fitted on this take,
        # against the calibrated one. In every take so far the fitted offset
        # put 56-71% of LED samples on the ink and the calibration 0-46% (take
        # 29: (-48, +82) against (+5, +95), which timed "video" a second early
        # from the hand landing on the page): keep whichever lands better.
        from .trace import global_offset
        seen_led = np.isfinite(led[:, 1])
        fitted, _ = global_offset(led[seen_led, 1:], mask)
        dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)

        def on_ink(points):
            p = np.round(points).astype(int)
            inside = (p[:, 0] >= 0) & (p[:, 0] < mask.shape[1]) & (p[:, 1] >= 0) & (p[:, 1] < mask.shape[0])
            return float(np.mean(inside & (dist[np.clip(p[:, 1], 0, mask.shape[0] - 1),
                                               np.clip(p[:, 0], 0, mask.shape[1] - 1)] <= 6)))

        calibrated_fit = on_ink(led[seen_led, 1:] + measured[seen_led])
        fitted_fit = on_ink(led[seen_led, 1:] + fitted)
        if fitted_fit > calibrated_fit:
            measured = np.tile(fitted, (len(led), 1))
        offset_source = dict(used='fitted' if fitted_fit > calibrated_fit else 'calibration',
                             fitted_on_ink=round(fitted_fit, 3), calibration_on_ink=round(calibrated_fit, 3))
        # The chosen offset replaces the wide search: votes may only refine it slightly.
        led = led.copy()
        led[:, 1:] += measured
        prior = np.median(measured, axis=0)
        params['offset_prior_sigma_px'] = tip_calibration.PRIOR_SIGMA_PX * mask.shape[1] / 640
    offsets = fit_offsets(led, lower, upper, xy, params) if (use_led and led is not None) else None
    if offsets is None and calibration is not None:
        offsets = (np.array([led[0, 0], led[-1, 0]]), np.zeros((2, 2)))
    times, source, tip, reliable = refine_with_led(led, lower, upper, xy, offsets, params)
    strokes = json.loads((src / 'strokes.json').read_text())['strokes']
    activity = read_activity(session, results) if use_imu else None
    # IMU paces the ink that neither the video nor the LED could time.
    smooth, paced = along_strokes(times, mask, strokes, upper, np.where(np.isfinite(lower), lower, np.nan),
                                  activity)
    # Without any evidence, ink first seen late cannot be placed much earlier
    # by interpolation alone: keep it near the moment it was uncovered.
    guess = (source == 0) & np.isfinite(upper) & ~paced
    smooth[guess] = np.fmax(smooth[guess], upper[guess] - params['max_hidden_s'])
    # Unobserved ink inherits the nearest timed ink in the same component,
    # and only then falls back to the moment it was finally uncovered.
    reveal = np.full(mask.shape, np.inf)
    reveal[ys, xs] = smooth
    from .ink_timing import fill_nearest
    reveal, filled = fill_nearest(reveal, mask, 25.)
    late = ~np.isfinite(reveal[ys, xs])
    reveal[ys[late], xs[late]] = upper[late]
    fin = np.isfinite(reveal[mask])
    both = np.isfinite(upper) & np.isfinite(lower)
    width = upper[both] - lower[both]
    report = dict(method='observed_video_led_imu' if activity is not None else 'observed_video_led',
                  frames=len(t_all),
                  frames_scored=len(t),
                  registered_fraction=registered,
                  max_paper_shift_px=float(np.abs(shifts).max()),
                  timed_fraction=float(np.isfinite(upper).mean()),
                  filled_pixels=int(filled), visible_fraction=float(fin.mean()),
                  led_refined_fraction=float((source == 2).mean()),
                  reliable_fraction=float(reliable.mean()),
                  uncovered_late_fraction=float(late.mean()),
                  bracket_median_s=float(np.median(width)) if width.size else None,
                  bracket_p90_s=float(np.percentile(width, 90)) if width.size else None,
                  offset_fitted=offsets is not None,
                  median_offset_px=((prior + np.median(offsets[1], axis=0)).round(1).tolist()
                                    if offsets else None),
                  tip_calibration=(None if calibration is None else dict(
                      source=calibration.get('source'), offset_px=calibration['offset_px'],
                      use_tilt=calibration['use_tilt'], prior_sigma_px=params['offset_prior_sigma_px'],
                      median_refinement_px=np.median(offsets[1], axis=0).round(1).tolist(),
                      offset=offset_source)),
                  imu_used=activity is not None,
                  imu_paced_fraction=float(paced.mean()),
                  writing_start_s=float(np.nanmin(reveal[mask][fin])) if fin.any() else None,
                  writing_end_s=float(np.nanmax(reveal[mask][fin])) if fin.any() else None)
    measured = times[(source > 0) & np.isfinite(times)]
    if measured.size:
        report['imu_check'] = imu_agreement(measured[::max(1, measured.size // 2000)], activity,
                                            (float(np.percentile(measured, 2)), float(np.percentile(measured, 98))))
    if out is not None:
        # Built beside the old result and swapped in, so a rerun (the background
        # video pass after an interrupted one) replaces it instead of failing.
        out = Path(out)
        import shutil
        new = out.with_name(out.name + '.new')
        shutil.rmtree(new, ignore_errors=True)
        shutil.copytree(src, new)
        playback, duration = compress_pauses(reveal, mask)
        report['playback_s'] = duration
        np.savez_compressed(new / 'video_timing.npz', reveal_times=playback, duration=duration,
                            observed_times=np.where(mask, reveal, np.inf))
        (new / 'video_timing.json').write_text(json.dumps(report, indent=2))
        shutil.rmtree(out, ignore_errors=True)
        new.rename(out)
    tip_t = None if tip is None else led[np.isfinite(led[:, 1]), 0]
    return reveal, report, dict(t=t, lower=lower, upper=upper, xy=xy, source=source, tip=tip,
                                tip_t=tip_t, mask=mask, led=camera_led)
