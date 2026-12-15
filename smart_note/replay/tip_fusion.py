"""Estimate tip motion and contact on the camera clock for Studio."""
import csv

import cv2
import numpy as np

from .led_motion import align, calibrate, project, reconstruct, transfer, dataset, velocity
from .pacing import _runs
from .ink_loops import follow_loops
from .pen_order import schedule
from .single_pen import serialize, entering_turns
from .sensor_route import attitude_adjustment, resolve_contacts, row_transfers, line_groups, visit_times
from .connected import bridge_contact, shape_passes


# Moving to the next line or a word gap can hide the LED for a while; the gyro
# bridges it. Longer gaps leave too much to dead reckoning.
MAX_LED_GAP_S = 2.
def writing_pass(led, start, stop, width, taps=()):
    """Include early strokes before impact detection and exclude fast withdrawal."""
    scale = width / 640.
    visible = np.isfinite(led[:, 1:]).all(axis=1)
    hits = led[visible]
    if len(hits) < 14:
        raise ValueError('Too few LED positions')
    dt = np.diff(hits[:, 0])
    speed = np.linalg.norm(np.diff(hits[:, 1:], axis=0), axis=1) / dt / scale
    # A slow approach followed by a fast stroke often precedes the first IMU tap.
    for i in range(4, len(speed)):
        t = hits[i, 0]
        if start - .55 <= t < stop - .25 and speed[i] > 300:
            if dt[i-4:i+1].max() < .10 and np.median(speed[i-4:i]) < 140:
                # Later fast strokes must not erase a sustained earlier pass.
                before = (hits[:-1,0]>=start)&(hits[:-1,0]<t)&(dt<.1)
                if (t-start>.45 and np.sum(before & (speed>240))>=3
                        and sum(start<=hit<t for hit in taps)>=2):
                    break
                start = t - .10
                break
    end = stop + .10
    for i in np.flatnonzero(speed > 950):
        if stop - .20 <= hits[i, 0] < end:
            end = hits[i, 0]
            break
    rows = led[(led[:, 0] >= start) & (led[:, 0] <= end)]
    ok = np.isfinite(rows[:, 1:]).all(axis=1)
    # The tap window also holds the pen coming in and leaving the view, with no
    # LED to see (takes 29-36: 42-71% seen over the window, 92-100% while
    # writing). Judge coverage from the first to the last LED sighting.
    if ok.any():
        seen = np.flatnonzero(ok)
        rows, ok = rows[seen[0]:seen[-1]+1], ok[seen[0]:seen[-1]+1]
    if ok.sum() < 14 or ok.mean() < .70 or np.diff(rows[ok, 0]).max() > MAX_LED_GAP_S:
        raise ValueError('LED coverage or continuity too low')
    return rows


def contacts(track, xy, skeleton, imu):
    """Debounce excursions away from ink. IMU lift evidence lowers the threshold."""
    valid = np.isfinite(xy).all(axis=1)
    t = track[:, 0]
    distance = cv2.distanceTransform((~skeleton).astype('uint8'), cv2.DIST_L2, 5)
    h, w = skeleton.shape
    x, y = np.rint(xy[valid]).astype(int).T
    gap = np.full(len(t), np.inf)
    gap[valid] = distance[y.clip(0, h-1), x.clip(0, w-1)]
    gap[np.flatnonzero(valid)[(x<0)|(x>=w)|(y<0)|(y>=h)]] = np.inf
    pen = imu[np.searchsorted(imu[:, 0], t).clip(0, len(imu)-1), 13]
    far = gap > np.where(pen == 0, 7., 10.) * w/640.
    # Fast transfers can cross blank paper in less than a camera frame.
    # Expand only around a measured excursion, never across a tracking break.
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.maximum(np.diff(t), 1e-6)
    fast = np.r_[False, speed > 480*w/640.]
    crossing = np.zeros(len(t), bool)
    for i in np.flatnonzero(valid & fast & (gap > 8*w/640.)):
        a, b = np.searchsorted(t, [t[i]-.032, t[i]+.032])
        if valid[a:b].all():
            crossing[a:b] |= gap[a:b] > 2*w/640.
    state = valid.astype(int)
    state[~valid] = -1
    for a,b in _runs(far & valid):
        if t[b-1] - t[a] >= .035:
            state[a:b] = 0
    state[crossing] = 0
    # Reject fleeting crossings in midair, without joining through tracking gaps.
    for a,b in _runs(state == 1):
        surrounded = a > 0 and b < len(t) and state[a-1] == state[b] == 0
        crossing_ink = surrounded and np.all(pen[a:b] == 0) and t[b-1]-t[a] <= .08
        if crossing_ink or t[b-1] - t[a] < .025:
            state[a:b] = 0
    return state, gap


def recover_lead(track, xy, state, ink, skeleton, gyro):
    """Recover a complete opening pass lost to a local marker offset."""
    from ..vision.extract_strokes import trace_strokes
    from .ink_loops import _length, _sample

    down = np.flatnonzero(state==1)
    if not len(down):
        return None
    end = down[0]
    t = track[:,0]
    if not .12<=t[end]-t[0]<=.55 or (track[:end,3]>1).any():
        return None
    if (track[:end,3]==0).sum()<4 or not np.isfinite(xy[:end]).all():
        return None
    observed = xy[:end]
    arc = _length(observed)
    if arc[-1]<25:
        return None
    _,labels,boxes,_ = cv2.connectedComponentsWithStats(ink.astype('uint8'))
    grid = np.linspace(0,1,24)
    samples = _sample(observed,arc,grid*arc[-1])
    best = None
    for idx,(x,y,w,h,area) in enumerate(boxes[1:],1):
        if area<30 or np.any(abs(observed[0]-[x+w/2,y+h/2])>[w/2+25,h/2+25]):
            continue
        paths = trace_strokes((labels==idx)&skeleton)
        if len(paths)!=1:
            continue
        p = np.asarray(paths[0]['points'],float)
        length = _length(p)
        if not .6<length[-1]/arc[-1]<1.45 or np.linalg.norm(p[0]-p[-1])<15:
            continue
        target = _sample(p,length,grid*length[-1])
        for curve in (target,target[::-1]):
            shift = np.median(curve-samples,axis=0)
            error = np.linalg.norm(curve-samples-shift,axis=1)
            if np.linalg.norm(shift)>25 or error.mean()>7 or error.max()>15:
                continue
            if best is None or error.mean()<best[0]:
                best = error.mean(),shift,curve
    if best is None:
        return None
    error,shift,curve = best
    direction = np.diff(observed,axis=0)
    predicted = gyro[:end-1]*np.diff(t[:end])[:,None]
    agreement = (direction*predicted).sum()/max(1e-8,np.linalg.norm(direction)*np.linalg.norm(predicted))
    if agreement<.45:
        return None
    xy[:end] = _sample(curve,grid,arc/arc[-1])
    state[:end] = 1
    return dict(start_s=float(t[0]),end_s=float(t[end-1]),shift_px=shift.tolist(),
                error_px=float(error),gyro_agreement=float(agreement))


# The LED sits 60-75 px from the tip (tip calibrations of takes 23-36), so
# while writing it stays within this distance of the ink.
INK_REACH_PX = 100.
def near_ink(rows, skeleton, reach=INK_REACH_PX):
    """Drop the pen coming into view and leaving it: rows before the first and
    after the last LED sample within reach of the ink."""
    reach *= skeleton.shape[1] / 640.
    distance = cv2.distanceTransform((~skeleton).astype('uint8'), cv2.DIST_L2, 5)
    ok = np.isfinite(rows[:, 1:]).all(axis=1)
    h, w = skeleton.shape
    x, y = np.rint(rows[ok, 1:]).astype(int).T
    near = np.zeros(len(rows), bool)
    near[ok] = distance[y.clip(0, h-1), x.clip(0, w-1)] <= reach
    index = np.flatnonzero(near)
    if len(index) < 14:
        return rows                      # the checks that follow decide
    return rows[index[0]:index[-1]+1]


def ink_near_path(rows, skeleton, reach=INK_REACH_PX):
    """Ink within reach of the LED path. Marks far from it (a page edge, a
    shadow left in the new-ink mask) would set the alignment's scale."""
    reach = int(round(reach * skeleton.shape[1] / 640.))
    ok = np.isfinite(rows[:, 1:]).all(axis=1)
    area = np.zeros(skeleton.shape, np.uint8)
    for x, y in np.rint(rows[ok, 1:]).astype(int):
        cv2.circle(area, (int(x), int(y)), reach, 1, -1)
    kept = skeleton & (area > 0)
    return kept if kept.sum() >= 8 else skeleton


def fuse(led, imu, skeleton, ink, start, stop, ocr=None, layers=None, camera=None, taps=()):
    rows = near_ink(writing_pass(led, start, stop, ink.shape[1], taps), skeleton)
    if (len(imu) < 2 or imu.shape[1] < 14 or not np.isfinite(imu).all()
            or np.any(np.diff(imu[:,0]) <= 0)):
        raise ValueError('Invalid filtered IMU data')
    if rows[0,0] < imu[0,0] or rows[-1,0] > imu[-1,0]:
        raise ValueError('Incomplete IMU overlap')
    lag, weights = calibrate([(rows, imu)])
    features, target, ok = dataset(rows, imu, lag)
    predicted = velocity(features[ok, 3:6], weights)
    gain = 1 - np.sum((predicted-target[ok])**2)/max(1.,np.sum(target[ok]**2))
    if gain < .12:
        raise ValueError('Weak gyro to LED velocity fit')
    track = reconstruct(rows, imu, (lag, weights))
    transform = align(track, ink_near_path(rows, skeleton))
    scales = np.linalg.svd(transform[:,:2], compute_uv=False)
    if scales.min() < .45 or scales.max() > 2. or np.linalg.det(transform[:,:2]) <= 0:
        raise ValueError('Implausible tip calibration scale')
    # Fast withdrawal and a final rising stroke look similar. Recover one
    # observation only when it lands on ink and gyro travel agrees.
    tail = led[(led[:,0]>rows[-1,0]) & (led[:,0]<rows[-1,0]+.075)]
    if len(tail) and np.isfinite(tail[0]).all() and tail[0,0]+lag<=imu[-1,0]:
        pair = np.vstack([rows[-1],tail[0]])
        X,Y,good = dataset(pair,imu,lag)
        pred = velocity(X[:,3:6],weights)[0]
        landing = project(pair,transform)[1]
        y,x = np.nonzero(skeleton)
        if (good[0] and np.hypot(x-landing[0],y-landing[1]).min()<12*ink.shape[1]/640.
                and pred@Y[0]>.70*np.linalg.norm(pred)*np.linalg.norm(Y[0])):
            rows = np.vstack([rows,tail[0]])
            track = reconstruct(rows,imu,(lag,weights))
    xy = project(track, transform)
    correction, angles = attitude_adjustment(track, xy, imu, lag, skeleton)
    xy += correction
    adjusted = xy.copy()
    state, gap = contacts(track, xy, skeleton, imu)
    # Do not cut a sustained downstroke at a tight reversal. An airborne
    # approach before the turn is still excluded.
    for a,b in _runs(state==0):
        if not a or b>=len(track) or track[b,0]-track[a,0]>.16:
            continue
        segment = xy[a:b+1]
        if not np.isfinite(segment).all():
            continue
        top = a+int(np.argmin(segment[:,1]))
        if (b-top>=4 and xy[b,1]-xy[top,1]>35 and np.ptp(xy[top:b+1,0])<12
                and gap[top:b+1].max()<11 and np.min(np.diff(xy[top:b+1,1]))>=0):
            state[top:b] = 1
    gyro = np.einsum("ij,kj->ik",velocity(imu[:,4:7],weights),transform[:,:2])
    mapped = np.column_stack([np.interp(track[:,0]+lag,imu[:,0],axis) for axis in gyro.T])
    opening = recover_lead(track,xy,state,ink,skeleton,mapped)
    repairs = bridge_contact(track, xy, mapped, state, ink)
    # Keep the pre-correction distance as a diagnostic of the original fit.
    loops = follow_loops(ink, skeleton, track, xy, state)
    repairs.extend(resolve_contacts(track,xy,state,gap,mapped,ink))
    candidate = state.copy()
    changes = row_transfers(track,xy,candidate,ink)
    drawing = track.copy()
    while True:
        drawing[:,1:3] = xy
        drawing[candidate!=1,1:3] = np.nan
        raw,distance = transfer(drawing,np.eye(2,3),ink)
        groups = line_groups(ink,raw,changes)
        supported = ink & (distance <= 8 * ink.shape[1]/640.)
        coverage = supported.sum()/ink.sum()
        if coverage >= .65 and np.isfinite(raw[ink]).all():
            # Reject apparent line breaks inside a single tall glyph.
            bands = [raw[ink & (groups==i)] for i in range(len(changes)+1)]
            if not changes or all(v.size and np.ptp(v)>.04 for v in bands):
                state = candidate
                break
        if not changes:
            raise ValueError('Insufficient stroke support')
        candidate,changes = state,[]
    motion = (track[:,0], adjusted, mapped, state==1)
    evidence = None
    frame_info = dict(status='unavailable')
    if camera is not None:
        from .frame_evidence import observe, constrain
        try:
            evidence = observe(camera[0], led[:,0], ink, camera[1], track[0,0], track[-1,0])
        except (ValueError, OSError, cv2.error) as exc:
            frame_info['reason'] = str(exc)
    decisions = []
    cues = []
    branches = []
    route = []
    times = schedule(skeleton, ink, raw, track, state, motion, cues, branches, evidence, decisions, groups, route)
    if changes:
        from .sensor_route import anchor_lines
        anchor_lines(times,raw,ink,groups,changes,track[:,0])
    second, share, joins = shape_passes(times, ink, track, adjusted, mapped, state, ocr)
    entering_turns(branches,ink,times,second,share)
    radius = max(4.,float(np.median(cv2.distanceTransform(ink.astype('uint8'),2,5)[skeleton]))*1.45)
    repeats = visit_times(times,raw,ink,track,xy,state,second,share,mapped,cues)
    overlaps = []
    local = []
    if camera is not None and camera[1] is not None:
        from .loop_overlap import split_overlaps
        from .local_passes import refine
        if evidence is not None:
            local = refine(route, decisions, camera, led[:,0], ink, times, second,
                           track, state, radius, adjusted, mapped)
        overlaps = split_overlaps(route, camera[1], ink, times, second, share,
                                  track, adjusted, mapped, state, radius)
    segments = []
    if not (changes or overlaps or local or joins):
        from .sequence_fit import fit_sequence
        fit = fit_sequence(skeleton,ink,track,adjusted,mapped,state,evidence)
        if fit is not None:
            times,second,share,state,segments = fit
            repeats,loops,cues = [],[],[]
            decisions = []
    # Serialize each line on its own contact clock. No interpolation or
    # late return can deposit ink during the sweep to the next row.
    parts = []
    for row in np.unique(groups[ink]):
        left = changes[row-1][1] if row else track[0,0]
        right = changes[row][0] if row<len(changes) else track[-1,0]
        region = ink & (groups==row)
        one = np.where(region,np.clip(times,left,right),np.inf)
        two = np.where(region & np.isfinite(second),np.clip(second,left,right),np.inf)
        parts.append(serialize(one,two,share,track[:,0],state,radius))
        times[region],second[region] = one[region],two[region]
    nib = np.vstack(parts)
    if evidence is not None:
        try:
            frame_info = constrain(times,second,nib,ink,track,xy,state,evidence)
            frame_info['status'] = 'applied' if frame_info['adjusted_pixels'] else 'no_change'
            if layers is not None:
                layers.update(evidence)
        except (ValueError, OSError, cv2.error) as exc:
            frame_info['reason'] = str(exc)
    if layers is not None:
        layers.update(nib_path=nib,attitude_rad=angles,offset_correction_px=correction,
                      line_index=groups)
    if layers is not None and np.isfinite(second).any():
        layers.update(return_times=second, first_share=share)
    a, b = float(times[ink].min()), float(times[ink].max())
    if np.isfinite(second).any():
        b = max(b,float(second[np.isfinite(second)].max()))
    if b-a < .25:
        raise ValueError('Writing span too short')
    lifts = [[float(track[i,0]), float(track[j-1,0])] for i,j in _runs(state == 0)
             if i and j<len(track) and state[i-1]==state[j]==1 and a<track[i,0]<b]
    offset = np.median((xy-track[:,1:3])[state==1], axis=0)
    turns = []
    for i,j,d in loops:
        points = np.rint(xy[i:j+1]).astype(int)
        at = times[points[:,1],points[:,0]]
        at = at[np.isfinite(at)]
        if len(at):
            turns.append(dict(start_s=float(at.min()), end_s=float(at.max()), direction=d,
                              measured_start_s=float(track[i,0]), measured_end_s=float(track[j,0])))
    contacts_s = [[float(track[i,0]),float(track[j-1,0])] for i,j in _runs(state==1)]
    info = dict(method='led_gyro_tip',opening_pass=opening,
                line_transfers_s=changes, retraces=repeats, loop_overlaps=overlaps, local_passes=local, segment_matches=segments,
                unknown_s=[[float(track[i,0]),float(track[j-1,0])] for i,j in _runs(state==-1)],
                max_pose_correction_px=float(np.linalg.norm(correction,axis=1).max()), frame_evidence=frame_info, path_votes=decisions, drawing_intervals_s=contacts_s, contact_bridges=repairs, joined_passes=joins,
                return_pixels=int(np.isfinite(second).sum()),
                ocr_hint=ocr.get('text') if joins else None,
                 closed_turns=turns, crossbars=cues, playback='single_pen', nib_radius_px=radius, nib_samples=len(nib), uses_led=True, start_s=a, end_s=b, span_s=b-a,
                window_source='imu_and_led_motion', led_frames=len(rows),
                led_detected=int(np.isfinite(rows[:,1]).sum()), gyro_lag_ms=round(lag*1000),
                gyro_map=weights.tolist(), tip_transform=transform.tolist(),
                median_tip_offset_px=offset.tolist(), supported_fraction=float(coverage),
                estimated_pixels=int(ink.sum()), lift_candidates_s=lifts,
                warning='Inferred contact and order. Spatial fit uses the same ink as calibration.')
    return times, supported, info, np.column_stack([track, xy, state, gap])


def process_tip(output, led, offset, ink, window, ocr=None, video=None, taps=()):
    imu = np.loadtxt(output/'imu_filtered.csv', delimiter=',', skiprows=1, ndmin=2)
    imu[:,0] = imu[:,0]*1e-9 - offset
    skeleton = cv2.imread(str(output/'image/skeleton.png'), cv2.IMREAD_GRAYSCALE)
    if skeleton is None or skeleton.shape != ink.shape:
        raise ValueError('Missing matching skeleton')
    layers = {}
    camera = None if video is None else (video, cv2.imread(str(output/'image/source.png'),0))
    start,stop = window[0][0],window[0][-1]
    edge = {}
    if video is not None:
        from .edge_track import recover_edge
        led,edge = recover_edge(video,led,ink.shape[1],start,stop)
        if edge:
            # Discard isolated handling impulses outside the writing burst.
            taps = [t for t in taps if start<=t<=stop+.1]
            if len(taps)>=5:
                if taps[1]-taps[0]>.75:
                    start = taps[1]-.10
                if taps[-1]-taps[-2]>1.5:
                    stop = taps[-2]
    times, supported, info, path = fuse(led, imu, skeleton>0, ink, start, stop, ocr, layers, camera, taps)
    if edge:
        edge['frames'] = [i for i in edge['frames'] if path[0,0]<=led[i,0]<=path[-1,0]]
        estimated = np.isin(path[:,0],led[edge['frames'],0])
        path[estimated,3] = 4
        info['edge_tracking'] = edge
        info['led_detected'] -= int(estimated.sum())
    delta = np.diff(path[:,4:6], axis=0)
    dt = np.diff(path[:,0])
    speed = np.divide(np.linalg.norm(delta, axis=1), dt,
                      out=np.full_like(dt, np.nan), where=dt>0)
    heading = np.where(speed>75, np.degrees(np.arctan2(delta[:,1], delta[:,0])), np.nan)
    with (output/'fused/tip.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_s','led_x','led_y','source','tip_x','tip_y','contact','raw_distance_px',
                         'tip_speed_px_s','tip_heading_deg'])
        writer.writerows(np.column_stack([path, np.r_[np.nan,speed], np.r_[np.nan,heading]]))
    np.savez_compressed(output/'fused/video_timing.npz', reveal_times=times,
                        estimated_mask=ink, supported_mask=supported, duration=info['end_s'], **layers)
    return info
