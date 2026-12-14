"""Relative attitude, uncertain contacts and chronological ink constraints."""
import cv2
import numpy as np

from .pacing import _runs


def attitude_adjustment(track, xy, imu, lag, skeleton):
    """Estimate a small angle-dependent correction around the affine fit.

    Integrate relative body rotation over the pass, then regress the residual
    to nearby ink against rotation. Reject a model that fails on interleaved
    time blocks. This estimates a projection in pixels, not absolute pose.
    """
    clock = track[:,0]+lag
    scale = skeleton.shape[1]/640
    angles = np.zeros((len(track),3))
    correction = np.zeros_like(xy)
    use = (imu[:,0]>=clock[0]-.04)&(imu[:,0]<=clock[-1]+.04)
    samples = imu[use]
    if len(samples)<10 or np.diff(samples[:,0]).max()>.06:
        return correction,angles
    rotation = np.eye(3)
    pose = [np.zeros(3)]
    for a,b in zip(samples,samples[1:]):
        delta = .5*(a[4:7]+b[4:7])*(b[0]-a[0])
        rotation = rotation @ cv2.Rodrigues(delta)[0]
        pose.append(cv2.Rodrigues(rotation)[0].ravel())
    angles = np.column_stack([np.interp(clock,samples[:,0],axis) for axis in np.array(pose).T])
    valid = np.isfinite(xy).all(axis=1)&(track[:,3]<=1)
    if valid.sum()<35 or not skeleton.any():
        return correction,angles
    cloud = np.column_stack(np.nonzero(skeleton)[::-1]).astype('float32')
    dist,idx = cv2.batchDistance(xy[valid].astype('float32'),cloud,cv2.CV_32F,
                                normType=cv2.NORM_L2,K=1)
    keep = dist[:,0]<14*scale
    if keep.sum()<30:
        return correction,angles
    rows = np.flatnonzero(valid)[keep]
    residual = cloud[idx[keep,0]]-xy[rows]
    features = angles-angles[rows].mean(axis=0)
    def fit(ids):
        x = features[rows[ids]]
        return np.linalg.solve(x.T@x+.08*np.eye(3),x.T@residual[ids])
    fold = ((clock[rows]-clock[0])/.16).astype(int)%3
    predicted = np.zeros_like(residual)
    for i in range(3):
        predicted[fold==i] = np.einsum('ij,jk->ik',features[rows[fold==i]],fit(fold!=i))
    # Shrink the projected offset when held-out estimates overshoot.
    gain = np.clip((residual*predicted).sum()/max(1e-9,(predicted**2).sum()),0,1)
    correction = gain*np.einsum('ij,jk->ik',features,fit(np.ones(len(rows),bool)))
    correction *= np.minimum(1,6*scale/np.maximum(.001,np.linalg.norm(correction,axis=1)))[:,None]
    return correction,angles


def resolve_contacts(track, xy, state, gap, gyro, ink):
    """Distinguish uncertain alignment from confirmed travel across whitespace."""
    scale = ink.shape[1]/640
    t = track[:,0]
    _,labels = cv2.connectedComponents(ink.astype('uint8'))
    repaired = []
    cloud = np.column_stack(np.nonzero(ink)[::-1])
    if not len(cloud):
        return repaired
    for a,b in _runs(state==0):
        if not a or b==len(track) or state[a-1]!=1 or state[b]!=1:
            continue
        if t[b]-t[a-1]>.25 or np.max(gap[a:b])>23*scale:
            continue
        part = slice(a-1,b+1)
        points = xy[part]
        if not np.isfinite(points).all():
            continue
        ends = points[[0,-1]]
        anchors = np.array([cloud[np.argmin(np.sum((cloud-p)**2,axis=1))] for p in ends])
        if np.max(np.linalg.norm(anchors-ends,axis=1))>7*scale:
            continue
        x,y = anchors.T
        if min(x)<0 or min(y)<0 or max(x)>=ink.shape[1] or max(y)>=ink.shape[0]:
            continue
        if not labels[y[0],x[0]] or labels[y[0],x[0]]!=labels[y[1],x[1]]:
            if np.max(gap[a:b])<=14*scale and np.linalg.norm(points[0]-points[-1])<20*scale:
                state[a:b] = -1
            continue
        state[a:b] = -1
        if np.any(track[part,3]>1):
            continue
        delta = np.diff(points,axis=0)
        pred = gyro[a-1:b]*np.diff(t[part])[:,None]
        agreement = (delta*pred).sum()/max(1e-8,np.linalg.norm(delta)*np.linalg.norm(pred))
        line = np.linspace(*anchors,len(points))
        u,v = np.rint(line).astype(int).T
        # Only project a short detour when a continuous stroke connects the
        # endpoints and the measured motion progresses along that stroke.
        direction = points[-1]-points[0]
        length = np.linalg.norm(direction)
        if (length<12*scale or agreement<.45 or
                np.mean(labels[v,u]==labels[y[0],x[0]])<.80):
            continue
        progress = (points-points[0])@direction/length**2
        if np.abs(np.diff(progress)).sum()>1.65:
            continue
        xy[a:b] = anchors[0]+np.maximum.accumulate(progress[1:-1].clip(0,1))[:,None]*(anchors[1]-anchors[0])
        state[a:b] = 1
        repaired.append(dict(start_s=float(t[a]),end_s=float(t[b-1]),agreement=float(agreement)))
    return repaired


def row_transfers(track, xy, state, ink):
    """Find backward sweeps that land in a distinctly lower band of ink."""
    t = track[:,0]
    scale = ink.shape[1]/640
    x0,y0,w,h = cv2.boundingRect(ink.astype('uint8'))
    breaks = []
    for a,b in _runs(state!=1):
        if not a or b>=len(t) or t[b]-t[a-1]<.07:
            continue
        start = np.searchsorted(t,t[a]-.38)
        end = np.searchsorted(t,t[b]+.48)
        before = np.flatnonzero(state[start:a]==1)+start
        after = np.flatnonzero(state[b:end]==1)+b
        if len(before)<6 or len(after)<6:
            continue
        i = before[np.argmax(xy[before,0])]
        j = after[np.argmin(xy[after,0])]
        dx,dy = xy[j]-xy[i]
        if dx>-max(40*scale,.27*w) or dy<max(34*scale,.16*h):
            continue
        if np.median(xy[after,1])-np.median(xy[before,1])<max(24*scale,.12*h):
            continue
        if breaks and t[i]<=breaks[-1][1]:
            continue
        # End the old line at the reversal. Do not consume the first
        # downstroke after re-entry while searching for the leftmost point.
        if t[a]-t[i]>.32:
            i = a-1
        breaks.append((float(t[i]),float(t[b])))
        state[i+1:b] = np.where(track[i+1:b,3]==3,-1,0)
    return breaks


def line_groups(ink, raw, transfers):
    """Keep each connected mark in its observed time band, even on tilted lines."""
    groups = np.zeros(ink.shape,np.int32)
    if not transfers:
        return groups
    _,labels = cv2.connectedComponents(ink.astype('uint8'))
    edges = np.mean(transfers,axis=1)
    for idx in np.unique(labels[ink]):
        part = labels==idx
        groups[part] = np.searchsorted(edges,np.median(raw[part]))
    return groups


def sensor_order(paths, raw, groups, motion, track, decisions):
    """Use sustained, timed traversals to orient and place independent paths."""
    clock,xy,gyro,down = motion
    paths.sort(key=lambda p: groups[p[0,1],p[0,0]])
    # When a detached cycle was sorted ahead of its own approach, enter
    # through the connected end and turn around the cycle in the direction
    # of the observed velocity. Require both displacement and gyro support.
    for i in range(1,len(paths)-1):
        lead,loop,stem = paths[i-1:i+2]
        if len(loop)<12 or np.linalg.norm(loop[0]-loop[-1])>2:
            continue
        if np.linalg.norm(lead[-1]-stem[-1])<np.linalg.norm(lead[-1]-stem[0]):
            stem = stem[::-1]
        axis = stem[-1]-stem[0]
        length = np.linalg.norm(axis)
        if length<14 or np.linalg.norm(lead[-1]-stem[0])>6:
            continue
        if len({groups[p[0,1],p[0,0]] for p in (lead,loop,stem)})>1:
            continue
        dist = np.linalg.norm(loop-stem[-1],axis=1)
        if dist.min()>4 or np.linalg.norm(lead[-1]-loop[0])<length*.7:
            continue
        center = np.median(raw[loop[:,1],loop[:,0]])
        candidates = down & (track[:,3]<=1) & (abs(clock-center)<.24)
        near = np.linalg.norm(xy-stem[0],axis=1)<14
        far = np.linalg.norm(xy-stem[-1],axis=1)<14
        support = None
        for a,b in _runs(candidates):
            starts = np.flatnonzero(near[a:b])+a
            ends = np.flatnonzero(far[a:b])+a
            if not len(starts) or not len(ends):
                continue
            u,v = starts[0],ends[-1]
            if (v-u>=4 and (xy[v]-xy[u])@axis>.55*length**2
                    and gyro[u:v].mean(axis=0)@axis>25*length):
                support = u,v
                break
        if support is None:
            continue
        u,v = support
        ring = loop[:-1] if np.array_equal(loop[0],loop[-1]) else loop
        ring = np.roll(ring,-int(dist[:len(ring)].argmin()),axis=0)
        k = min(7,len(ring)//3)
        if (ring[k]-ring[-k])@(xy[v]-xy[u])<0:
            ring = np.roll(ring[::-1],1,axis=0)
        paths[i:i+2] = [stem,np.vstack([ring,ring[0]])]
        decisions.append(dict(kind='cycle_entry',index=i,changed=True,
                              start_s=float(clock[u]),end_s=float(clock[v])))
    # A terminal branch belongs to the visit to its junction. Place the
    # incoming part of a joined path before the spur and its continuation.
    for i in range(len(paths)-1):
        spur,body = paths[i:i+2]
        if groups[spur[0,1],spur[0,0]]!=groups[body[0,1],body[0,0]]:
            continue
        if len(spur)<8 or len(body)<2*len(spur):
            continue
        k = np.argmin(np.linalg.norm(body-spur[0],axis=1))
        if k<10 or len(body)-k<10 or np.linalg.norm(body[k]-spur[0])>3:
            continue
        direction = spur[-1]-body[0]
        length = np.linalg.norm(direction)
        if length<25 or np.linalg.norm(body[k]-body[0])+np.linalg.norm(spur[-1]-body[k])>length*1.1:
            continue
        t0 = np.median(raw[body[:k,1],body[:k,0]])
        t1 = np.median(raw[spur[:,1],spur[:,0]])
        if t0>=t1 or t1-t0>.65:
            continue
        near = (clock>=t0-.14)&(clock<=t1+.06)&down
        motion_along = np.einsum('ij,j->i',xy-body[0],direction/length)
        lateral = np.abs(np.einsum('ij,j->i',xy-body[0],[-direction[1],direction[0]])/length)
        hit = near & (lateral<12)&(track[:,3]<=1)
        ids = np.flatnonzero(hit)
        if len(ids)<6:
            continue
        lo,hi = ids[motion_along[ids].argmin()],ids[motion_along[ids].argmax()]
        if (lo>=hi or motion_along[hi]-motion_along[lo]<.65*length or
                not down[lo:hi+1].all() or gyro[lo:hi].mean(axis=0)@direction<=0):
            continue
        paths[i:i+2] = [np.vstack([body[:k+1],spur]),body[k:]]
        decisions.append(dict(kind='junction',index=i,changed=True,
                              start_s=float(clock[lo]),end_s=float(clock[hi])))


def visit_times(times, raw, ink, track, xy, state, second, share, gyro, cues):
    """Confirm out-and-back strokes as complete passes rather than loose pixels."""
    clock = track[:,0]
    _,labels,boxes,_ = cv2.connectedComponentsWithStats(ink.astype('uint8'))
    scale = ink.shape[1]/640.
    repeats = []
    locked = {labels[c['entry'][1],c['entry'][0]] for c in cues}
    previous = -np.inf
    order = sorted(range(1,len(boxes)),key=lambda i: np.median(times[labels==i]))
    for idx in order:
        x,y,w,h,area = boxes[idx]

        ys,xs = np.where(labels==idx)
        key = ys,xs
        proposed,observed = times[key],raw[key]
        a,b = np.percentile(observed,[1,99])
        start,end = proposed.min(),proposed.max()
        barrier = previous
        previous = max(previous,end)
        if np.isfinite(second[key]).any() or idx in locked or area<20:
            continue
        # A timestamp dragged across a pause must stop at the last visit.
        if b-a>.035 and end-start>.04 and abs(a-start)<.45:
            left = min(start,max(barrier+.02,a))
            right = min(end,max(b,left+.04))
            if left<start or right<end:
                times[key] = np.interp(proposed,[start,end],[left,right])
                previous = max(barrier,right)
                start,end = left,right
        if max(w,h)<20*scale:
            continue
        valid = ((clock>=a-.12)&(clock<=b+.20)&(state==1)&(track[:,3]<=1)
                 &(xy[:,0]>=x-7*scale)&(xy[:,0]<x+w+7*scale)
                 &(xy[:,1]>=y-7*scale)&(xy[:,1]<y+h+7*scale))
        pixels = np.column_stack([xs,ys])
        best = None
        for lo,hi in _runs(valid):
            for j in range(lo+3,hi-3):
                left = max(lo,np.searchsorted(clock,clock[j]-.13))
                right = min(hi-1,np.searchsorted(clock,clock[j]+.13))
                u,v = xy[j]-xy[left],xy[right]-xy[j]
                du,dv = np.linalg.norm(u),np.linalg.norm(v)
                if (min(du,dv)<14*scale or u@v>-.91*du*dv or
                        np.sum(track[left:right+1,3]==0)<4):
                    continue
                if gyro[left:j].mean(axis=0)@u<25*du or gyro[j:right].mean(axis=0)@v<25*dv:
                    continue
                axis = (u-v)/np.linalg.norm(u-v)
                rel = xy[left:right+1]-xy[j]
                side = np.array([-axis[1],axis[0]])
                if np.ptp(rel@side)>10*scale or np.max(rel@axis)>3*scale:
                    continue
                # Require the whole corridor to be inked, including the
                # reversal. Avoid treating repositioning across a loop as
                # retracing its outline.
                length = min(du,dv)
                along = np.einsum('ij,j->i',pixels-xy[j],axis)
                across = abs(np.einsum('ij,j->i',pixels-xy[j],side))
                strip = (across<7*scale)&(along>=-length)&(along<=5*scale)
                if strip.sum()<30 or np.ptp(along[strip])<.80*length:
                    continue
                if np.diff(np.sort(along[strip])).max()>2*scale:
                    continue
                # Only revisit a segment that starts at the expected end.
                before = times[key][strip & (along<-.65*length)]
                after = times[key][strip & (along>-.30*length)]
                if not len(before) or not len(after) or np.median(before)>=np.median(after):
                    continue
                if abs(np.median(after)-clock[j])>.15:
                    continue
                if best is None or length>best[0]:
                    best = length,j,left,right,axis
        if best is None:
            continue
        length,j,left,right,axis = best
        along = np.einsum('ij,j->i',pixels-xy[j],axis)
        across = abs(np.einsum('ij,j->i',pixels-xy[j],[-axis[1],axis[0]]))
        # Include a terminal extension when tracking underestimates reach.
        strip = (across<9*scale)&(along>=-length-4*scale)&(along<=.55*length)
        strip &= (abs(times[key]-clock[j])<.24)
        if strip.sum()<30:
            continue
        depth = along[strip]
        fraction = (depth-depth.min())/max(1,np.ptp(depth))
        begin = max(start,clock[left])
        finish = min(end,clock[right])
        if not begin+.04<clock[j]<finish-.04:
            continue
        target = ys[strip],xs[strip]
        times[target] = begin+(clock[j]-begin)*fraction
        second[target] = finish-(finish-clock[j])*fraction
        share[target] = .62+.32*fraction**5
        repeats.append(dict(start_s=float(begin),turn_s=float(clock[j]),
                            end_s=float(finish),pixels=int(strip.sum())))
    return repeats


def anchor_lines(times, raw, ink, groups, changes, clock):
    """Match each row to its own sensor clock without reordering strokes."""
    for row in np.unique(groups[ink]):
        mark = ink & (groups==row)
        left = changes[row-1][1] if row else clock[0]
        right = changes[row][0] if row<len(changes) else clock[-1]
        # A global ink clock can compress an entire line into the preceding
        # pause. Match quantiles locally, retaining some travel time even
        # when many pixels share their nearest sensor sample.
        pct = np.linspace(0,100,21)
        source,ids = np.unique(np.percentile(times[mark],pct),return_index=True)
        target = np.percentile(raw[mark].clip(left,right),pct)[ids]
        if len(source)>1 and target[-1]>target[0]:
            linear = np.interp(source,source[[0,-1]],target[[0,-1]])
            times[mark] = np.interp(times[mark],source,.84*target+.16*linear)
