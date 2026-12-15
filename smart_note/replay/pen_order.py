"""Schedule connected pen passes, keeping each cross-section together."""
import cv2
import numpy as np

from ..vision.extract_strokes import trace_strokes
from .handwriting import join_strokes


def _times(points, raw):
    return raw[points[:,1], points[:,0]]


WEAK_VOTE = .25   # share of the largest possible timing vote that still counts as a tie


def _horizontal_bar(path):
    """A nearly straight, mostly horizontal open stroke, such as a T or t crossbar."""
    if len(path) < 12 or np.array_equal(path[0], path[-1]):
        return False
    dx, dy = np.abs(path[-1] - path[0])
    arc = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    return dx > 2 * dy and np.hypot(dx, dy) > .8 * arc


def _direction(path, raw):
    """Vote with local timing differences, discounting isolated crossings."""
    times = _times(path, raw)
    step = max(1, len(path)//6)
    change = np.clip(times[step:] - times[:-step], -.08, .08)
    vote = change.sum()
    if vote < 0:
        path = path[::-1]
    # The pen often hovers across a crossbar before touching down, which makes
    # the timing vote weak or backward. When timing cannot tell, follow how
    # Latin script writes straight horizontal bars: left to right.
    if abs(vote) < WEAK_VOTE * .08 * max(1, len(change)) and _horizontal_bar(path) \
            and path[-1, 0] < path[0, 0]:
        path = path[::-1]
    if len(path) > 2 and np.array_equal(path[0], path[-1]):
        # Begin at the strongest wrap in the measured phase.
        t = _times(path[:-1], raw)
        radius = max(1, len(t)//12)
        phase = sum(np.roll(t,i) for i in range(-radius,radius+1))
        k = int(np.argmax(np.roll(phase,radius)-np.roll(phase,-radius)))
        path = np.vstack([path[k:],path[1:k+1]])
    return path


def _crossing(path, motion, after):
    """Choose the final sustained traversal after both stems, in either direction."""
    clock, xy, gyro, valid = motion
    axis = path[-1]-path[0]
    span = np.linalg.norm(axis)
    if span < 6:
        return None
    axis = axis/span
    delta = xy-path[0]
    along = np.einsum('ij,j->i',delta,axis)
    lateral = np.abs(np.einsum('ij,j->i',delta,[-axis[1],axis[0]]))
    near = (valid & (clock>=after-.04) & (clock<=after+.45)
            & (lateral<max(7,.38*span)) & (along>-.24*span) & (along<1.24*span))
    best = None
    for i in np.flatnonzero(near):
        for j in range(i+1,len(clock)):
            if not near[j] or clock[j]-clock[i]>.25:
                break
            distance = along[j]-along[i]
            if abs(distance)<.56*span or clock[j]-clock[i]<.035:
                continue
            if min(along[i],along[j])>.41*span or max(along[i],along[j])<.59*span:
                continue
            walk = np.abs(np.diff(along[i:j+1])).sum()
            if abs(distance)<.88*walk:
                continue
            dt = np.diff(clock[i:j+1])
            projected = float(dt @ (gyro[i:j]@axis))
            if np.sign(distance)*projected<.25*span:
                continue
            score = abs(distance)-abs(min(along[i],along[j]))-abs(max(along[i],along[j])-span)
            if best is None or clock[i]>=best[1] or (clock[i]<best[1] and score>best[2]):
                best = clock[i],clock[j],score,distance,projected
    return best


def _passes(skeleton, raw, motion=None, cues=None):
    paths = [np.array(s['points']) for s in join_strokes(trace_strokes(skeleton))]
    # A short chord closing a bowl belongs to that pass, before its exit.
    for i, chord in enumerate(paths):
        if len(chord)<3 or len(chord)>24:
            continue
        for j,p in enumerate(paths):
            if len(p) < 3*len(chord):
                continue
            a,b = [np.flatnonzero((p==q).all(axis=1)) for q in chord[[0,-1]]]
            if not len(a) or not len(b):
                continue
            a,b = a[0],b[0]
            if a>b:
                a,b,chord = b,a,chord[::-1]
            if b-a < 2*len(chord) or a>len(chord):
                continue
            loop = np.vstack([p[a:b+1],chord[-2::-1]])
            if abs(cv2.contourArea(loop.astype(np.float32)))<15:
                continue
            # Start the bowl at the exit junction and follow the measured turn.
            around = np.vstack([p[b:a:-1], chord])
            if np.median(np.diff(_times(around,raw))) < 0:
                around = around[::-1]
            paths[j] = np.vstack([around, p[b+1:]])
            paths[i] = np.empty((0,2),int)
            break
    paths = [p for p in paths if len(p)]
    # A tall downstroke may be joined to the bowl that starts at its top.
    # Split at a measured early turn so the stem is not drawn bottom-up.
    separated = []
    for p in paths:
        top = int(np.argmin(_times(p,raw)))
        if (len(p)>50 and min(top,len(p)-top)>20 and np.ptp(p[:,1])>2*np.ptp(p[:,0])
                and np.ptp(p[:top,0])>10 and np.ptp(p[top:,0])<12
                and p[-1,1]-p[top,1]>.9*np.ptp(p[:,1])
                and p[top,1] <= p[:,1].min()+3):
            separated.extend([p[top:],p[:top+1]])
        else:
            separated.append(p)
    paths = [_direction(p,raw) for p in separated]
    anchors = np.array([np.median(_times(p,raw)) for p in paths])
    # A bridge across two tall strokes is written once both stems exist.
    for i,p in enumerate(paths):
        if len(p)<3 or np.ptp(p[:,0]) < 2*np.ptp(p[:,1]):
            continue
        stems = []
        for end in p[[0,-1]]:
            matches = [j for j,q in enumerate(paths) if np.ptp(q[:,1])>np.ptp(p[:,0])
                       and np.linalg.norm(q-end,axis=1).min()<2]
            if matches:
                stems.append(matches[0])
        if len(set(stems))==2:
            after = max(anchors[stems])
            anchors[i] = max(anchors[i],after+.001)
            hit = _crossing(p,motion,after) if motion is not None else None
            if hit is not None:
                start,end,_,delta,gyro = hit
                if delta<0:
                    paths[i] = p[::-1]
                anchors[i] = (start+end)/2
                if cues is not None:
                    sign = np.sign(p[-1,0]-p[0,0])
                    cues.append(dict(start_s=float(start),end_s=float(end),
                                     led_along_px=float(sign*delta),gyro_along_px=float(sign*gyro),
                                     entry=paths[i][0].tolist(),exit=paths[i][-1].tolist()))
    for i,p in enumerate(paths):
        # Join an incoming connector before a closed turn.
        if len(p)>1 and np.array_equal(p[0],p[-1]):
            for j,q in enumerate(paths):
                if len(q)>=len(p) or np.ptp(q[:,0])==0:
                    continue
                if q[:,0].max() <= p[:,0].min()+3 and np.linalg.norm(q[0]-p,axis=1).min()<2:
                    paths[j] = q[::-1]
                    anchors[j] = min(anchors[j], anchors[i]-.001)
        if len(p)<3:
            continue
        # A short rising flourish attached to the top of a long descender
        # comes after its return even when the marker crossed it on approach.
        for j,q in enumerate(paths):
            if i==j or len(q)<2*len(p) or abs(anchors[i]-anchors[j])>.35:
                continue
            height = np.ptp(q[:,1])
            if height<2*np.ptp(p[:,1]) or height<20:
                continue
            near = np.linalg.norm(p[[0,-1],None]-q,axis=2).min(axis=1)
            if min(near)>2 or max(near)<10:
                continue
            oriented = p if near[0]<near[1] else p[::-1]
            if (oriented[0,1] < q[:,1].min()+height*.25 and
                    oriented[-1,1]<oriented[0,1] and oriented[-1,0]>q[:,0].max()+5
                    and q[-1,1]<q[:,1].min()+height*.45):
                paths[i] = oriented
                anchors[i] = max(anchors[i],anchors[j]+.001)
    # A short entry meeting a longer stroke below a reversal can be
    # genuine writing. Keep it before the upward and returning branches.
    entries = set()
    for i,p in enumerate(paths):
        if not 5<=len(p)<15 or np.ptp(p[:,0])<2*np.ptp(p[:,1]):
            continue
        arm = p if p[0,0]<p[-1,0] else p[::-1]
        for j,q in enumerate(paths):
            if len(q)<3*len(p) or arm[0,0]>=q[:,0].min()-3:
                continue
            k = int(np.argmin(np.linalg.norm(q-arm[-1],axis=1)))
            if (np.linalg.norm(q[k]-arm[-1])<=2 and 5<k<len(q)//2
                    and q[0,1]+6<q[k,1] and q[0,0]>q[k,0]):
                entries.add(i)
                paths[i] = arm
                anchors[i] = min(anchors[i],anchors[j]-.01)
                break
    long_paths = [p for p in paths if len(p)>=15]
    if long_paths:
        main = np.zeros_like(skeleton)
        for p in long_paths:
            main[p[:,1],p[:,0]] = True
        dist = cv2.distanceTransform((~main).astype('uint8'),cv2.DIST_L2,5)
        keep = [k for k,p in enumerate(paths) if k in entries or len(p)>=15 or
                (_times(p,dist).min()>2 and _times(p,dist).max()>9)]
        paths = [paths[k] for k in keep]
        anchors = anchors[keep]
    order = np.argsort(anchors,kind='stable')
    # Prefer connected continuations when median timestamps are tied.
    for k in range(1,len(order)-1):
        last = paths[order[k-1]][-1]
        i,j = order[k:k+2]
        if (abs(anchors[i]-anchors[j])<.06 and np.linalg.norm(paths[j][0]-last)<4
                and np.linalg.norm(paths[i][0]-last)>12):
            order[k:k+2] = [j,i]
    ordered = [paths[k] for k in order]
    # A rising ligature ending at a downstroke must precede the downstroke.
    # A short transverse arm at the same junction follows the vertical pass.
    for i in range(len(ordered)-2):
        group = ordered[i:i+3]
        rise = [p for p in group if p[-1,0]-p[0,0]>12 and p[0,1]-p[-1,1]>max(10,.65*np.ptp(p[:,0]))]
        stem = [p for p in group if p[-1,1]-p[0,1]>18 and np.ptp(p[:,0])<.55*np.ptp(p[:,1])]
        bar = [p for p in group if np.ptp(p[:,0])>1.25*np.ptp(p[:,1]) and np.ptp(p[:,1])<16]
        if len(rise)==len(stem)==len(bar)==1:
            a,b,c = rise[0],stem[0],bar[0]
            if (a is not c and np.linalg.norm(a[-1]-b[0])<=3
                    and np.linalg.norm(c[0]-b[0])<=5 and c[-1,0]>b[0,0]+10):
                # Split at the bend where the rising movement reaches the bar.
                joint = int(np.argmin(c[:,1]+.25*(c[:,0]-b[0,0])))
                ordered[i:i+3] = [np.vstack([a,c[:joint+1]]),np.vstack([c[joint::-1],b]),c[joint:]]
    # A terminal loop can share an approach with a short projecting tail.
    # Split at the actual junction rather than emitting the tail on entry.
    for i in range(1,len(ordered)-1):
        prev,link,loop = ordered[i-1:i+2]
        if len(link)>len(loop)*.45 or not np.array_equal(loop[0],loop[-1]):
            continue
        j = int(np.argmin(np.linalg.norm(link-prev[-1],axis=1)))
        k = int(np.argmin(np.linalg.norm(loop[:-1]-link[-1],axis=1)))
        if (1<j<len(link)-2 and np.linalg.norm(link[j]-prev[-1])<=2 and
                np.linalg.norm(loop[k]-link[-1])<=2):
            ordered[i:i+2] = [link[j:],np.vstack([loop[k:],loop[1:k+1]]),link[j::-1]]
            break
    # A return across the page can give a connector a late timestamp.
    # Restore the continuous route only when both ends of the connector
    # join the preceding mark and the stem leading into a closed loop.
    for i in range(1,len(ordered)-2):
        loop, stem = ordered[i:i+2]
        if len(loop)<12 or not np.array_equal(loop[0],loop[-1]):
            continue
        gap = np.linalg.norm(loop[0]-ordered[i-1][-1])
        if gap<15 or np.linalg.norm(stem[0]-loop[0])>10:
            continue
        for j in range(i+2,min(i+5,len(ordered))):
            link = ordered[j]
            if (np.linalg.norm(link[0]-ordered[i-1][-1])<=5 and
                    np.linalg.norm(link[-1]-stem[-1])<=5 and
                    np.min(_times(link,raw))<=np.median(_times(loop,raw))):
                ordered.pop(j)
                ordered[i:i+2] = [link,stem[::-1],loop]
                break
    return ordered


def _anchor_returns(paths, points, target, clock, cumulative, motion):
    """Align a descending loop to its measured downstroke and bottom turn."""
    _, xy, gyro, valid = motion
    for p in paths:
        height = np.ptp(p[:,1])
        if height<18 or height<1.25*np.ptp(p[:,0]):
            continue
        bottom = np.argmax(p[:,1])
        if p[bottom,1]-max(p[0,1],p[-1,1])<.6*height:
            continue
        entry = np.flatnonzero((points==p[0]).all(axis=1))
        base = np.flatnonzero((points==p[bottom]).all(axis=1))
        if not entry.size or not base.size or entry[0]>=base[0]:
            continue
        a,b = entry[0],base[0]
        expected = np.interp(target[b],cumulative,clock)
        near = (np.abs(clock-expected)<.25)&valid&(np.abs(xy[:,0]-p[bottom,0])<.55*height)
        indices = np.flatnonzero(near)
        if not len(indices):
            continue
        end = indices[np.argmax(xy[indices,1])]
        if abs(xy[end,1]-p[bottom,1])>.32*height:
            continue
        start = end
        while start>0 and clock[end]-clock[start-1]<.32 and xy[start-1,1]<=xy[start,1]+.1:
            start -= 1
        if (end-start<3 or xy[end,1]-xy[start,1]<.65*height
                or np.mean(gyro[start:end,1])<50 or not np.isfinite(xy[start:end]).all()):
            continue
        # Retain earlier strokes and leave time for the return and flourish.
        k = max(0,a-(b-a))
        if target[k]<cumulative[start]<cumulative[end]<target[-1]:
            target[k:] = np.interp(target[k:],[target[k],target[a],target[b],target[-1]],
                                    [target[k],cumulative[start],cumulative[end],target[-1]])


def schedule(skeleton, ink, raw, track, state, motion=None, cues=None, branches=None, evidence=None, decisions=None, groups=None, route=None):
    """Map a single moving pen to the clock, omitting airborne intervals."""
    paths = _passes(skeleton, raw, motion, cues)
    if not paths:
        return raw
    # A rising approach may share the first few pixels of the descending
    # stroke in reverse. Visit the shared connector on the way up, once.
    turns = {}
    if evidence is not None and motion is not None:
        from .path_votes import choose
        turns = choose(paths,raw,motion,track[:,3],ink,evidence,decisions)
    if groups is not None:
        from .sensor_route import sensor_order
        sensor_order(paths,raw,groups,motion,track,decisions)
    if route is not None:
        route.extend(paths)
    sequence = [paths[0]]
    for previous,p in zip(paths,paths[1:]):
        if len(p)>24 and p[0,1]<previous[-1,1] and np.ptp(p[:,1])>25:
            join = int(np.argmin(np.linalg.norm(p-previous[-1],axis=1)))
            if (2<=join<=min(24,len(p)//3) and np.linalg.norm(p[join]-previous[-1])<=2
                    and np.ptp(p[:join+1,0])<=5 and p[-1,1]<p[:,1].max()-12):
                sequence.append(p[join::-1])
        sequence.append(p)
    points = np.vstack(sequence)
    _,first = np.unique(points,axis=0,return_index=True)
    points = points[np.sort(first)]
    if len(points)<2:
        return raw
    y,x = points[:,1], points[:,0]
    # Preserve the observed distribution of ink times, smoothing clumps
    # with measured travel. Neither clock advances through an inferred lift.
    clock = track[:,0]
    active = (state[:-1]==1)&(state[1:]==1)
    travel = np.where(active,np.linalg.norm(np.diff(track[:,1:3],axis=0),axis=1),0.)
    cumulative = np.r_[0.,np.cumsum(travel)]
    start,end = raw[ink].min(),raw[ink].max()
    lo,hi = np.interp([start,end],clock,cumulative)
    if hi<=lo:
        return raw
    progress = np.interp(np.sort(raw[y,x]),clock,cumulative)
    target = .55*progress+.45*np.linspace(lo,hi,len(x))
    target[0],target[-1] = lo,hi
    # Anchor the interior of each crossbar to its measured traverse.
    for cue in cues or []:
        left,right = np.array(cue['entry']),np.array(cue['exit'])
        vector = right-left
        fraction = (points-left)@vector / (vector@vector)
        residual = np.linalg.norm(points-left-fraction[:,None]*vector,axis=1)
        indices = np.flatnonzero((residual<4)&(fraction>.10)&(fraction<.90))
        if len(indices)<3:
            continue
        a,b = indices[0],indices[-1]
        if b-a>2*len(indices) or a==0 or b==len(x)-1:
            continue
        u,v = np.interp([cue['start_s'],cue['end_s']],clock,cumulative)
        if not lo<u<v<hi:
            continue
        target = np.interp(target,[lo,target[a],target[b],hi],[lo,u,v,hi])
    if motion is not None:
        _anchor_returns(paths,points,target,clock,cumulative,motion)
    stamps = np.clip(np.interp(target,cumulative,clock),start,end)
    stamps[0],stamps[-1] = start,end
    centers = np.zeros_like(ink)
    centers[y,x] = True
    result = np.full(ink.shape,np.inf)
    result[y,x] = stamps
    # Never assign ink on one letter to a closer but disconnected stroke.
    count,components,boxes,_ = cv2.connectedComponentsWithStats(ink.astype('uint8'))
    for k in range(1,count):
        left,top,w,h,_ = boxes[k]
        box = np.s_[top:top+h,left:left+w]
        region = components[box]==k
        seeds = centers[box] & region
        if not seeds.any():
            result[box][region] = np.median(raw[box][region])
            continue
        _,labels = cv2.distanceTransformWithLabels((~seeds).astype('uint8'),
            cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.full(int(labels.max())+1,np.inf)
        lut[labels[seeds]] = result[box][seeds]
        result[box][region] = lut[labels[region]]
    # At a junction the nearest center may belong to a later pass. A pen
    # covers a disk on its first visit, clipped to the existing ink.
    radius = cv2.distanceTransform(ink.astype('uint8'),cv2.DIST_L2,5)
    # Only expand at true branches. Straight passes retain one time per section.
    degree = np.zeros_like(ink,dtype=np.uint8)
    for segment in trace_strokes(skeleton):
        for px,py in (segment['points'][0],segment['points'][-1]):
            degree[py,px] += 1
    junction = cv2.dilate((degree>=3).astype('uint8'),np.ones((7,7),np.uint8))
    for px,py,stamp in zip(x,y,stamps):
        if not junction[py,px]:
            continue
        r = max(1,int(radius[py,px]-.3))
        box = np.s_[max(0,py-r):py+r+1,max(0,px-r):px+r+1]
        dy,dx = np.ogrid[max(-py,-r):r+1,max(-px,-r):r+1]
        patch = result[box]
        brush = (dy*dy+dx*dx)[:patch.shape[0],:patch.shape[1]]<=r*r
        np.minimum(patch,stamp,out=patch,where=brush & ink[box])
    if branches is not None:
        for i,(p,q) in enumerate(zip(paths,paths[1:])):
            if not (5<=len(p)<16 and len(q)>3*len(p) and p[-1,0]>p[0,0]+4):
                continue
            k = int(np.argmin(np.linalg.norm(q-p[-1],axis=1)))
            if 5<k<len(q)//2 and np.linalg.norm(q[k]-p[-1])<=2 and q[0,1]+6<q[k,1]:
                branches.append((p,q,k,turns.get(id(p))))
        # Keep projecting terminals out of the entry brush until closure.
        for loop,tail in zip(paths,paths[1:]):
            if len(loop)<24 or not np.array_equal(loop[0],loop[-1]) or len(tail)>len(loop)*.40:
                continue
            closed = _times(loop,result).max()
            tip = _times(tail,result).max()
            if tip<=closed:
                continue
            direction = tail[-1]-tail[0]
            d = np.linalg.norm(direction)
            if d<2:
                continue
            ys,xs=np.nonzero(ink)
            rel=np.column_stack([xs,ys])-tail[0]
            along=rel@direction/d
            across=abs(rel@np.array([-direction[1],direction[0]])/d)
            region=(along>d*.4)&(along<d+5)&(across<4)&(result[ys,xs]>=closed-.5)
            result[ys[region],xs[region]]=np.maximum(result[ys[region],xs[region]],
                    closed+(tip-closed)*np.clip(along[region]/d,0,1))
    return result
