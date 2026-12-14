"""Match complete ink segments to directed portions of a measured pass."""
import cv2
import numpy as np

from ..vision.extract_strokes import trace_strokes
from .handwriting import join_strokes
from .single_pen import _visit


def match(p, t, xy, gyro, travel, breaks):
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    length = arc[-1]
    near = np.all((xy>=p.min(0)-22)&(xy<=p.max(0)+22),axis=1)
    ids = np.flatnonzero(near)
    if not len(ids):
        return None
    # Only score short windows. Bound the candidate count during long holds.
    ids = ids[::max(1,(len(ids)+239)//240)]
    u,v = np.meshgrid(ids,ids)
    ratio = (travel[v]-travel[u])/length
    ok = ((ratio>.47)&(ratio<1.65)&(t[v]-t[u]>=.025)&(t[v]-t[u]<.65)&
          (breaks[u]==breaks[v]))
    u,v = u[ok],v[ok]
    if not len(u):
        return None
    q = np.linspace(0,1,13)
    at = travel[u,None]+q*(travel[v]-travel[u])[:,None]
    index = np.searchsorted(travel,at).clip(u[:,None],v[:,None])
    samples = xy[index]
    turn = np.diff(gyro[index],axis=1)
    best = None
    closed = np.linalg.norm(p[-1]-p[0])<.14*length
    for shift in (range(0,len(p)-1,max(1,len(p)//8)) if closed else [0]):
        ring = np.roll(p[:-1],shift,axis=0) if shift else p
        if shift:
            ring = np.vstack([ring,ring[0]])
        for line in (ring,ring[::-1]):
            knots = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
            points = np.column_stack([np.interp(q*knots[-1],knots,col) for col in line.T])
            diff = points-samples
            dist = np.hypot(diff[:,:,0],diff[:,:,1])
            delta = np.diff(points,axis=0)
            agreement = (turn*delta).sum((1,2))/np.maximum(1,np.linalg.norm(turn,axis=(1,2))*np.linalg.norm(delta))
            cost = dist.mean(1)+.18*(dist[:,0]+dist[:,-1])+4*(1-agreement)+4*np.abs(1-ratio[ok])
            k = int(np.argmin(cost))
            if best is None or cost[k]<best[0]:
                best = (float(cost[k]),line,int(u[k]),int(v[k]))
    return best


def directed_segments(skeleton,t,xy,gyro):
    travel = np.r_[0.,np.cumsum(np.nan_to_num(np.linalg.norm(np.diff(xy,axis=0),axis=1)))]
    integral = np.vstack([np.zeros(2),np.cumsum(gyro[:-1]*np.diff(t)[:,None],axis=0)])
    breaks = np.cumsum(~np.isfinite(xy).all(1))
    segments = []
    for s in join_strokes(trace_strokes(skeleton)):
        p = np.array(s['points'])
        if len(p)<5:
            continue
        hit = match(p,t,xy,integral,travel,breaks)
        if hit is not None:
            segments.append(hit)
    return sorted(segments,key=lambda a:a[2]+a[3])


def crossbar_return(line, a, b, clock, xy, gyro, limit):
    """Find a sustained second sweep after repositioning along a crossbar."""
    v = line[-1]-line[0]
    length = np.linalg.norm(v)
    if length<20 or abs(v[0])<3*abs(v[1]) or length<.85*(len(line)-1):
        return None
    axis = v/length
    ids = np.flatnonzero((clock>=clock[b]-.04)&(clock<=min(limit,clock[b]+.25)))
    if len(ids)<5 or not np.isfinite(xy[ids]).all():
        return None
    along = np.einsum('ij,j->i',xy[ids]-line[0],axis)
    side = np.einsum('ij,j->i',xy[ids]-line[0],[-axis[1],axis[0]])
    i = along.argmax()
    j = i+along[i:].argmin()
    span = along[i]-along[j]
    if (span<.56*length or j-i<3 or along[i]<.64*length or along[j]>.33*length
            or np.max(abs(side[i:j+1]))>12 or np.abs(np.diff(along[i:j+1])).sum()>1.28*span):
        return None
    u,w = ids[i],ids[j]
    if gyro[u:w].mean(0)@axis>=-25:
        return None
    return line[::-1],u,w


def rotate_to_entry(p,previous):
    """Enter a closed arc where the preceding stroke actually ends."""
    if len(p)<12 or not np.array_equal(p[0],p[-1]):
        return p
    d = np.linalg.norm(p[:-1]-previous,axis=1)
    if d.min()>6:
        return p
    loop = np.roll(p[:-1],-int(d.argmin()),axis=0)
    return np.vstack([loop,loop[0]])


def fit_sequence(skeleton, ink, track, xy, gyro, state, evidence):
    """Recover a progressive line when frame alignment gives no early anchors.

    Assign whole segments to visits before projecting their width onto
    the page. A second pass cannot overwrite an unrelated neighboring arc.
    """
    if evidence is None or evidence['direct_change'].any():
        return None
    clock = track[:,0]
    y,x = np.nonzero(skeleton)
    ok = np.isfinite(xy).all(1)
    if (len(x)<25 or ok.sum()<30 or np.ptp(x)<2.5*np.ptp(y)
            or np.corrcoef(clock[ok],xy[ok,0])[0,1]<.89):
        return None
    hits = directed_segments(skeleton,clock,xy,gyro)
    if len(hits)<5 or np.median([h[0] for h in hits])>13:
        return None
    _,labels,boxes,_ = cv2.connectedComponentsWithStats(ink.astype('uint8'))
    ids = [labels[line[0,1],line[0,0]] for _,line,_,_ in hits]
    if len(set(ids))!=len(boxes)-1:
        return None
    for j,(cost,p,a,b) in enumerate(hits):
        if j and ids[j-1]==ids[j]:
            p = rotate_to_entry(p,hits[j-1][1][-1])
            limit = clock[hits[j+1][2]] if j+1<len(hits) else clock[-1]
            sweep = crossbar_return(p,a,b,clock,xy,gyro,limit)
            if sweep is not None:
                p,a,b = sweep
        hits[j] = cost,p,a,b
    first = np.full(ink.shape,np.inf)
    second = first.copy()
    share = np.ones_like(first)
    best = first.copy()
    owner = np.full(ink.shape,-1,int)
    events = []
    contacts = state.copy()
    # Split conflicting proposals in time order at a shared boundary.
    mids = np.array([.5*(clock[a]+clock[b]) for _,_,a,b in hits])
    for j,(cost,p,a,b) in enumerate(hits):
        delta = p[-1]-p[0]
        length = np.linalg.norm(delta)
        start,stop = clock[a],clock[b]
        if j and start<clock[hits[j-1][3]]:
            start = max(start,.5*(mids[j-1]+mids[j]))
        if j+1<len(hits) and stop>clock[hits[j+1][2]]:
            stop = min(stop,.5*(mids[j]+mids[j+1]))
        if stop<=start:
            start,stop = mids[j]-.005,mids[j]+.005
        # A fast reversal on a straight stem can be the upward return.
        # Prefer the preceding full traversal if it ends at this reversal.
        ret = None
        if length>15 and abs(delta[1])>2*abs(delta[0]) and length>.83*(len(p)-1):
            direction = delta/length
            prior = np.flatnonzero((clock>=start-.21)&(clock<start-.04)&ok)
            if len(prior) and delta[1]<0:
                dist = np.linalg.norm(xy[prior]-p[-1],axis=1)
                u = prior[np.argmin(dist)]
                if (dist.min()<11 and np.all(ok[u:a+1]) and
                        (xy[u]-xy[a])@direction>.65*length and
                        gyro[u:a].mean(0)@direction<-25 and
                        (not j or mids[j-1]<clock[u])):
                    p=p[::-1]
                    ret=stop
                    start,stop=clock[u],clock[a]
                    a=u
            elif delta[1]>0:
                later = np.flatnonzero((clock>stop+.03)&(clock<=stop+.20)&ok)
                if len(later):
                    dist = np.linalg.norm(xy[later]-p[0],axis=1)
                    v = later[np.argmin(dist)]
                    if (dist.min()<8 and np.all(ok[b:v+1]) and
                            (xy[v]-xy[b])@direction<-.7*length and
                            gyro[b:v].mean(0)@direction<-25 and
                            (j+1==len(hits) or mids[j+1]>clock[v])):
                        ret=clock[v]
        # Avoid squeezing a supported stroke into a single frame because of
        # a constant local projection error at the edge of the sheet.
        if (cost<14 or (cost<27 and length>28 and np.linalg.norm(xy[b]-xy[a])>.65*length)) and np.all(ok[a:b+1]) and np.any(track[a:b+1,3]==0):
            contacts[a:b+1] = 1
        if (j and ids[j]==ids[j-1] and len(p)>15 and np.linalg.norm(p[0]-hits[j-1][1][-1])<=8
                and .04<start-events[-1]['end_s']<.28):
            start = max(events[-1]['end_s']+.005,start-.13)
        left,top,w,h,_ = boxes[ids[j]]
        region = np.s_[top:top+h,left:left+w]
        ys,xs = np.nonzero(labels[region]==ids[j])
        ys,xs = ys+top,xs+left
        points = np.column_stack([xs,ys]).astype('float32')
        dist,nearest = cv2.batchDistance(points,p.astype('float32'),cv2.CV_32F,
                                        normType=cv2.NORM_L2,K=1)
        d = dist[:,0]
        # At intersections, reserve the narrow center of the earlier
        # pass so that the later stroke cannot punch a hole in it.
        take = (best[ys,xs]>2.8*ink.shape[1]/640)&(d<best[ys,xs]-.3)
        key = ys[take],xs[take]
        best[key] = d[take]
        owner[key] = j
        arc = np.r_[0.,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
        along = arc[nearest[take,0]]/arc[-1]
        first[key] = start+along*(stop-start)
        second[key],share[key] = np.inf,1.
        if ret is not None and ret>stop:
            second[key] = ret-along*(ret-stop)
            share[key] = .64+.35*along**5
        # A compact mark can collapse to a single path even though the
        # sensor records an ascent and a second descent. Keep both layers.
        if (ids.count(ids[j])==1 and 10<delta[1]<30 and abs(delta[0])<delta[1]*.55
                and j and ret is None):
            region_start = max(events[-1]['end_s'],start-.28)
            near = np.flatnonzero((clock>=region_start)&(clock<=start)&ok&
                                  (np.abs(xy[:,0]-p[0,0])<10))
            if len(near)>=6:
                u = near[xy[near,1].argmax()]
                v = near[xy[near,1].argmin()]
                if (v-u>=3 and ok[u:b+1].all() and np.all(state[u:b+1]==1)
                        and xy[u,1]-xy[v,1]>.8*delta[1]
                        and gyro[u:v,1].mean()<-30 and gyro[a:b,1].mean()>30):
                    depth = np.clip((key[0]-p[0,1])/delta[1],0,1)
                    side = key[1]-p[0,0]
                    alpha = np.clip(.48+.095*side,0,1)
                    early = (alpha>.04)&(key[0]<=p[-1,1]+1)
                    repeat_key = key[0][early],key[1][early]
                    second[repeat_key] = first[repeat_key]
                    first[repeat_key] = clock[u]+(1-depth[early])*(clock[v]-clock[u])
                    share[repeat_key] = np.minimum(.93,alpha[early])
                    start = clock[u]
                    ret = stop
        events.append(dict(start_s=float(start),end_s=float(stop),origin=p[0].tolist(),
                           target=p[-1].tolist(),cost=cost,return_s=None if ret is None else float(ret)))
    if np.percentile(best[ink],99)>10:
        return None
    # A short branch may be a turn that retraces its approach. Use the
    # observed ascent and descent, keeping the connector ahead of the turn.
    for j in range(1,len(hits)):
        arm,base = hits[j-1][1],hits[j][1]
        if ids[j-1]!=ids[j] or len(arm)<8 or len(base)<1.65*len(arm):
            continue
        k = int(np.argmin(np.linalg.norm(base-arm[-1],axis=1)))
        if (k<6 or k>len(base)-7 or np.linalg.norm(base[k]-arm[-1])>3 or
                base[-1,0]-base[0,0]<18 or arm[-1,1]-arm[0,1]<12):
            continue
        local = (owner==j-1)|(owner==j)
        window = (clock>=events[j-1]['start_s']-.23)&(clock<=events[j]['end_s']+.02)&ok
        near = np.flatnonzero(window & (np.linalg.norm(xy-arm[0],axis=1)<25))
        if len(near)<6:
            continue
        turn = near[xy[near,1].argmin()]
        before,after = near[near<turn],near[near>turn]
        if not len(before) or not len(after):
            continue
        u,v = before[xy[before,1].argmax()],after[xy[after,1].argmax()]
        if (min(xy[u,1],xy[v,1])-xy[turn,1]<8 or not ok[u:v+1].all() or
                gyro[u:turn,1].mean()>-20 or gyro[turn:v,1].mean()<20):
            continue
        begin = max(clock[u],events[j-2]['end_s']+.01 if j>=2 else clock[0])
        if clock[turn]-begin<.055 or clock[v]-clock[turn]<.035:
            continue
        ys,xs = np.nonzero(local)
        pts = np.column_stack([xs,ys])
        outbound = np.vstack([base[:k+1],arm[::-1]])
        inward = np.vstack([arm,base[k:]])
        d1,early = _visit(pts,outbound,begin,clock[turn])
        d2,late = _visit(pts,inward,clock[turn],clock[v])
        ratio = np.clip(.5+(d2-d1)/10,0,1)
        common = (ratio>.05)&(ratio<.95)&(late-early>.008)
        first[local] = np.where(ratio>.05,early,late)
        second[local] = np.where(common,late,np.inf)
        share[local] = np.where(common,ratio,1.)
        events[j-1].update(start_s=float(begin),end_s=float(clock[turn]),
                           origin=base[0].tolist(),target=arm[0].tolist())
        events[j].update(start_s=float(clock[turn]),end_s=float(clock[v]),
                         origin=arm[0].tolist(),turn_s=float(clock[turn]))
    return first,second,share,contacts,events
