"""Serialize proposed ink events into one moving nib on the recording clock."""
import cv2
import numpy as np


def serialize(first, second, share, clock, state, radius):
    """One bounded footprint per timestamp, including light return passes.

    Cluster in chronological order. Separate distant updates even when the
    timing proposals coincide. Reserve travel time without depositing ink
    along a jump. Never use a missing or raised interval to place ink.
    """
    y,x = np.nonzero(np.isfinite(first))
    repeat = np.flatnonzero(np.isfinite(second[y,x]))
    if len(x)<2:
        return np.empty((0,4))
    positions = np.column_stack([x,y]).astype(float)
    positions = np.vstack([positions,positions[repeat]])
    proposed = np.r_[first[y,x],second[y[repeat],x[repeat]]]
    start,end = proposed.min(),proposed.max()
    contact = (state[:-1]==1)&(state[1:]==1)
    travel = np.r_[0.,np.cumsum(np.diff(clock)*contact)]
    lo,hi = np.interp([start,end],clock,travel)
    if hi<=lo:
        raise ValueError("No continuous contact interval for replay")
    segments = np.flatnonzero(contact)
    start = max(start, clock[segments[travel[segments+1]>lo][0]])
    end = min(end, clock[segments[travel[segments]<hi][-1]+1])
    order = np.argsort(proposed,kind='stable')
    # Nearby competing events are proposals, not separate virtual pens.
    # Sweep one local neighborhood at a time before moving to the next.
    remaining = np.ones(len(order),bool)
    route = []
    i = 0
    pos = positions[order]
    stamps = proposed[order]
    limit = np.searchsorted(stamps,stamps+.085)
    last = pos[0]
    while i<len(order):
        indices = i+np.flatnonzero(remaining[i:limit[i]])
        diff = pos[indices]-last
        distance = np.hypot(diff[:,0],diff[:,1])
        choice = np.argmin(distance+450*(stamps[indices]-stamps[i]))
        anchor = indices[choice]
        nearby = pos[indices]-pos[anchor]
        hit = (np.hypot(nearby[:,0],nearby[:,1])<=radius) & (abs(stamps[indices]-stamps[anchor])<.015)
        chosen = indices[hit]
        route.extend(chosen)
        remaining[chosen]=False
        last=pos[anchor]
        while i<len(order) and not remaining[i]:
            i+=1
    order = order[route]
    times = proposed[order]
    px,py = positions[order].T
    # Keep a running box rather than merging a chain of near neighbors.
    groups = np.zeros(len(px),int)
    left=right=px[0]
    top=bottom=py[0]
    origin=times[0]
    k=0
    for i,(a,b,t) in enumerate(zip(px,py,times)):
        left,right = min(left,a),max(right,a)
        top,bottom = min(top,b),max(bottom,b)
        if t-origin>.006 or (right-left)**2+(bottom-top)**2>(2*radius)**2:
            k+=1
            left=right=a
            top=bottom=b
            origin=t
        groups[i]=k
    if k==0:
        first[y,x]=start
        second[y,x]=np.inf
        share[y,x]=1.
        return np.array([[start,x.mean(),y.mean(),len(x)]])
    counts=np.bincount(groups)
    avg=lambda v: np.bincount(groups,weights=v)/counts
    centers=np.column_stack([avg(px),avg(py)])
    length=np.linalg.norm(np.diff(centers,axis=0),axis=1)
    # An isolated fleck between two adjacent visits should travel with
    # its spatial neighbors. Move whole groups to preserve footprint size.
    means=avg(times)
    sequence=list(range(len(counts)))
    for i in np.flatnonzero((length[:-1]>1.5*radius)&(length[1:]>1.5*radius))+1:
        if counts[i]>20 or np.linalg.norm(centers[i-1]-centers[i+1])>2*radius:
            continue
        dist=np.linalg.norm(centers-centers[i],axis=1)
        candidates=np.flatnonzero((dist<radius)&(abs(means-means[i])<.25)&(counts>counts[i]))
        if len(candidates):
            j=candidates[np.argmin(dist[candidates])]
            sequence.remove(i)
            sequence.insert(sequence.index(j),i)
    groups=np.argsort(sequence)[groups]
    centers=centers[sequence]
    counts=counts[sequence]
    length=np.linalg.norm(np.diff(centers,axis=0),axis=1)
    # Long distances are repositioning, not a painted line.
    steps=np.maximum(.0007,np.minimum(length,40)/1400.)
    reserve=np.r_[0.,np.cumsum(steps)]
    reserve*=min(1.,.65*(hi-lo)/reserve[-1])
    target=np.interp(np.sort(means),clock,travel)
    # Project onto a monotonically increasing clock with minimum travel
    # time, keeping unaffected areas close to their proposed timestamps.
    extra=target-reserve
    extra=np.clip(extra,lo,hi-reserve[-1])
    extra[0],extra[-1]=lo,hi-reserve[-1]
    scheduled=reserve+.5*(np.maximum.accumulate(extra)+np.minimum.accumulate(extra[::-1])[::-1])
    when=np.clip(np.interp(scheduled,travel,clock),start,end)
    when[0],when[-1]=start,end
    actual=np.empty_like(proposed)
    actual[order]=when[groups]
    first[y,x]=actual[:len(x)]
    second[y[repeat],x[repeat]]=actual[len(x):]
    swap=second<first
    first[swap],second[swap]=second[swap],first[swap]
    same=np.isfinite(first)&(second==first)
    second[same]=np.inf
    share[same]=1.
    return np.column_stack([when,centers,counts])


def _curve(a, b, c, d):
    t = np.linspace(0., 1., 49)[:, None]
    return (1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t**2*c + t**3*d


def _visit(points, curve, begin, end):
    """Project onto a round brush sweep, with time proportional to arc length."""
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    squared = np.sum((points[:, None]-curve)**2, axis=2)
    nearest = squared.argmin(axis=1)
    distance = np.sqrt(squared[np.arange(len(points)), nearest])
    return distance, begin+(end-begin)*arc[nearest]/arc[-1]


def _turn_curves(entry, path, k, turn, radius):
    """Build the entering and returning parts of one continuous loop."""
    joint, tip = path[k], path[0]
    up = tip-joint
    length = np.linalg.norm(up)
    normal = np.array([-up[1], up[0]])*turn['outbound_side']/length
    tangent = joint-entry[0]
    tangent = tangent/np.linalg.norm(tangent)
    exit_point = path[min(k+11, len(path)-1)]
    # The incoming stroke crosses the descending arm before peeling away.
    # Both curves share a tangent at the apex. At the crossing each
    # continues along its own original direction.
    reach = min(radius*.65, length*.21)
    entry_arc = _curve(entry[0], entry[0]+.32*(joint-entry[0]),
                       joint-tangent*reach, joint)
    # The two paths straddle the measured center, even on curved arms.
    if tangent@normal<0:
        tangent = tangent-2*(tangent@normal)*normal
    rising = _curve(joint, joint+tangent*reach*1.25,
                    tip+normal*reach, tip)
    falling = _curve(tip, tip-normal*reach,
                     joint+(joint-exit_point)*.55, joint)
    progress = np.linspace(0,1,len(rising))
    reference = np.column_stack([np.interp(progress,np.linspace(0,1,k+1),v)
                                 for v in path[k::-1].T])
    mid = (rising+falling[::-1])/2
    correction = ((reference-mid)@normal)[:,None]*normal
    # Smooth the pixel staircase before shifting the two curves together.
    correction = cv2.GaussianBlur(correction,(1,19),0,sigmaY=3)
    correction *= np.minimum(1,np.sin(np.pi*progress)*3)[:,None]**2
    rising += correction
    falling += correction[::-1]
    tail = _curve(joint, joint+.35*(exit_point-joint),
                  path[min(k+7, len(path)-1)], exit_point)
    outward = np.vstack([entry_arc[:-1], rising])
    inward = np.vstack([falling[:-1], tail])
    return outward, inward


def _overlap(points, entry, path, k, turn, radius, start, finish):
    """Sweep through a narrow loop twice, dividing the recorded density."""
    outward, inward = _turn_curves(entry, path, k, turn, radius)
    length = np.linalg.norm(path[k]-path[0])
    peak = np.clip(turn['turn_s'], start+.025, finish-.025)
    d1, a = _visit(points, outward, start, peak)
    d2, b = _visit(points, inward, peak, finish)
    # A single sweep leaves part of the final darkness wherever both
    # footprints overlap. At the top they merge into one continuous turn.
    width = max(1., radius*np.clip(3*radius/length,.60,1.15))
    fraction = np.clip(.50 + (d2-d1)/(2*width), 0., 1.)
    # Keep faint edges in the original mask. A rounded front reaches
    # the center of each section before it reaches the outer fibers.
    a = np.minimum(peak,a+.009*np.minimum(1,d1/radius)**2)
    b = np.minimum(finish,b+.009*np.minimum(1,d2/radius)**2)
    fraction[d1>radius] = 0.
    fraction[d2>radius] = 1.
    outside = (d1>radius)&(d2>radius)
    fraction[outside] = d1[outside]<d2[outside]
    separate = (fraction>.05)&(fraction<.95)&(b-a>.005)
    initial = np.where(fraction>.05, a, b)
    return initial, np.where(separate, b, np.inf), np.where(separate, fraction, 1.)


def entering_turns(branches, ink, first, second, share):
    """Follow a small entry, rise along the shared arm, then turn back."""
    y,x=np.nonzero(ink)
    pos=np.column_stack([x,y])
    for entry,path,k,turn in branches:
        joint=path[k]
        up=path[0]-joint
        across=joint-entry[0]
        if min(np.linalg.norm(up),np.linalg.norm(across))<4:
            continue
        arm=(pos-joint)@up/(up@up)
        side=(pos-joint)@np.array([-up[1],up[0]])/np.linalg.norm(up)
        lead=(pos-entry[0])@across/(across@across)
        start=first[entry[:,1],entry[:,0]].min()
        finish=first[path[k:k+12,1],path[k:k+12,0]].max()
        if finish-start<.06:
            continue
        initial=(lead>=-.8)&(lead<=1)&(abs(y-joint[1])<=9)&(x<=joint[0])
        rise=(arm>=-.32)&(arm<1.65)&(abs(side)<10)&(x>=joint[0]-4)
        f=first[y,x]
        local=(f>=start-.035)&(f<=finish+.075)
        initial &= local
        rise &= local
        u=start+.30*(finish-start)
        v=start+.62*(finish-start)
        if turn is not None:
            distance = cv2.distanceTransform(ink.astype('uint8'),cv2.DIST_L2,5)
            radius = np.median(distance[path[:k,1],path[:k,0]])
            region = local & (initial | rise | ((arm>0)&(arm<1.8)&(abs(side)<radius*1.8)))
            coords = y[region],x[region]
            first[coords],second[coords],share[coords] = _overlap(
                pos[region],entry,path,k,turn,max(2.,radius),start,finish)
            continue
        first[y[initial],x[initial]]=start+(u-start)*np.clip(lead[initial],0,1)
        z=np.clip(arm[rise]/1.22,0,1)
        first[y[rise],x[rise]]=u+(v-u)*z
        second[y[rise],x[rise]]=v+(finish-v)*(1-z)
        share[y[rise],x[rise]]=np.clip(.53-.055*side[rise],.25,.85)
