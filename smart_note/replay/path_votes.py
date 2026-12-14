"""Rank competing passes in camera coordinates, independent of transcription."""
import numpy as np


def _sample(path, count=13):
    arc = np.r_[0.,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
    return path[np.searchsorted(arc,np.linspace(0,arc[-1],count))],arc[-1]


def _score(points, raw, motion, sources, bounds):
    """Fit a directed curve to an uninterrupted segment of the sensor trace."""
    clock,xy,gyro,valid = motion
    p,length = _sample(points)
    if length<10:
        return None
    x,y = p.T
    center = np.median(raw[y,x])
    usable = valid & (sources<=1) & (abs(clock-center)<.62)
    start = np.flatnonzero(usable & (np.linalg.norm(xy-p[0],axis=1)<18))
    end = np.flatnonzero(usable & (np.linalg.norm(xy-p[-1],axis=1)<18))
    if not len(start) or not len(end):
        return None
    i,j = np.meshgrid(start,end)
    gaps = np.cumsum(~usable)
    measured = np.cumsum(sources==0)
    travel = np.r_[0.,np.nan_to_num(np.linalg.norm(np.diff(xy,axis=0),axis=1)).cumsum()]
    ratio = (travel[j]-travel[i])/length
    keep = ((gaps[j]==gaps[i]) & (measured[j]-measured[i]+(sources[i]==0)>=2)
            & (clock[j]-clock[i]>=.035)&(ratio>.52)&(ratio<1.65))
    i,j = i[keep],j[keep]
    if not len(i):
        return None
    at = travel[i,None]+(travel[j]-travel[i])[:,None]*np.linspace(0,1,len(p))
    ids = np.searchsorted(travel,at).clip(i[:,None],j[:,None])
    delta = np.diff(p,axis=0).astype(float)
    integral = np.vstack([np.zeros(2),np.cumsum(gyro[:-1]*np.diff(clock)[:,None],axis=0)])
    g = np.diff(integral[ids],axis=1)
    agreement = (g*delta).sum((1,2))/np.maximum(1,np.linalg.norm(g,axis=(1,2))*np.linalg.norm(delta))
    led = np.linalg.norm(xy[ids]-p,axis=2).mean(axis=1)
    a,b,direct = bounds[:,y,x]
    known = np.isfinite(a)&np.isfinite(b)&(b>a)
    outside = np.maximum(0,np.maximum(a-clock[ids],clock[ids]-b))
    # A direct signed change carries more weight than a delayed reveal.
    confidence = np.where(direct==1,1.5,np.clip(.45/np.maximum(.01,b-a),.3,1))
    video = np.where(known,confidence*np.minimum(outside,.2),0).mean(axis=1)
    cost = led + 5*(1-agreement) + 65*video + 7*abs(clock[ids[:,len(p)//2]]-center)
    k = np.argmin(cost)
    return dict(cost=float(cost[k]),gyro=float(agreement[k]),error_px=float(led[k]),
                video_samples=int(known.sum()),video_penalty=float(video[k]*65),
                start_s=float(clock[i[k]]),end_s=float(clock[j[k]]))


def choose(paths, raw, motion, sources, ink, evidence, decisions):
    bounds = np.full((3,*ink.shape),np.nan)
    bounds[:,ink] = evidence['last_blank'],evidence['visible_ink'],evidence['direct_change']
    def score(p):
        return _score(p,raw,motion,sources,bounds)

    def strong(hit):
        return (hit and hit['video_samples']>=3 and hit['gyro']>.30
                and hit['error_px']<10 and hit['video_penalty']<4)

    # Never tear apart an entry or an exit attached to a neighboring stroke.
    def joined(a,b):
        return np.linalg.norm(a[-1]-b[0])<6

    fits = []
    for i,p in enumerate(paths):
        forward,reverse = score(p),score(p[::-1])
        locked = ((i and joined(paths[i-1],p)) or
                  (i+1<len(paths) and joined(p,paths[i+1])))
        flip = bool(strong(reverse) and (not locked or np.array_equal(p[0],p[-1]))
                    and reverse['cost']+4 < (forward['cost'] if forward else 17))
        decisions.append(dict(index=i,kind='direction',forward=forward,reverse=reverse,changed=flip))
        if flip:
            paths[i]=p[::-1]
        fits.append(reverse if flip else forward)
    for i in range(len(paths)-1):
        a,b = fits[i:i+2]
        if not strong(a) or not strong(b):
            continue
        if (joined(paths[i],paths[i+1]) or (i and joined(paths[i-1],paths[i]))
                or (i+2<len(paths) and joined(paths[i+1],paths[i+2]))):
            continue
        swap = b['end_s']+.025<a['start_s']
        decisions.append(dict(kind='order',index=i,changed=bool(swap)))
        if swap:
            paths[i:i+2]=paths[i:i+2][::-1]
            fits[i:i+2]=[b,a]

    # Compare both directions around a short, unresolved return.
    turns = {}
    for i,(p,q) in enumerate(zip(paths,paths[1:])):
        if not (5<=len(p)<16 and len(q)>3*len(p) and p[-1,0]>p[0,0]+4):
            continue
        k = int(np.argmin(np.linalg.norm(q-p[-1],axis=1)))
        if not (5<k<len(q)//2 and np.linalg.norm(q[k]-p[-1])<=2 and q[0,1]+6<q[k,1]):
            continue
        end = min(len(q),2*k+4)
        arc = np.vstack([p,q[k::-1],q[1:end]])
        out = score(arc)
        back = score(arc[::-1])
        use = bool(strong(out) and out['cost']+2<(back['cost'] if back else 18))
        decision = dict(kind='return',index=i,forward=out,reverse=back,changed=use)
        decisions.append(decision)
        if use:
            clock,xy,_,_ = motion
            window = (clock>=out['start_s'])&(clock<=out['end_s'])
            axis = (q[0]-q[k]).astype(float)
            axis /= np.linalg.norm(axis)
            normal = np.array([-axis[1],axis[0]])
            depth = (xy-q[k])@axis
            lateral = (xy-q[k])@normal
            peak = np.argmax(np.where(window,depth,-np.inf))
            band = window & (depth>0) & (depth<depth[peak]*.85)
            early,late = band&(clock<clock[peak]),band&(clock>clock[peak])
            if min(early.sum(),late.sum())<2:
                decision['changed'] = False
                continue
            separation = np.median(lateral[early])-np.median(lateral[late])
            # When separation is smaller than the fit error, the marker
            # cannot resolve lanes. Continue the incoming tangent across
            # the junction before turning back on the opposite side.
            resolved = abs(separation)>out['error_px']
            incoming = (p[-1]-p[0])@normal
            side = separation if resolved else incoming
            decision.update(turn_s=float(clock[peak]),separation_px=float(separation),
                            outbound_side=float(np.sign(side)),
                            side_source='motion' if resolved else 'entry_tangent')
            turns[id(p)] = decision
    return turns
