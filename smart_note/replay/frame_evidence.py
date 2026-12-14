"""Use visible changes on paper to constrain a single pen clock."""
import cv2
import numpy as np


def contrast(gray):
    return np.minimum(cv2.subtract(cv2.blur(gray,(17,17)),gray),14)


def observe(video, clock, mask, final, start, stop):
    """Bracket ink deposition between visible paper and persistent dark ink.

    Work only on final ink pixels. Nearby non-ink paper provides a local
    exposure reference and a veto for broad moving objects and shadows.
    """
    if final is None or final.shape != mask.shape or len(clock)<5:
        raise ValueError('Missing matching final image or camera clock')
    x,y,w,h = cv2.boundingRect(mask.astype('uint8'))
    roi = np.s_[max(0,y-16):y+h+16, max(0,x-16):x+w+16]
    ink = mask[roi]
    outside = (cv2.dilate(ink.astype('uint8'),np.ones((5,5),np.uint8))==0)
    area = lambda a: cv2.boxFilter(a.astype('float32'),-1,(25,25))
    background = area(outside)
    cap = cv2.VideoCapture(str(video))
    warm = []
    indices, hidden, alignment = [], [], []
    template = (contrast(final)*mask)[y:y+h,x:x+w]
    margin = min(32,x,y,mask.shape[1]-x-w,mask.shape[0]-y-h)
    kernel = np.ones((7,7),np.uint8)
    shape = int(ink.sum())
    blank = np.full(shape,-np.inf)
    seen = np.full(shape,np.inf)
    streak = np.zeros(shape,int)
    direct = np.zeros(shape,bool)
    candidate = seen.copy()
    jump = direct.copy()
    prev_clean = direct.copy()
    previous = None
    previous_aligned = False
    try:
        for i,t in enumerate(clock):
            if t>stop+2.0:
                break
            ok, frame = cap.read()
            if not ok or frame.shape[:2]!=mask.shape:
                raise ValueError('Video does not match recording')
            image = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            gray = image[roi].astype('float32')
            if len(warm)<5:
                warm.append(gray)
                if len(warm)==5:
                    base = np.median(warm,axis=0)
                    goal = (base-final[roi])[ink]
                    valid = (goal>=9)&(background[ink]>.12)
                    threshold = np.maximum(6.,goal*.44)
                continue
            if t<start-1.5:
                continue
            search = image[y-margin:y+h+margin,x-margin:x+w+margin]
            corr = cv2.matchTemplate(contrast(search),template,cv2.TM_CCOEFF_NORMED)
            _,score,_,pos = cv2.minMaxLoc(corr)
            dx,dy = np.array(pos)-margin
            aligned = score>=.23 and (not margin or max(abs(dx),abs(dy))<margin)
            if aligned:
                gray = cv2.warpAffine(image,np.float32([[1,0,-dx],[0,1,-dy]]),
                                      image.shape[::-1],borderMode=cv2.BORDER_REPLICATE)[roi].astype('float32')
            alignment.append((dx,dy,score,int(aligned)))
            delta = base-gray
            shift = area(delta*outside)/np.maximum(.01,background)
            # Auto-exposure brightens the whole sheet as the hand enters.
            # Reject textured or dark occluders, not a uniform exposure gain.
            variance = area(delta**2*outside)/np.maximum(.01,background)-shift**2
            response = delta-shift
            change = response[ink]
            blocked = ((variance[ink]>65)|(shift[ink]>18)|(shift[ink]<-55)|
                       (change>goal+13)|(change < -10))
            # Avoid declaring a faint or slightly displaced stroke blank.
            nearby = cv2.dilate(response,kernel)[ink]
            # A moving edge also darkens pixels beside the final stroke.
            # A direct observation requires two registered views of the page.
            if previous is None:
                previous = response
            diff = response-previous
            if aligned and previous_aligned:
                motion = area((abs(diff)>10)&outside)/np.maximum(.01,background)
                blocked |= motion[ink]>.20
            clean = valid & ~blocked & (nearby<7) & (change<=np.minimum(4.,goal*.24))
            if not aligned and t>=start:
                clean[:] = False
            dark = valid & ~blocked & (change>=threshold) & aligned
            # Reappearance after occlusion supplies an upper bound only.
            begin = dark & (streak==0)
            jump[begin] = (prev_clean & previous_aligned & (diff[ink]>=6))[begin]
            candidate[begin] = t
            blank[clean] = t
            seen[clean] = np.inf
            direct[clean] = False
            streak = np.where(dark,streak+1,0)
            confirm = (streak==3)&~np.isfinite(seen)&np.isfinite(blank)
            seen[confirm] = candidate[confirm]
            direct[confirm] = jump[confirm]
            indices.append(i)
            hidden.append(np.packbits(blocked))
            prev_clean,previous,previous_aligned = clean,response,aligned
    finally:
        cap.release()
    if len(indices)<3:
        raise ValueError('Too few frames for comparison')
    return dict(frame_alignment=np.array(alignment),last_blank=blank, visible_ink=seen, direct_change=direct,
                blocked_bits=np.array(hidden), camera_index=np.array(indices))


def constrain(first, second, nib, mask, track, xy, state, evidence):
    """Apply local clock corrections without changing the order of visits."""
    t = track[:,0]
    y,x = np.nonzero(mask)
    a,b = evidence['last_blank'],evidence['visible_ink']
    direct = evidence['direct_change']
    initial = first[mask]
    visible = np.isfinite(a)&np.isfinite(b)&(b>a)
    # Discard long occlusions. Weaken broad brackets below.
    eligible = visible & (b-a<=1.5) & (initial>=a-.15)&(initial<=b+.15)
    distance = np.full(len(x),np.inf)
    best = initial.copy()
    scale = mask.shape[1]/640
    for i in np.flatnonzero((state==1)&(track[:,3]<=1)):
        near = np.flatnonzero(eligible & (a-.022<=t[i]) & (t[i]<=b+.022))
        if not len(near):
            continue
        d = np.hypot(x[near]-xy[i,0],y[near]-xy[i,1])
        update = near[d<distance[near]]
        best[update] = t[i]
        distance[near] = np.minimum(distance[near],d)
    used = distance<=13*scale
    evidence['sensor_match'] = used
    stats = dict(visible_pixels=int(visible.sum()), direct_pixels=int(direct.sum()),
                 matched_pixels=int(used.sum()), direct_matches=int((used&direct).sum()),
                 frames=len(evidence['camera_index']), adjusted_pixels=0,
                 registered_frames=int(evidence['frame_alignment'][:,3].sum()))
    if used.sum()<5 or len(nib)<3:
        return stats
    # Smooth nearby votes on the contact clock. Never snap the replay to
    # the instant a hand moved away. Keep endpoints and lift gaps fixed.
    active = (state[:-1]==1)&(state[1:]==1)
    travel = np.r_[0.,np.cumsum(np.diff(t)*active)]
    old = nib[:,0].copy()
    axis = np.interp(old,t,travel)
    ids = np.searchsorted(old,initial[used])
    target = np.clip(best[used],a[used],b[used])
    conflict = (initial[used]<a[used])|(initial[used]>b[used])
    offset = np.clip(np.interp(target,t,travel)-axis[ids],-.09,.09)
    reliability = np.minimum(.55,.20/(b[used]-a[used]))
    weights = np.where(direct[used],1.,reliability)*(1-distance[used]/(20*scale))
    weights[conflict] *= 3.
    votes = np.bincount(ids,weights*offset,minlength=len(old))
    mass = np.bincount(ids,weights,minlength=len(old))
    correction = np.zeros_like(axis)
    for i,u in enumerate(axis):
        window = np.abs(axis-u)
        local = np.maximum(0,1-window/.075)
        correction[i] = (local@votes)/(8+local@mass)
    # Keep both sides of a lift pinned so no event crosses a pause.
    for gap in np.unique(travel[:-1][~active]):
        j = np.searchsorted(axis,gap)
        correction[max(j-1,0):j+1] = 0.
    correction[0]=correction[-1]=0.
    # Bound rate changes on both sides of every event.
    limit = .60*np.diff(axis)
    pinned = correction==0
    for i,v in enumerate(limit,1):
        if not pinned[i]:
            correction[i] = np.clip(correction[i],correction[i-1]-v,correction[i-1]+v)
    correction[-1]=0.
    for i in range(len(limit)-1,-1,-1):
        if not pinned[i]:
            correction[i] = np.clip(correction[i],correction[i+1]-limit[i],correction[i+1]+limit[i])
    new = np.interp(axis+correction,travel,t)
    new[correction==0] = old[correction==0]
    if np.any(np.diff(new)<=0):
        raise ValueError('Unordered contact clock')
    for layer in (first,second):
        hit = np.isfinite(layer)
        layer[hit] = np.interp(layer[hit],old,new)
    nib[:,0] = new
    shift = abs(first[mask]-initial)
    def outside(times):
        return int((used&((times<a)|(times>b))).sum())
    stats.update(adjusted_pixels=int((shift>.001).sum()), max_change_ms=float(shift.max()*1000),
                 outside_before=outside(initial),outside_after=outside(first[mask]))
    return stats
