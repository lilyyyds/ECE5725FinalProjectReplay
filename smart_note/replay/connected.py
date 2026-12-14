"""Local contact evidence and layered timing for joined handwriting."""
import cv2
import numpy as np

from .pacing import _runs


def bridge_contact(track, xy, gyro, state, ink):
    """Bridge a brief apparent lift only for a corroborated turn on the same mark."""
    ink = np.asarray(ink,bool)
    _, labels = cv2.connectedComponents(ink.astype('uint8'))
    distance = cv2.distanceTransform((~ink).astype('uint8'),cv2.DIST_L2,5)
    scale = ink.shape[1]/640.
    repairs = []
    for a,b in _runs(state==0):
        if not a or b>=len(track) or state[a-1]!=1 or state[b]!=1:
            continue
        t = track[a-1:b+1,0]
        points = xy[a-1:b+1]
        if t[-1]-t[0]>.24 or len(t)<5 or np.any(track[a-1:b+1,3]>=2):
            continue
        x,y = np.rint(points).astype(int).T
        if x.min()<0 or y.min()<0 or x.max()>=ink.shape[1] or y.max()>=ink.shape[0]:
            continue
        ids = np.unique(labels[y,x])
        if (ids>0).sum()!=1 or distance[y,x].max()>11*scale:
            continue
        v = np.diff(points,axis=0)
        pred = gyro[a-1:b]*np.diff(t)[:,None]
        energy = np.linalg.norm(v,axis=1).sum()
        agree = (v*pred).sum()/max(1.e-8,np.linalg.norm(v)*np.linalg.norm(pred))
        reverse = energy-np.linalg.norm(points[-1]-points[0])
        if agree>.52 and reverse>10*scale and energy>24*scale:
            state[a:b] = 1
            repairs.append(dict(start_s=float(t[1]),end_s=float(t[-2]),agreement=float(agree)))
    return repairs


def _stems(ink,h):
    opened = cv2.morphologyEx(ink.astype('uint8'),cv2.MORPH_OPEN,
                              np.ones((max(3,int(.4*h)|1),1),np.uint8))
    return cv2.connectedComponentsWithStats(opened)[2][1:].astype(float)


def _turn(t,xy,gyro,x,y,h,invert=False):
    """Find a vertical reversal with measured travel on both sides."""
    sign = -1 if invert else 1
    near = (abs(xy[:,0]-x)<.2*h)&(abs(xy[:,1]-y)<.36*h)
    for a,b in _runs(near):
        k = a+int(np.argmax(sign*xy[a:b,1]))
        left = np.searchsorted(t,t[k]-(.12 if invert else .18))
        right = np.searchsorted(t,t[k]+(.10 if invert else .14))
        if left>=k or right<=k+1 or not np.isfinite(xy[left:right]).all():
            continue
        rise = sign*(xy[k,1]-xy[left,1])
        fall = sign*(xy[k,1]-xy[right-1,1])
        if (rise>.32*h and fall>.20*h and sign*gyro[left:k,1].mean()>25
                and sign*gyro[k:right,1].mean() < -25):
            return k
    return None


def shape_passes(times, ink, track, xy, gyro, state, ocr):
    """Use a recognized line to propose regions, then require ink and sensor evidence."""
    second = np.full_like(times,np.inf)
    share = np.ones(ink.shape,np.float32)
    events = []
    text = (ocr or {}).get('text','').strip()
    if not text.isascii() or not text.isalpha() or (ocr.get('score') or 0)<.82 or len(text)<2:
        return second,share,events
    left,top,width,height = cv2.boundingRect(ink.astype('uint8'))
    pitch = width/len(text)
    if pitch<12 or height<24:
        return second,share,events
    t = track[:,0]
    start,end = times[ink].min(),times[ink].max()
    stems = _stems(ink,height)
    if not len(stems):
        return second,share,events
    yy,xx = np.nonzero(ink)
    first = times[yy,xx].copy()
    original = first.copy()
    later = second[yy,xx]
    weight = share[yy,xx]
    used = set()
    for index,letter in enumerate(text):
        if letter not in 'ply':
            continue
        expected = left+pitch*(index+(.19 if letter=='p' else .52))
        for j in np.argsort(abs(stems[:,0]+stems[:,2]/2-expected)):
            x0,y0,w,h = stems[j,:4]
            x = x0+(w-1)/2
            if j in used or abs(x-expected)>.59*pitch or h<height*.54:
                continue
            if letter=='p' and (y0+h<top+.82*height or w<3):
                continue
            if letter=='l' and (y0>top+.21*height or w<3):
                continue
            if letter=='y' and (index!=len(text)-1 or x<left+width-.95*pitch):
                continue
            k = _turn(t,xy,gyro,x,y0 if letter=='l' else y0+h,h,letter=='l')
            if k is None:
                continue
            turn = t[k]
            if not start<turn<end:
                continue
            if letter=='p':
                # The stem comes down, doubles back, arcs outward, then exits.
                before = (t>turn-.25)&(t<turn)&(abs(xy[:,0]-x)<.32*h)
                after = (t>turn+.07)&(t<turn+.28)
                if not before.any() or not after.any():
                    continue
                begin = t[np.flatnonzero(before)[np.argmin(xy[before,1])]]
                tip = np.flatnonzero(after)[np.argmax(xy[after,0])]
                reach = xy[tip,0]-x
                if not .18*pitch<reach<.72*pitch or turn-begin<.08:
                    continue
                back = (t>t[tip])&(t<t[tip]+.20)
                if not back.any():
                    continue
                bend = np.flatnonzero(back)[np.argmax(xy[back,1])]
                if xy[tip,0]-xy[bend,0]<.06*pitch or xy[bend,1]-xy[tip,1]<.08*h:
                    continue
                finish = min(end,t[bend]+.11)
                if np.any(state[(t>=begin)&(t<=finish)]!=1):
                    continue
                if not np.any((xx>x+w*.65)&(xx<x+reach)&(abs(yy-y0)<h*.4)):
                    continue
                depth = np.clip((yy-y0)/h,0,1)
                stem = (abs(xx-x)<=w*.65)&(yy>=y0-2)&(yy<y0+h+2)
                # Ease into the stem from the preceding connector.
                # Do not overwrite the preceding loop with an earlier connector.
                lead = (xx>=x-.32*pitch)&(xx<x-w*.65)&(abs(yy-y0)<.40*h)
                if lead.any():
                    u0 = min(begin-.04,max(begin-.14,float(np.median(original[lead]))-.04))
                    first[lead] = np.interp(xx[lead],[x-.32*pitch,x-w*.65],[u0,begin])
                edge = np.clip(abs(xx-x)/w,0,.65)
                first[stem] = begin+(turn-begin)*np.minimum(1,depth[stem]+.08*edge[stem]**2)
                rise = turn+(t[tip]-turn)*.69
                double = stem & (depth>.20)
                later[double] = turn+(rise-turn)*(1-depth[double])/.8
                weight[double] = np.clip(.68-.54*(xx[double]-x)/w,.30,.94)
                # A compressed bowl may have no white hole. Follow its two
                # sides in sequence, preserving the photographed ink support.
                bowl = (xx>x+w*.65)&(xx<=x+reach+3)&(yy>=y0-.12*h)&(yy<y0+.52*h)
                u = np.clip((xx-x-w*.65)/max(1.,reach-w*.65),0,1)
                center = np.interp(u,[0,.7,1],[y0+.29*h,y0+.21*h,y0+.20*h])
                side = yy-center
                # Turn continuously around the outer edge instead of slicing
                # the right edge of a flattened loop off in one video frame.
                angular = np.arctan2(abs(side)/(.14*h),2*u-1)/np.pi
                phase = .6*angular+.4*(1-u)
                upper = rise+(t[tip]-rise)*(1-phase)
                lower = t[tip]+(t[bend]-t[tip])*phase
                first[bowl] = np.where(side[bowl]<1,upper[bowl],lower[bowl])
                second_side = bowl & (side>=-3)&(side<1)
                later[second_side] = lower[second_side]
                weight[second_side] = .62
                exit_path = (xx>x+reach+3)&(xx<x+.79*pitch)&(abs(yy-y0)<h*.42)
                first[exit_path] = np.interp(xx[exit_path],[x+reach+3,x+.79*pitch],[t[bend],finish])
                follow = (xx>=x+.79*pitch)&(xx<x+pitch)&(first<finish+.10)
                first[follow] = np.maximum(first[follow],finish)
                label = 'Stem and return'
            elif letter=='l':
                # A connector reaches the ascender before coming back down.
                before = (t>turn-.23)&(t<turn)&(xy[:,0]<x-3)
                after = (t>turn)&(t<turn+.20)
                if not before.any() or not after.any():
                    continue
                a = np.flatnonzero(before)[np.argmax(xy[before,1])]
                b = np.flatnonzero(after)[np.argmax(xy[after,1])]
                begin,finish = t[a],t[b]
                low = xy[a,0]
                if not .3*pitch<x-low<1.6*pitch or np.any(state[a:b+1]!=1) or not begin<turn<finish:
                    continue
                # The entry starts at the bottom of the curve, not at an
                # arbitrary x cut through the previous loop or upper arm.
                low = max(low, x-1.03*pitch)
                region = (xx>=low)&(xx<=x+1.1*w)&(yy>=y0-3)&(yy<y0+1.3*h)
                # Exclude the upper arm of a preceding loop even if its
                # bounding box overlaps this connector horizontally.
                region &= (yy>=y0+h*.80-(xx-low)*1.15) | (xx>=x-1.3*w)
                # Use the observed joining point, not an isolated upper endpoint.
                if events and events[-1]['label']=='Joined ascender' and events[-1]['index']==index-1:
                    low = max(low,events[-1]['stem_x']+w*.95)
                    begin = max(begin,events[-1]['end_s'])
                    region &= xx>=low
                if low>=x or begin>=turn:
                    continue
                across = np.clip((xx-low)/(x-low),0,1)
                depth = np.clip((yy-y0)/h,0,1)
                # Drive the turn along the long axis even at a nearly vertical
                # tip. Returning pixels below the turn are assigned separately.
                along = .46*across+.54*(1-depth)
                shaft = abs(xx-x)<=1.1*w
                blend = np.clip(1-abs(xx-x)/(1.1*w),0,1)
                along = along*(1-blend)+(1-.60*depth)*blend
                first[region] = begin+(turn-begin)*along[region]
                down = region & shaft
                returning = turn+(finish-turn)*depth
                both = down & (depth<np.clip(.44-.29*(xx-x)/w,.25,.64))
                later[both] = returning[both]
                weight[both] = np.clip(.58-.42*(xx[both]-x)/w,.3,.9)
                first[down&~both] = returning[down&~both]
                following = (xx>x+1.1*w)&(xx<x+.34*pitch)&(first<finish+.05)
                first[following] = np.maximum(first[following],finish+.002*(xx[following]-x-.86*w))
                label = 'Joined ascender'
            else:
                # Ease the rising entry and bend into the descender on the
                # sensor clock instead of revealing a whole connector at once.
                prior = (t>=turn-.48)&(t<turn-.065)&(abs(xy[:,0]-x)<.7*h)
                if not prior.any():
                    continue
                peak = np.flatnonzero(prior)[np.argmin(xy[prior,1])]
                lead = (t>=t[peak]-.19)&(t<t[peak])&(xy[:,0]<x-4)
                if not lead.any():
                    continue
                a = np.flatnonzero(lead)[np.argmax(xy[lead,1])]
                if xy[a,1]-xy[peak,1]<.12*h or xy[peak,0]-xy[a,0]<.19*h:
                    continue
                begin,finish = t[a],turn
                low = xy[a,0]
                cut = x-.99*pitch
                if events and events[-1]['label']=='Stem and return':
                    cut = events[-1]['stem_x']+.79*pitch
                region = (xx>=low)&(first<turn)&(xx<x+.22*h)
                if region.sum()<20 or np.any(track[a:k+1,3]==3):
                    continue
                entry = (xx>=cut)&(xx<low)&(first<turn)
                if entry.any():
                    t0 = min(first[entry].min(),begin-.035)
                    key = first[entry]+.003*(xx[entry]-cut)
                    if events and events[-1]['label']=='Stem and return':
                        key = yy[entry]+.55*xx[entry]
                    fraction = np.searchsorted(np.sort(key),key)/len(key)
                    first[entry] = t0+(begin-t0)*fraction
                # The entry can already be partially covered by the prior
                # letter. Keep its first visible motion left to right.
                early = first[region]<t[peak]
                order = first[region]+.00015*(yy[region]-y0)
                if early.any():
                    order[early] = begin+.001*(xx[region][early]-low)
                ranks = np.searchsorted(np.sort(order),order)/len(order)
                bend = np.clip((t[peak]-begin)/(turn-begin),.22,.55)
                first[region] = begin+(turn-begin)*np.interp(ranks,[0,.45,1],[0,bend,1])
                label = 'Rising turn'
            used.add(j)
            events.append(dict(label=label,index=index,start_s=float(begin),end_s=float(finish),
                               reversal_s=float(turn),stem_x=float(x)))
            break
    # Respect all remaining lift and missing-data intervals.
    for a,b in _runs(state!=1):
        if a and b<len(state):
            for arr in (first,later):
                arr[(arr>t[a-1])&(arr<t[b])] = t[b]
    first = np.clip(first,start,end)
    valid = (later>first+.012)&(later<=end)
    second[yy[valid],xx[valid]] = later[valid]
    share[yy[valid],xx[valid]] = weight[valid]
    times[yy,xx] = first
    return second,share,events
