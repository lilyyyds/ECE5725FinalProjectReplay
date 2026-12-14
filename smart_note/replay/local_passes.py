"""Use local video confirmations to disambiguate travel and connected turns."""
import cv2
import numpy as np

from .frame_evidence import contrast
from .single_pen import _visit
from .pacing import _runs


def bridge_return(track, xy, gyro, state, loop, entry, end, radius):
    """Allow a short uncertain arc only when the recorded return is continuous."""
    t = track[:,0]
    for a,b in _runs(state==-1):
        if not a or b==len(t) or state[a-1]!=1 or state[b]!=1:
            continue
        if t[a]<entry or t[b]>end+.025 or t[b]-t[a-1]>.16:
            continue
        section = slice(a-1,b+1)
        src = track[section,3]
        if np.any(src>1) or (src==0).sum()<2:
            continue
        pos = xy[section]
        if not np.isfinite(pos).all():
            continue
        move = np.diff(pos,axis=0)
        expected = gyro[a-1:b]*np.diff(t[section])[:,None]
        agreement = (move*expected).sum()/max(1e-8,np.linalg.norm(move)*np.linalg.norm(expected))
        axis = loop[-1]-loop[len(loop)//2]
        length = np.linalg.norm(axis)
        if length<radius or agreement<.6 or (pos[-1]-pos[0])@axis<.5*length**2:
            continue
        if np.min(np.linalg.norm(loop-pos[0],axis=1))>2*radius:
            continue
        state[a:b] = 1
        return [float(t[a]),float(t[b-1])]
    return None


def visible_by(video, clock, final, regions):
    """First of two stable matches to a finished patch, an upper bound only."""
    jobs = {}
    for key,(points,start,end) in regions.items():
        x,y,w,h = cv2.boundingRect(points.astype('int32'))
        pad = 7
        margin = min(22,x-pad,y-pad,final.shape[1]-x-w-pad,final.shape[0]-y-h-pad)
        if margin<2:
            continue
        x,y,w,h = x-pad,y-pad,w+2*pad,h+2*pad
        template = contrast(final)[y:y+h,x:x+w]
        if template.std()<1:
            continue
        box = np.s_[y-margin:y+h+margin,x-margin:x+w+margin]
        jobs[key] = box,template,start,end
    found,previous = {},{}
    if not jobs:
        return found
    cap = cv2.VideoCapture(str(video))
    try:
        for t in clock:
            if not jobs or not cap.grab():
                break
            active = [k for k,(_,_,a,b) in jobs.items() if a<=t<=b]
            if not active:
                if all(t>j[3] for j in jobs.values()):
                    break
                continue
            ok,frame = cap.retrieve()
            if not ok:
                break
            for k in active:
                box,template,_,_ = jobs[k]
                patch = cv2.cvtColor(frame[box],cv2.COLOR_BGR2GRAY)
                corr = cv2.matchTemplate(contrast(patch),template,cv2.TM_CCOEFF_NORMED)
                _,score,_,pos = cv2.minMaxLoc(corr)
                if score<.79:
                    previous.pop(k,None)
                    continue
                if k in previous:
                    stamp,loc = previous[k]
                    if t-stamp<.1 and np.linalg.norm(np.subtract(loc,pos))<=6:
                        found[k] = float(stamp)
                        del jobs[k]
                previous[k] = t,pos
    finally:
        cap.release()
    return found


def writing_visit(vote):
    """Separate a measured stroke from a faster, weaker reversal to a new mark."""
    a,b = vote['forward'],vote['reverse']
    if not a or not b:
        return None
    lead,back = sorted([a,b],key=lambda v:v['start_s'])
    duration = lead['end_s']-lead['start_s']
    if (not 0<=back['start_s']-lead['end_s']<.08
            or duration<1.3*(back['end_s']-back['start_s'])
            or lead['gyro']<.65 or lead['gyro']<back['gyro']+.2
            or lead['error_px']>5 or lead['cost']>=back['cost']
            or lead['video_penalty']>1):
        return None
    return lead,back


def refine(paths, votes, camera, clock, ink, times, second, track, state, radius, xy, gyro):
    """Revisit only ambiguous passes with independently visible local ink."""
    _,labels = cv2.connectedComponents(ink.astype('uint8'))
    jobs,actions = {},{}
    def component(p):
        return labels[p[0,1],p[0,0]]
    def at(p):
        return times[p[:,1],p[:,0]]
    for vote in votes:
        i = vote.get('index',-1)
        if i<0:
            continue
        if vote['kind']=='direction' and not vote['changed'] and i+1<len(paths):
            fit = writing_visit(vote)
            if fit is None:
                continue
            lead,back = fit
            stem,mark = paths[i:i+2]
            if lead is vote['reverse']:
                stem = stem[::-1]
            length = np.linalg.norm(stem[-1]-stem[0])
            if (length<2*radius or length<.85*(len(stem)-1)
                    or component(stem)==component(mark) or np.ptp(mark,axis=0).max()>length*.7
                    or np.linalg.norm(mark.mean(0)-stem[0])>1.4*length
                    or np.linalg.norm(mark.mean(0)-stem[-1])<length
                    or not 0<np.min(at(mark))-back['end_s']<.25):
                continue
            region = labels==component(stem)
            if np.isfinite(second[region]).any() or region.sum()>length*3*radius:
                continue
            key = ('stroke',i)
            jobs[key] = np.vstack([stem,mark]),lead['start_s']-.2,back['end_s']+.6
            actions[key] = stem,mark,lead,back
        if vote['kind']=='cycle_entry' and i>=1 and i+2<len(paths):
            lead,stem,loop,tail = paths[i-1:i+3]
            if (any(len(p)<2 or not np.ptp(p,axis=0).any() for p in (lead,stem,loop,tail)) or
                    np.linalg.norm(loop[0]-loop[-1])>2 or
                    len(set(map(component,[lead,stem,loop,tail])))!=1):
                continue
            start,end = vote['start_s'],vote['end_s']
            jobs['loop',i] = loop,start-.1,end+.6
            jobs['arc',i] = lead[:max(6,len(lead)*2//3)],start-.38,end+.3
            actions['loop',i] = lead,stem,loop,tail
    found = visible_by(camera[0],clock,camera[1],jobs)
    reports = []
    for key,args in actions.items():
        if key not in found:
            continue
        kind,i = key
        if kind=='stroke':
            stem,mark,lead,back = args
            start,end = lead['start_s'],lead['end_s']
            landing = float(np.min(at(mark)))
            if found[key]<end or abs(np.median(at(stem))-start)>.3:
                continue
            y,x = np.nonzero(labels==component(stem))
            vector = stem[-1]-stem[0]
            phase = ((x-stem[0,0])*vector[0]+(y-stem[0,1])*vector[1])/(vector@vector)
            times[y,x] = start+np.clip(phase,0,1)*(end-start)
            # The reversal leads to a spatially separate mark. Do not
            # deposit ink while the pen travels back across the stroke.
            flight = (track[:,0]>end)&(track[:,0]<landing-.018)
            state[flight & (state==1)] = 0
            reports.append(dict(kind='separate_mark',start_s=start,end_s=end,
                                visible_by_s=found[key],landing_s=landing))
            continue
        lead,stem,loop,tail = args
        arc = found.get(('arc',i))
        if arc is None or arc>=found[key]:
            continue
        start = float(at(lead).min())
        peak = float(at(stem).min())
        entry = float(np.percentile(at(loop),10))
        end = min(found[key],float(at(tail).max())-.03)
        if not start<peak<entry<end or end-entry<.09:
            continue
        if np.isfinite(second[labels==component(stem)]).any():
            continue
        # Follow the approach through its bend, then the stem, then the
        # cycle. Partition competing pixels by distance to the three sweeps.
        bend = np.vstack([lead,stem[0]]).astype(float)
        bend[1:-1] = cv2.GaussianBlur(bend,(1,7),1.3)[1:-1]
        y,x = np.nonzero((labels==component(stem)) & (times>=start))
        pts = np.column_stack([x,y])
        peak = max(peak,min(arc,entry-.055))
        # Fit the visible center of a bent joining stroke, suppressing
        # little skeleton branches caused by pen width.
        if np.all(np.diff(bend[:,0])>=-.2) and np.ptp(bend[:,0])>3*radius:
            weight = contrast(camera[1]).astype(float)*ink
            for point in bend[1:-1]:
                col,row = np.rint(point).astype(int)
                rows = np.arange(max(0,row-round(radius)),min(len(ink),row+round(radius)+1))
                w = weight[rows,col]**2
                if w.sum()>0:
                    point[1] = np.average(rows,weights=w)
        bridge = bridge_return(track,xy,gyro,state,loop,entry,end,radius)
        if bridge:
            end = min(end,bridge[1]-.02)
        paths_t = [(bend,start,peak),(stem,peak,entry),(loop,entry,end)]
        distances,stamps = map(np.array,zip(*[_visit(pts,*p) for p in paths_t]))
        away,_ = _visit(pts,tail,0.,1.)
        owner = distances.argmin(0)
        keep = (distances.min(0)<=2*radius)&(distances.min(0)<=away)
        # Stop the front from jumping across the inside of a tight bend.
        # Along a monotone connector signed progress orders the brush.
        direction = bend[-1]-bend[0]
        if np.linalg.norm(direction)>3*radius and np.min(np.diff(bend,axis=0)@direction)>=-radius:
            fraction = np.einsum('ij,j->i',pts-bend[0],direction)/(direction@direction)
            stamps[0] = start+(peak-start)*fraction.clip(0,1)
        # A closed curve's shared endpoint is entered before it is exited.
        times[y[keep],x[keep]] = stamps[owner,np.arange(len(x))][keep]
        reports.append(dict(kind='connected_cycle',start_s=start,end_s=end,
                            arc_visible_by_s=arc,visible_by_s=found[key],entry_s=entry,bridge_s=bridge))
    return reports
