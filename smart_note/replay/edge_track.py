"""Recover right-edge marker gaps using the visible part of its carrier."""
import cv2
import numpy as np


def recover_edge(video, led, width, start, stop):
    """Calibrate a patch on the last approach to the edge; never modify raw LED data."""
    valid = np.isfinite(led[:,1:]).all(1)
    active = (led[:,0]>=start)&(led[:,0]<=stop)
    missing = np.flatnonzero(active & ~valid)
    measured = np.flatnonzero(active & valid)
    if (len(missing)<5 or len(measured)<15 or
            led[measured[-1],1]<.94*width or stop-led[measured[-1],0]<.3):
        return led,{}
    candidates = measured[(led[measured,1]>.9*width)&(led[measured,1]<.975*width)]
    if not len(candidates):
        return led,{}
    # Start before the first edge dropout, even if the LED later reappears.
    first = next((j for j in missing if valid[j-1] and led[j-1,1]>.96*width),None)
    if first is None or not np.any(candidates<first):
        return led,{}
    anchor = candidates[candidates<first][-1]
    if led[first,0]-led[anchor,0]>.8:
        return led,{}
    output = led.copy()
    scale = width/640
    left,height,base,reach = [round(v*scale) for v in (99,63,3,50)]
    widths = [round(v*scale) for v in (47,32,22)]
    cap = cv2.VideoCapture(str(video))
    scores,errors,indices = [],[],[]
    try:
        for i,t in enumerate(led[:,0]):
            if t>stop+.10 or not cap.grab():
                break
            if i<anchor:
                continue
            ok,frame = cap.retrieve()
            if not ok or frame.shape[1]!=width:
                break
            gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            if i==anchor:
                u,v = np.rint(led[i,1:]).astype(int)
                if v<height or v+base>len(gray) or u<left:
                    return led,{}
                patch = gray[v-height:v+base,u-left:u-left+widths[0]]
                if patch.std()<12:
                    return led,{}
                continue
            best = None
            for w in widths:
                x0,x1 = max(0,u-left-reach),min(width,u-left+w+reach)
                y0,y1 = max(0,v-height-reach),min(len(gray),v+base+reach)
                if x1-x0<w or y1-y0<height+base:
                    continue
                corr = cv2.matchTemplate(gray[y0:y1,x0:x1],patch[:,:w],cv2.TM_CCOEFF_NORMED)
                _,score,_,(a,b) = cv2.minMaxLoc(corr)
                candidate = score+.003*w/scale, score, x0+a+left,y0+b+height
                if best is None or candidate>best:
                    best = candidate
            if best is None or best[1]<.83:
                break
            _,score,u,v = best
            if valid[i]:
                errors.append(float(np.linalg.norm(led[i,1:]-[u,v])))
                if errors[-1]>14*scale:
                    return led,{}
            elif u>=.94*width:
                output[i,1:] = u,v
                indices.append(i)
                scores.append(score)
    finally:
        cap.release()
    if not indices or len(errors)<3 or np.median(errors)>7*scale:
        return led,{}
    return output,dict(frames=indices,median_error_px=float(np.median(errors)),
                       min_score=float(min(scores)),source='carrier_template')
