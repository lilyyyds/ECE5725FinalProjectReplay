"""Register existing page marks before looking for additional dark strokes."""
import cv2
import numpy as np


def local_darkness(gray):
    # Local paper brightness is less sensitive to lighting than raw intensity.
    gray = cv2.GaussianBlur(gray,(3,3),.75)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((19,19),np.uint8))
    return cv2.subtract(background,gray)


def ink_contrast(gray):
    contrast = local_darkness(gray)
    _,labels,stats,_ = cv2.connectedComponentsWithStats((contrast>=14).astype(np.uint8))
    keep = stats[:,cv2.CC_STAT_AREA]>=8
    keep[0] = False
    contrast[~keep[labels]] = 0
    return contrast


def register_page(before, after):
    """Fit a small translation, rotation and scale change using old ink patches."""
    h,w = before.shape
    old,new = ink_contrast(before),ink_contrast(after)
    identity = np.eye(2,3,dtype=np.float64)
    # Stationary borders can outvote the actual writing when the sheet moves.
    interior = np.zeros_like(old)
    my,mx = max(1,h//20),max(1,w//20)
    interior[my:-my,mx:-mx] = 1
    features = (old>=15).astype(np.uint8)*interior
    corners = cv2.goodFeaturesToTrack(old,100,.025,8,mask=features)
    reach = max(28,round(max(w,h)*.11))
    pairs = []
    if corners is not None:
        for x,y in corners.reshape(-1,2).astype(int):
            left,top = max(0,x-12),max(0,y-12)
            right,bottom = min(w,x+13),min(h,y+13)
            template = old[top:bottom,left:right]
            if template.std()<6:
                continue
            x0,y0 = max(0,left-reach),max(0,top-reach)
            region = new[y0:bottom+reach,x0:right+reach]
            matches = cv2.matchTemplate(region,template,cv2.TM_CCOEFF_NORMED)
            _,score,_,(u,v) = cv2.minMaxLoc(matches)
            if score >= .68:
                pairs.append(((x,y),(x+u+x0-left,y+v+y0-top)))
    candidate = identity.copy()
    if pairs:
        src,dst = np.asarray(pairs,np.float32).transpose(1,0,2).copy()
        candidate[:,2] = np.median(dst-src,axis=0)
        if len(pairs)>=3:
            fit,inliers = cv2.estimateAffinePartial2D(src,dst,ransacReprojThreshold=2.)
            if (fit is not None and inliers.sum()>=max(3,len(pairs)*.55)
                    and .86<=np.linalg.norm(fit[0,:2])<=1.15 and abs(fit[0,1])<.09
                    and fit[0,0]>0 and (abs(fit[0,0]-1)<=.05 or
                    (inliers.sum()>=6 and np.ptp(src[inliers.ravel()>0],axis=0).max()>=min(h,w)*.2))):
                candidate = fit
    # Score only the original marks. Additional letters should not pull the fit.
    _,labels,stats,_ = cv2.connectedComponentsWithStats((old>=20).astype(np.uint8))
    anchors = stats[:,cv2.CC_STAT_AREA]>=12
    anchors[0] = False
    y,x = np.nonzero(anchors[labels] & (interior>0))
    def overlap(matrix):
        if not len(x):
            return 1.
        u,v = [np.rint(a*x+b*y+c).astype(int) for a,b,c in matrix]
        valid = (u>=0)&(u<w)&(v>=0)&(v<h)
        return float(np.count_nonzero(new[v[valid],u[valid]]>=12)/len(x))
    initial = overlap(identity)
    score = overlap(candidate)
    if score <= initial+.01:
        candidate,score = identity,initial
    stats = dict(method='registered_ink_v3',matches=len(pairs),original_ink_pixels=len(x),
                 overlap_before=initial,overlap_after=score,transform=candidate.tolist())
    aligned = cv2.warpAffine(before,candidate,(w,h),borderMode=cv2.BORDER_REPLICATE)
    return aligned,stats


def recover_strokes(before, after, strong, registered):
    """Grow faint ink around reliable cores while vetoing existing marks."""
    old,new = local_darkness(before),local_darkness(after)
    radius = 3 if registered else 1
    nearby = cv2.dilate(old,np.ones((2*radius+1,)*2,np.uint8))
    # Raise the weak threshold on noisy paper. A faint edge alone cannot seed a mark.
    low = max(6,int(np.median(new))*3)
    support = (new>=low) & (nearby<max(8,low)) & (new.astype(int)-old>=4)
    # Blur may spread dark strokes onto unchanged background pixels.
    raw = cv2.subtract(cv2.GaussianBlur(after,(0,0),7),after)
    weak = support & (raw>=4)
    candidates = weak | strong
    _,labels,stats,_ = cv2.connectedComponentsWithStats(candidates.astype(np.uint8))
    seeds = np.bincount(labels[strong | (weak & (new>=max(11,low+4)))],minlength=len(stats))
    area = stats[:,cv2.CC_STAT_AREA]
    keep = (area>=5) & (seeds>=5)
    # Reject weak fragments of other writing clipped at the image boundary.
    x,y,w,h = stats[:,:4].T
    border = (x==0)|(y==0)|(x+w==after.shape[1])|(y+h==after.shape[0])
    keep[border & (area<80) & (seeds<area*.6)] = False
    # Group broken segments of the same page edge before testing their span.
    height,width = after.shape
    for vertical in (True,False):
        edge,span,length,total = (x,w,h,height) if vertical else (y,h,w,width)
        extent = width if vertical else height
        for margin in (edge+span<=extent*.06,edge>=extent*.94):
            indices = margin & keep
            if length[indices].sum() >= total*.25:
                keep[indices] = False
    # A short strip along a dark page boundary can survive the span check.
    # Only suppress isolated margin fragments far from the main writing.
    if keep[1:].any():
        biggest = 1+np.argmax(area[1:]*keep[1:])
        interior = (x[biggest]>width*.15 and x[biggest]+w[biggest]<width*.85)
        if interior:
            keep[((x+w<=width*.04)|(x>=width*.96)) & (h>2*w) & (area<.25*area[biggest])] = False
    keep[0] = False
    core = keep[labels]
    # On faint pages recover low-contrast edges only if connected to a core.
    # Keep the stricter version for OCR so adjacent letters do not merge.
    if core.any() and np.percentile(new[core],95)<40:
        background = cv2.morphologyEx(after,cv2.MORPH_CLOSE,np.ones((19,19),np.uint8))
        support &= cv2.subtract(background,after)>=4
        count,parts = cv2.connectedComponents((support|core).astype('uint8'))
        accepted = np.bincount(parts[core],minlength=count)>0
        return core,accepted[parts]
    return core,core
