"""Shared gyro interpolation and unordered ink registration."""
import cv2
import numpy as np


def interp(times,t,y):
    return np.column_stack([np.interp(times,t,col) for col in y.T])


def integral(t,X):
    return np.vstack([np.zeros(X.shape[1]),np.cumsum((X[1:]+X[:-1])*.5*np.diff(t)[:,None],axis=0)])


def dataset(led,imu,shift):
    t=imu[:,0]
    features=imu[:,1:10]
    signals=integral(t,features)
    samples=interp(led[:,0]+shift,t,signals)
    dt=np.diff(led[:,0])
    X=np.diff(samples,axis=0)/dt[:,None]
    Y=np.diff(led[:,1:],axis=0)/dt[:,None]
    ok=np.isfinite(Y).all(axis=1)&(dt<.085)
    return X,Y,ok


def fit(X,Y):
    scale=X.std(axis=0).clip(1e-6)
    a=X/scale
    gram=np.einsum('ni,nj->ij',a,a)
    w=np.linalg.solve(gram+np.eye(a.shape[1])*len(a)*.05,np.einsum('ni,nj->ij',a,Y))
    return w/scale[:,None]


def velocity(X,w):
    return np.einsum('ij,jk->ik',X,w)


def calibrate(others,cols=slice(3,6)):
    """Fit a 3D-to-2D velocity map and an offline time shift on supplied takes."""
    scores=[]
    for ms in range(-150,151,5):
        lag=ms*.001
        train=[dataset(*pair,lag) for pair in others]
        X=np.concatenate([x[ok,cols] for x,y,ok in train])
        Y=np.concatenate([y[ok] for x,y,ok in train])
        if len(X)<12:
            raise ValueError('Insufficient calibration intervals')
        w=fit(X,Y)
        scores.append((np.mean((velocity(X,w)-Y)**2),lag,w))
    _,lag,w=min(scores,key=lambda row:row[0])
    return lag,w


def reconstruct(led,imu,model):
    """Constrain the integrated gyro path to actual LED endpoints, never extrapolate."""
    lag,w=model
    t=imu[:,0]-lag
    points=integral(t,velocity(imu[:,4:7],w))
    rows=[]
    prev=None
    for i,(stamp,x,y) in enumerate(led):
        if not np.isfinite([x,y]).all():
            continue
        if not t[0]<=stamp<=t[-1]:
            raise ValueError('IMU does not span the selected LED pass')
        if prev is not None:
            a=led[prev,0]
            grid=t[(t>a)&(t<stamp)]
            if stamp-a<=.15 and np.diff(np.r_[a,grid,stamp]).max()<=.05:
                ends=interp(np.array([a,stamp]),t,points)
                residual=np.array([x,y])-led[prev,1:]-(ends[1]-ends[0])
                middle=led[prev,1:]+points[(t>a)&(t<stamp)]-ends[0]
                middle+=((grid-a)/(stamp-a))[:,None]*residual
                for moment,xy in zip(grid,middle):
                    rows.append([moment,*xy,2 if i-prev>1 else 1])
            else:
                rows.append([stamp,np.nan,np.nan,3])
        rows.append([stamp,x,y,0])
        prev=i
    return np.asarray(rows)


def align(track,skeleton):
    """Register unordered point sets. No character labels, paths or timing enter the fit."""
    xy=track[np.isfinite(track[:,1]),1:3]
    sy,sx=np.nonzero(skeleton)
    cloud=np.column_stack([sx,sy]).astype(np.float32)
    if len(xy)<8 or len(cloud)<8 or np.min(np.ptp(xy,axis=0))<5:
        raise ValueError('Need a non-degenerate two-dimensional trace')
    x0=(xy.min(0)+xy.max(0))/2
    y0=(cloud.min(0)+cloud.max(0))/2
    scale=np.ptp(cloud,axis=0)/np.ptp(xy,axis=0)
    def matrix(a):
        kx,ky,shear,tilt,dx,dy=a
        A=np.array([[kx*scale[0],shear],[tilt,ky*scale[1]]])
        return np.column_stack([A,y0+[dx,dy]-A.dot(x0)])
    def loss(a):
        if not (.75<=a[0]<=1.25 and .7<=a[1]<=1.35 and max(abs(a[2:4]))<.33):
            return np.inf
        q=cv2.transform(xy.astype(np.float32)[None],matrix(a))[0]
        dist=cv2.batchDistance(q,cloud,cv2.CV_32F,normType=cv2.NORM_L2,K=1)[0]
        rev=cv2.batchDistance(cloud,q,cv2.CV_32F,normType=cv2.NORM_L2,K=1)[0]
        return np.minimum(dist,25).mean()+np.minimum(rev,25).mean()
    best=(np.inf,None)
    for slope in (0.,-.10,.10):
        a=np.array([1.,1.,0.,slope,0.,0.])
        score=loss(a)
        for fraction in (1.,.5,.25,.125):
            for _ in range(4):
                changed=False
                for j,step in enumerate([.06,.10,.08,.04,6.,5.]):
                    origin=a.copy()
                    for sign in [-1,1]:
                        candidate=origin.copy()
                        candidate[j]+=step*fraction*sign
                        value=loss(candidate)
                        if value<score:
                            a,score,changed=candidate,value,True
                if not changed:
                    break
        if score<best[0]:
            best=score,a
    return matrix(best[1])


def project(track,transform):
    return cv2.transform(track[None,:,1:3].copy(),transform)[0]


def transfer(track,transform,mask):
    """Timestamp ink by nearest passage in 2D. Preserve turns and backtracking."""
    xy=project(track,transform)
    y,x=np.nonzero(mask)
    pixels=np.column_stack([x,y]).astype(float)
    dist=np.full(len(x),np.inf)
    time=np.full(len(x),np.inf)
    for i in range(1,len(track)):
        if not np.isfinite(xy[i-1:i+1]).all():
            continue
        start=xy[i-1]
        v=xy[i]-start
        diff=pixels-start
        fraction=np.clip((diff[:,0]*v[0]+diff[:,1]*v[1])/max(v.dot(v),1e-10),0,1)
        error=np.hypot(diff[:,0]-v[0]*fraction,diff[:,1]-v[1]*fraction)
        closer=error<dist-.35
        dist[closer]=error[closer]
        time[closer]=track[i-1,0]+(track[i,0]-track[i-1,0])*fraction[closer]
    times=np.full(mask.shape,np.inf)
    distances=np.full(mask.shape,np.inf)
    times[y,x]=time
    distances[y,x]=dist
    return times,distances

