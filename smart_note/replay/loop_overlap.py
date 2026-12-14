"""Separate the two ink deposits where a loop returns along its approach."""
import cv2
import numpy as np

from .paper import ink_density
from .single_pen import _curve, _visit


def _motion(track, xy, gyro, state, origin, axis, length, radius, start, turn, end):
    """Require two opposing traversals in order, including real LED fixes."""
    time = track[:,0]
    along = np.einsum('ij,j->i',xy-origin,axis)
    side = np.abs(np.einsum('ij,j->i',xy-origin,[-axis[1],axis[0]]))
    near = ((side<3*radius)&(along>-2*radius)&(along<length+3*radius)
            &(track[:,3]<=1)&(state!=0))
    for a,b,sign in [(start-.08,turn,1),(turn,end+.08,-1)]:
        ids = np.flatnonzero(near & (time>=a) & (time<=b))
        if len(ids)<3:
            return False
        advance = np.diff(along[ids])*sign
        speed = np.einsum('ij,j->i',gyro[ids[:-1]],axis)*sign
        supported = (advance>0)&(speed>0)&(np.diff(ids)==1)
        # An uncertain interval may support direction but cannot create
        # contact. Require measured motion contiguous with a writing sample.
        if not np.any((state[ids]==1)&(track[ids,3]==0)):
            return False
        if advance[supported].sum()<.48*length or advance.sum()<.32*length:
            return False
    return True


def split_overlaps(paths, image, ink, first, second, share, track, xy, gyro, state, radius):
    """Find an interior fork, a closed cycle and an exit back at the fork.

    Darkness alone cannot distinguish pressure from repeated writing.
    Compare the shared corridor with the lighter approach, then require
    motion in both directions. Never paint outside the recorded mask.
    """
    reports = []
    density = None
    for stem,loop,tail in zip(paths,paths[1:],paths[2:]):
        if len(loop)<12 or len(stem)<8 or len(tail)<3:
            continue
        if np.linalg.norm(loop[-1]-loop[0])>2 or np.linalg.norm(loop[0]-stem[-1])>radius:
            continue
        k = int(np.argmin(np.linalg.norm(stem-tail[0],axis=1)))
        if k<3 or np.linalg.norm(stem[k]-tail[0])>radius*.8:
            continue
        origin = stem[k].astype(float)
        vector = stem[-1]-origin
        length = np.linalg.norm(vector)
        if length<1.4*radius or length<.78*np.linalg.norm(np.diff(stem[k:],axis=0),axis=1).sum():
            continue
        axis = vector/length
        if density is None:
            density = ink_density(image,ink)
            _,labels = cv2.connectedComponents(ink.astype('uint8'))
        def sample(layer,p):
            return layer[p[:,1],p[:,0]]
        approach = np.median(sample(density,stem[:k]))
        center = np.median(sample(density,stem[k+1:-1]))
        if center<max(.42,approach*1.15):
            continue
        # Anchor the two passes outside the junction, on unambiguous arms.
        j = min(len(loop)//4,max(3,round(1.65*radius)))
        top = stem[max(0,k-j)]
        bottom = loop[j]
        rising = loop[-1-j]
        exit_point = tail[min(j,len(tail)-1)]
        t0,t1,t2,t3 = sample(first,np.array([top,bottom,rising,exit_point]))
        # A joined approach may have been inked earlier on the way in.
        # Stay behind its last visit to avoid racing ahead of the nib.
        earliest = t0
        t0 = max(t0, float(np.max(sample(first,stem[:k]))))
        if not (np.isfinite(t3) and t0<t1<t2<t3 and t2-t1>.04):
            continue
        if not _motion(track,xy,gyro,state,origin,axis,length,radius,t0,(t1+t2)/2,t3):
            continue
        # Continue the incoming tangent across the shared region. The
        # return comes from the other side and peels away into the exit.
        down = _curve(top,origin,bottom+(stem[-1]-bottom)*.35,bottom)
        up = _curve(rising,stem[-1],origin,exit_point)
        y,x = np.nonzero(ink & (labels==labels[stem[k,1],stem[k,0]]) &
                         (first>=earliest)&(first<=t3)&~np.isfinite(second))
        points = np.column_stack([x,y])
        projected = np.einsum('ij,j->i',points-origin,axis)
        lateral = np.abs(np.einsum('ij,j->i',points-origin,[-axis[1],axis[0]]))
        hit = (projected>=-.65*radius)&(projected<=length+.75*radius)&(lateral<1.6*radius)
        y,x = y[hit],x[hit]
        if not len(y):
            continue
        d1,a = _visit(points[hit],down,t0,t1)
        d2,b = _visit(points[hit],up,t2,t3)
        # Fit a soft brush to the measured single-pass intensity. Cap the
        # first deposit at that intensity even on saturated central pixels.
        width = max(1.,radius*.43)
        strength = np.clip(approach/max(center,.01),.28,.72)
        w1 = strength*np.exp(-.5*(d1/width)**2)
        w2 = (1-strength)*np.exp(-.5*(d2/width)**2)
        fraction = np.minimum(w1/(w1+w2+1e-9),w1/np.maximum(density[y,x],.01))
        fraction[(d1>.73*radius)&(d2<d1)] = 0
        fraction[d1>radius] = 0
        fraction[d2>radius] = 1
        outside = (d1>radius)&(d2>radius)
        fraction[outside] = (d1[outside]<d2[outside])
        both = (fraction>.06)&(fraction<.94)
        if both.sum()<length:
            continue
        first[y,x] = np.where(fraction>.06,a,b)
        second[y[both],x[both]] = b[both]
        share[y[both],x[both]] = fraction[both]
        reports.append(dict(start_s=float(t0),end_s=float(t3),pixels=int(both.sum()),
                            approach_density=float(approach),shared_density=float(center),
                            fork=origin.tolist(),junction=stem[-1].tolist()))
    return reports
