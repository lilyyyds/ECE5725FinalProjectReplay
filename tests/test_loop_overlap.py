"""Synthetic closed paths with and without a shared ink corridor."""
import cv2
import numpy as np
import pytest

from smart_note.replay.loop_overlap import split_overlaps


@pytest.mark.parametrize('case', ['return', 'dark_only', 'uniform', 'no_led', 'reverse_gyro'])
def test_overlap_requires_two_visits_and_density(case):
    stem = np.column_stack([np.full(31,45),np.arange(10,41)])
    angle = np.linspace(0,2*np.pi,81)
    loop = np.rint(np.column_stack([45+12*np.sin(angle),55-15*np.cos(angle)])).astype(int)
    tail = np.column_stack([np.arange(45,61),np.full(16,23)])
    paths = [stem,loop,tail]
    image = np.full((85,85),245,np.uint8)
    first = np.full(image.shape,np.inf)
    for path,start,end in zip(paths,[0,.26,.71],[.25,.68,.85]):
        cv2.polylines(image,[path.astype('int32')],False,175,4)
        for (x,y),t in zip(path,np.linspace(start,end,len(path))):
            patch = first[y-2:y+3,x-2:x+3]
            np.minimum(patch,t,out=patch)
    if case!='uniform':
        cv2.line(image,(45,23),(45,40),45,4)
    ink = np.isfinite(first)
    original = first.copy()
    second = np.full_like(first,np.inf)
    share = np.ones_like(first)
    track = np.zeros((91,4))
    track[:,0] = np.arange(91)/100
    if case=='no_led':
        track[:,3] = 1
    y = np.interp(track[:,0],[0,.25,.46,.71,.9],[10,40,68,23,23])
    if case=='dark_only':
        y[46:] = 68
    xy = np.column_stack([np.full_like(y,45),y])
    gyro = np.gradient(xy,.01,axis=0)
    if case=='reverse_gyro':
        gyro *= -1
    events = split_overlaps(paths,image,ink,first,second,share,track,xy,gyro,np.ones(len(y)),4)
    if case=='return':
        assert events
        assert first[32,45]<first[70,45]<second[32,45]
        assert 0<share[32,45]<1
        assert np.all(second[ink]>first[ink])
        assert not np.isfinite(first[~ink]).any()
    else:
        assert not events
        assert np.array_equal(first,original)
        assert not np.isfinite(second).any()
