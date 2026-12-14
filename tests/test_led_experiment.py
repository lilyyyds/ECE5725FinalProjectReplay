import numpy as np
from smart_note.replay.led_experiment import reconstruct, transfer, resample_imu, validate


def test_right_to_left_then_down_without_image_order():
    track=np.array([[0,9,1,0],[.05,1,1,0],[.10,1,8,0]],float)
    mask=np.zeros((10,10),bool)
    mask[1,1:10]=True
    mask[1:9,1]=True
    times,distance=transfer(track,np.eye(2,3),mask)
    assert np.all(np.diff(times[1,1:10])<0)
    assert np.all(np.diff(times[1:9,1])>0)
    assert np.isinf(times[~mask]).all()
    assert distance[mask].max()<1e-6


def test_led_endpoints_gaps_and_velocity_mapping():
    t=np.arange(101)/100
    imu=np.zeros((len(t),10))
    imu[:,0]=t
    imu[:,4]=1
    imu[:,5]=2*t
    model=(0.,np.array([[300.,0.],[0.,300.],[0.,0.]]))
    clock=np.array([.1,.14,.19,.23,.27,.31,.35,.39,.43])
    led=np.column_stack([clock,300*clock,300*clock**2])
    report=validate(led,imu,model)
    assert report['aided']['position_mae_px']==0
    assert report['linear']['position_mae_px']>0
    led[2,1:]=np.nan
    led[-1,0]=.7
    track=reconstruct(led,imu,model)
    assert np.allclose(track[track[:,3]==0,:3],led[np.isfinite(led[:,1])])
    assert (track[:,3]==2).any()
    assert (track[:,3]==3).sum()==1
    assert not np.any((track[:,0]>.39)&(track[:,0]<.7))
    low=resample_imu(imu)
    assert np.allclose(np.diff(low[:,0]),1/24)
    assert np.allclose(low[:,4],1)
