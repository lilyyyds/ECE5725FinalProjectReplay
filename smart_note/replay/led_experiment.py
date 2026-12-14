"""Offline three-take LED direction and gyro interpolation study."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .led_motion import (align, calibrate, dataset, integral, interp, project,
                         reconstruct, transfer, velocity)


def load(folder,window):
    led=np.genfromtxt(folder/'led.csv',delimiter=',',skip_header=1,usecols=(0,1,2))
    imu=np.loadtxt(folder/'imu_filtered.csv',delimiter=',',skiprows=1)
    org=led[0,0]
    for z in (led,imu):
        z[:,0]=(z[:,0]-org)*1e-9
    led=led[(led[:,0]>=window[0])&(led[:,0]<=window[1])]
    if len(led)<5 or not np.all(np.diff(led[:,0])>0) or np.any(np.diff(imu[:,0])<=0):
        raise ValueError('Check recording interval and sensor timestamps')
    return led,imu


def resample_imu(imu,hz=24.):
    """Simulate a slower clock by time-averaging channels in centered uniform bins."""
    t=imu[:,0]
    edges=np.arange(t[0],t[-1],1./hz)
    cumulative=interp(edges,t,integral(t,imu[:,1:10]))
    return np.column_stack([.5*(edges[1:]+edges[:-1]),np.diff(cumulative,axis=0)*hz])


def metric(p,q):
    s=np.linalg.norm(p,axis=1)
    r=np.linalg.norm(q,axis=1)
    keep=r>75
    error=np.degrees(np.arccos(np.clip((p*q).sum(axis=1)/(s*r).clip(1e-8),-1,1)))
    return {'speed_corr':round(float(np.corrcoef(s,r)[0,1]),3) if s.std()*r.std()>0 else None,
            'speed_mae':round(float(np.abs(s-r).mean()),2),
            'heading_med':round(float(np.median(error[keep])),2) if keep.any() else None,
            'n':len(p),'n_dir':int(keep.sum())}


def validate(led,imu,model,cols=slice(3,6)):
    """Hold out each interior LED sample separately. Never fit to the held-out take."""
    lag,w=model
    X,Y,ok=dataset(led,imu,lag)
    p=velocity(X[:,cols],w)
    direct=metric(p[ok],Y[ok])
    use=ok[:-1]&ok[1:]
    dt=np.diff(led[:,0])
    frac=dt[:-1]/(dt[:-1]+dt[1:])
    base=led[:-2,1:]*(1-frac[:,None])+led[2:,1:]*frac[:,None]
    corrected=base+(p[:-1]-p[1:])*(dt[1:]*frac)[:,None]
    def evaluate(positions):
        err=np.linalg.norm(positions[use]-led[1:-1,1:][use],axis=1)
        # Each hidden point supplies one arriving velocity, avoiding double counting.
        speeds=(positions[use]-led[:-2,1:][use])/dt[:-1][use,None]
        return dict(position_mae_px=round(float(err.mean()),3),**metric(speeds,Y[:-1][use]))
    return dict(lag_ms=round(1000*lag),map=w.tolist(),direct=direct,
                linear=evaluate(base),aided=evaluate(corrected))


# Manually delimited for this experiment after viewing the recordings and LED turns.
WINDOWS={'Birthday':(4.03,7.67),'Happy':(5.2,8.73),'Hello':(4.04,6.23)}


def export_take(name,folder,output,data):
    led,imu=data[name]
    others=[pair for key,pair in data.items() if key!=name]
    model=calibrate(others)
    validation=validate(led,imu,model)
    lower=[(obs,resample_imu(raw)) for obs,raw in others]
    slow=validate(led,resample_imu(imu),calibrate(lower))
    track=reconstruct(led,imu,model)
    skeleton=cv2.imread(str(folder/'image/skeleton.png'),0)>0
    mask=cv2.imread(str(folder/'image/ink_mask.png'),0)>0
    A=align(track,skeleton)
    times,dist=transfer(track,A,mask)
    if not np.isfinite(times[mask]).all():
        raise ValueError('No usable LED segment')
    projected=project(track,A)
    output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output/'path.npz',reveal_times=times,distance_px=dist,
                        supported=mask&(dist<=8),transform=A)
    flags=['led','gyro_interpolation','gyro_gap','break']
    with (output/'path.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['time_s','source','led_x','led_y','page_x','page_y','speed_px_s','angle_deg'])
        for i,(stamp,x,y,flag) in enumerate(track):
            speed=angle=None
            if i and np.isfinite(projected[i-1:i+1]).all():
                delta=projected[i]-projected[i-1]
                speed=np.linalg.norm(delta)/(stamp-track[i-1,0])
                if speed>=75:
                    angle=np.degrees(np.arctan2(delta[1],delta[0]))
            writer.writerow([stamp,flags[int(flag)],x,y,*projected[i],speed,angle])
    with (output/'validation.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['frame_end_s','led_vx','led_vy','gyro_vx','gyro_vy','led_speed','gyro_speed',
                         'led_heading_deg','gyro_heading_deg'])
        lag,w=model
        X,Y,ok=dataset(led,imu,lag)
        for stamp,actual,pred in zip(led[1:,0][ok],Y[ok],velocity(X[ok,3:6],w)):
            speeds=[np.linalg.norm(v) for v in (actual,pred)]
            angles=[np.degrees(np.arctan2(v[1],v[0])) if speeds[0]>75 else None for v in (actual,pred)]
            writer.writerow([stamp,*actual,*pred,*speeds,*angles])
    stats=dict(name=name,window_s=WINDOWS[name],frames=len(led),detections=int(np.isfinite(led[:,1]).sum()),
               calibration_takes=[key for key in data if key!=name],gyro=validation,gyro_24hz=slow,
               velocity_only=validate(led,imu,calibrate(others,slice(6,9)),slice(6,9)),
               combined=validate(led,imu,calibrate(others,slice(0,9)),slice(0,9)),
               page_transform=A.tolist(),within_8px=float((dist[mask]<=8).mean()),
               ink_distance_median_px=float(np.median(dist[mask])),
               warning='LED motion is a proxy. Pen contact, stroke order and tip accuracy are unverified.')
    (output/'metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    return stats


def run(root,output):
    data={name:load(root/name/'full',window) for name,window in WINDOWS.items()}
    output.mkdir(parents=True,exist_ok=False)
    for name in data:
        result=export_take(name,root/name/'full',output/name,data)
        print(name,result['gyro']['linear'],result['gyro']['aided'])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/replay_comparison'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run(args.root,args.out)
