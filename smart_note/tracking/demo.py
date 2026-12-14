"""Generate a synthetic camera experiment, explicitly not hardware evidence."""
from pathlib import Path
import cv2
import numpy as np
from ..capture.record_video import VideoSession
from ..pipeline import build
from ..replay.video_timing import attach_video_timing
from .video import track_video


def make_demo(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    session=VideoSession(output/'capture',fps=30)
    session.meta['synthetic']=True
    paper=np.full((120,160,3),255,np.uint8)
    previous=None
    try:
        for index in range(75):
            if index < 25:
                point=(30,20+round(65*index/24))
            elif index < 40:
                point=(30,85)
            elif index < 65:
                point=(30+round(75*(index-40)/24),85)
            else:
                point=(130,30)
            down=int(index<65)
            if down:
                cv2.line(paper,previous or point,point,(30,35,45),3,cv2.LINE_AA)
                previous=point
            frame=paper.copy()
            cv2.circle(frame,point,4,(0,220,0),-1)
            session.write(frame,round(index*1e9/30),down)
        session.save_photo(paper)
    finally:
        session.close()
    track_video(output/'capture'/'video.avi',output/'tracking',timestamps=output/'capture'/'frames.csv')
    build(output/'capture'/'handwriting_000.png',output/'replay',min_area=1)
    return attach_video_timing(output/'replay',output/'tracking',same_view=True,radius=3)


def draw_plain_pen(frame, tip):
    """Unmodified dark pen with a hand behind it: no colored marker anywhere."""
    x, y = tip
    cv2.ellipse(frame, (x+22, y+20), (16, 11), 30, 0, 360, (150, 175, 205), -1)
    cv2.line(frame, (x, y), (x+20, y-28), (70, 70, 70), 3, cv2.LINE_AA)


def make_ink_demo(output):
    """Same synthetic L, recorded with an ordinary pen and hand, timed markerlessly from ink."""
    from ..replay.ink_timing import attach_ink_timing
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    session=VideoSession(output/'capture',fps=30)
    session.meta['synthetic']=True
    paper=np.full((120,160,3),255,np.uint8)
    previous=None
    try:
        for index in range(90):
            frame_index=index-10
            if frame_index < 0:
                point=None
            elif frame_index < 25:
                point=(30,20+round(65*frame_index/24))
            elif frame_index < 40:
                point=(30,85)
            elif frame_index < 65:
                point=(30+round(75*(frame_index-40)/24),85)
            else:
                point=None
            down=int(point is not None)
            if down:
                cv2.line(paper,previous or point,point,(30,35,45),3,cv2.LINE_AA)
                previous=point
            frame=paper.copy()
            if point is not None:
                draw_plain_pen(frame,point)
            elif frame_index >= 65 and frame_index < 72:
                draw_plain_pen(frame,(130,30))
            session.write(frame,round(index*1e9/30),-1)
        session.save_photo(paper)
    finally:
        session.close()
    build(output/'capture'/'handwriting_000.png',output/'replay',min_area=1)
    return attach_ink_timing(output/'replay',output/'capture'/'video.avi',
                             timestamps=output/'capture'/'frames.csv',same_view=True)
