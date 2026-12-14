"""Classical color-marker tracking and image-plane motion, with explicit gaps."""
import math
import cv2
import numpy as np


class ColorTipTracker:
    def __init__(self, lower=(35, 80, 60), upper=(85, 255, 255), min_area=12,
                 max_area=2000, max_jump=60., reset_after=5):
        self.lower, self.upper = np.array(lower), np.array(upper)
        limits = np.array([179, 255, 255])
        if (self.lower.shape != (3,) or self.upper.shape != (3,) or
                (self.lower < 0).any() or (self.upper > limits).any() or
                (self.lower > self.upper).any()):
            raise ValueError('HSV bounds must be ordered triples within H=0..179, S/V=0..255')
        if not 0 < min_area <= max_area or not math.isfinite(max_jump) or max_jump <= 0 or reset_after < 1:
            raise ValueError('Invalid marker area, jump limit, or reset interval')
        self.min_area, self.max_area = min_area, max_area
        self.max_jump, self.reset_after = max_jump, reset_after
        self.previous = None
        self.misses = 0

    def detect(self, frame):
        mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV),
                           self.lower.astype(np.uint8), self.upper.astype(np.uint8))
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        candidates = [(centers[i], int(stats[i, cv2.CC_STAT_AREA])) for i in range(1, count)
                      if self.min_area <= stats[i, cv2.CC_STAT_AREA] <= self.max_area]
        return self.select(candidates)

    def select(self,candidates):
        if self.previous is not None:
            candidates = [c for c in candidates if np.linalg.norm(c[0] - self.previous) <= self.max_jump]
            candidates.sort(key=lambda c: np.linalg.norm(c[0] - self.previous))
            ambiguous = (len(candidates) > 1 and
                         abs(np.linalg.norm(candidates[0][0] - self.previous) -
                             np.linalg.norm(candidates[1][0] - self.previous)) < 5)
        else:
            candidates.sort(key=lambda c: -c[1])
            ambiguous = len(candidates) > 1 and candidates[0][1] < 1.5 * candidates[1][1]
        if not candidates or ambiguous:
            self.misses += 1
            if self.misses >= self.reset_after:
                self.previous = None
            return dict(point=None, status='ambiguous' if ambiguous else 'lost', area=0)
        point, area = candidates[0]
        self.previous, self.misses = point, 0
        return dict(point=point.tolist(), status='tracked', area=area)


class GreenLEDTracker(ColorTipTracker):
    """Prefer a saturated light surrounded by green over small reflections."""
    def __init__(self):
        super().__init__(lower=(36,55,145),upper=(90,255,255),min_area=2,max_area=400)

    def detect(self,frame):
        hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv,tuple(self.lower.tolist()),tuple(self.upper.tolist()))
        count,labels,stats,centers = cv2.connectedComponentsWithStats(mask)
        lights,spots = [],[]
        for i in range(1,count):
            x,y,w,h,area = stats[i]
            if self.min_area<=area<=self.max_area:
                spots.append((centers[i],int(area)))
            if not 20<=area<=max(2400,mask.size*.01) or max(w,h)>3*min(w,h):
                continue
            # The white center is absent from the HSV mask. Search inside the
            # halo and require a compact core near its center of mass.
            roi = hsv[y:y+h,x:x+w]
            white = cv2.inRange(roi,(0,0,225),(179,75,255))
            n,_,sizes,points = cv2.connectedComponentsWithStats(white)
            if n<2:
                continue
            k = 1+sizes[1:,4].argmax()
            center = points[k]+[x,y]
            if (sizes[k,4]>=5 and sizes[k,4]<=area*2 and
                    np.linalg.norm(center-centers[i])<=.32*max(w,h)):
                lights.append((center,int(area)))
        if lights:
            # Allow immediate reacquisition after fast movement into frame.
            if len(lights)==1 and self.previous is not None and np.linalg.norm(lights[0][0]-self.previous)>self.max_jump:
                self.previous = None
            return self.select(lights)
        # Motion blur can remove the white core during a fast pen return.
        # Permit a larger jump only for one compact, bright, isolated spot.
        if len(spots)==1 and self.previous is not None:
            center,area = spots[0]
            jump = np.linalg.norm(center-self.previous)
            if 100<=area<=400 and self.max_jump<jump<=1.6*self.max_jump:
                i = 1+stats[1:,4].argmax()
                x,y,w,h,_ = stats[i]
                bright = hsv[y:y+h,x:x+w,2][labels[y:y+h,x:x+w]==i]
                if (np.allclose(center,centers[i]) and max(w,h)<=1.5*min(w,h)
                        and np.count_nonzero(bright>245)>=area*.4):
                    self.previous = None
        return self.select(spots)


def motion_rows(rows, max_gap=.15, smoothing=.35):
    """Image-plane velocity: +X right, +Y down; angle clockwise from +X.

    Smooth velocity only, keeping observed positions/timing unmodified. Reset at
    every lost observation or long gap. These are projected marker velocities.
    """
    if not 0 < smoothing <= 1 or not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError('Motion smoothing and maximum gap must be positive')
    output, previous, velocity = [], None, None
    last_stamp = None
    for row in rows:
        stamp = row['timestamp_ns']
        if last_stamp is not None and stamp <= last_stamp:
            raise ValueError('Timestamps must be strictly increasing')
        last_stamp = stamp
        result = dict(row, vx_px_s=None, vy_px_s=None, speed_px_s=None, direction_deg=None)
        if row['tracked']:
            point = np.array([row['x_px'], row['y_px']], float)
            if not np.isfinite(point).all():
                raise ValueError('Tracked positions must be finite')
            if previous is not None:
                dt = (stamp - previous[0]) / 1e9
                if dt <= max_gap:
                    raw = (point - previous[1]) / dt
                    velocity = raw if velocity is None else smoothing * raw + (1 - smoothing) * velocity
                    speed = float(np.linalg.norm(velocity))
                    result.update(vx_px_s=float(velocity[0]), vy_px_s=float(velocity[1]), speed_px_s=speed,
                                  direction_deg=math.degrees(math.atan2(velocity[1], velocity[0])) if speed > 1e-9 else None)
                else:
                    velocity = None
            previous = stamp, point
        else:
            previous, velocity = None, None
        output.append(result)
    return output
