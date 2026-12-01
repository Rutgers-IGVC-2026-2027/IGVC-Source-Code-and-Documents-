"""Short-lived tracks for compact painted hazards observed by the onboard camera."""
import math
from dataclasses import dataclass

@dataclass
class Disc:
    x: float
    y: float
    radius: float
    hits: int
    last: float
    confidence: float

class PaintedHazards:
    def __init__(self):
        self.tracks = []
        self.frame = None

    def update(self, stamp, x, y, yaw, observed):
        c,s = math.cos(yaw), math.sin(yaw)
        self.tracks = [h for h in self.tracks if 0 <= stamp-h.last <= (35.0 if h.hits>=3 and math.hypot(x-h.x,y-h.y)<3.0 else 6.0) and math.hypot(x-h.x,y-h.y)<9]
        new_frame = self.frame != stamp
        self.frame = stamp
        visible = set()
        for hit in observed:
            if hit.get('kind')!='pothole' or not new_frame: continue
            hx,hy = hit['x_m'],hit['y_m']
            if hx<0 or hx>7 or abs(hy)>3: continue
            wx,wy = x+c*hx-s*hy,y+s*hx+c*hy
            nearest = min(self.tracks,key=lambda h: math.hypot(h.x-wx,h.y-wy),default=None)
            if nearest is None or math.hypot(nearest.x-wx,nearest.y-wy)>.7:
                nearest = Disc(wx,wy,hit['radius_m'],1,stamp,hit['confidence'])
                self.tracks.append(nearest)
            else:
                nearest.x += .24*(wx-nearest.x)
                nearest.y += .24*(wy-nearest.y)
                nearest.radius = max(hit['radius_m'],nearest.radius*.97)
                nearest.hits += 1
                nearest.last = stamp
                nearest.confidence = max(nearest.confidence*.96,hit['confidence'])
            visible.add(id(nearest))
        combined = list(observed)
        for track in self.tracks:
            if track.hits<3 or id(track) in visible or stamp==track.last: continue
            dx,dy=track.x-x,track.y-y
            hx,hy=c*dx+s*dy,-s*dx+c*dy
            if -.65<hx<5.5 and abs(hy)<2.5:
                combined.append(dict(kind='pothole',x_m=hx,y_m=hy,radius_m=track.radius+.09,
                                     confidence=track.confidence,observation_age_s=stamp-track.last))
        return combined
