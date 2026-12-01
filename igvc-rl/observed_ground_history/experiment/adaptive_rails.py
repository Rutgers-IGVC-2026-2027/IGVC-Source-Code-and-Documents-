"""QA-only low-brightness neutral rail supplement; no map/truth inputs."""
import cv2
import numpy as np
from guarded_lane_memory import GuardedLaneMemory
CONFIG=dict(min_brightness=90,max_brightness=151,max_chroma=43,delta=18,ratio=1.18,sigma=9.,roi_top=.48,uplift=190,min_original_points=120)

def prepare(bgr):
    b,g,r=cv2.split(bgr)
    low=cv2.min(cv2.min(b,g),r)
    high=cv2.max(cv2.max(b,g),r)
    chroma=cv2.subtract(high,low)
    value=low.astype(np.float32)
    local=cv2.GaussianBlur(value,(0,0),CONFIG['sigma'])
    added=((value>=CONFIG['min_brightness'])&(value<=CONFIG['max_brightness'])&
           (chroma<=CONFIG['max_chroma'])&(value-local>=CONFIG['delta'])&
           (value>=local*CONFIG['ratio']))
    added[:int(bgr.shape[0]*CONFIG['roi_top'])]=False
    output=bgr.copy();output[added]=CONFIG['uplift']
    return output,added

class AdaptiveLaneMemory(GuardedLaneMemory):
    def _paint(self,bgr,pitch):
        original=super()._paint(bgr,pitch)
        self.adaptive_mask_used=len(original)<CONFIG['min_original_points']
        if not self.adaptive_mask_used:return original
        output,_=prepare(bgr)
        return super()._paint(output,pitch)
