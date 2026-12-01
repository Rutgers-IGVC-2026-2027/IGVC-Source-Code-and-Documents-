"""Evaluate the measured finite-gate trajectories in the existing launched native library."""
import ctypes
from pathlib import Path
import numpy as np

class RolloutKernel:
    def __init__(self):
        lib=ctypes.CDLL(str(Path(__file__).with_name('lane_score.so')))
        self.fn=lib.finish_rollouts
        ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        self.fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_double]*7+[ptr]*7
        self.fn.restype=None

    def run(self,steps,dt,step,gx,gy,h,motion_v,motion_w,speed,offset,preset):
        count=len(speed)
        if not count or count!=len(offset) or count!=len(preset) or not 2<=steps<=200:raise ValueError('invalid primitive array dimensions')
        speed,offset,preset=(np.ascontiguousarray(a,dtype=np.float64).reshape(count) for a in (speed,offset,preset))
        shape=(count,steps);x=np.empty(shape);y=np.empty(shape);theta=np.empty(shape);first=np.empty(count)
        self.fn(count,steps,dt,step,gx,gy,h,motion_v,motion_w,speed,offset,preset,x,y,theta,first)
        return x,y,theta,first
