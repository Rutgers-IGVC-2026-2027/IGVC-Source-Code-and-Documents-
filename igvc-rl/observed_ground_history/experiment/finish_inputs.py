"""Small incremental recording of actual function inputs during an armed finish."""
import json
from pathlib import Path
import numpy as np

class FinishInputs:
    def __init__(self,directory):
        self.directory=Path(directory)
        self.binary=None
        self.rows=None
        self.previous={}
        self.error=None

    def record(self,stamp,pose,v,w,hazards,ranges,gate,frames,motion_v,motion_w,result,prior_stamp,source_masks=None):
        if self.error is not None:return
        try:
            if self.binary is None:
                self.binary=(self.directory/'finish-inputs.bin').open('xb')
                self.rows=(self.directory/'finish-inputs.jsonl').open('x')
            live={}
            def ref(key,a):
                previous=self.previous.get(key)
                if previous is not None and previous[0] is a:
                    live[key]=previous
                    return previous[2]
                data=a.tobytes(order='C')
                if previous is not None and a.dtype.str==previous[0].dtype.str and a.shape==previous[0].shape and data==previous[1]:
                    desc=previous[2]
                else:
                    desc=[self.binary.tell(),len(data),a.dtype.str,list(a.shape)]
                    self.binary.write(data)
                live[key]=(a,data,desc)
                return desc
            # Arrays in the registered frame deque are immutable. Snapshot the
            # potentially mutable range buffer by value on every recorded tick.
            rays=ref('ranges',np.asarray(ranges).copy())
            points=[[ax,ay,t,ref(('paint',t),cloud)] for ax,ay,t,cloud in frames]
            self.previous=live
            row=dict(stamp=stamp,prior_stamp=prior_stamp,pose=pose,v=v,w=w,hazards=hazards,
                     ranges=rays,gate=gate,frames=points,motion_v=motion_v,motion_w=motion_w,
                     source_masks=None if source_masks is None else [ref(('source_mask',i),np.asarray(mask,dtype=bool)) for i,mask in enumerate(source_masks)],
                     command=list(result[:2]),action=result[2]['action'],feasible=result[2].get('feasible_paths'))
            self.binary.flush()
            self.rows.write(json.dumps(row,separators=(',',':'),default=lambda a:a.tolist())+'\n')
            self.rows.flush()
        except (ValueError,TypeError,OSError,AttributeError) as e:
            self.error=type(e).__name__+': '+str(e)
