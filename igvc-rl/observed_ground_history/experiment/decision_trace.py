"""Lossless diagnostic copy of the LiDAR observations used for a control tick."""
import base64
import zlib

import numpy as np


class DecisionTrace:
    def __init__(self):
        self.last_stamp_ns=None

    def sample(self, stamp_ns, ranges, profile):
        """A repeated stamp refers to the previous in-log snapshot."""
        stamp_ns=int(stamp_ns)
        if self.last_stamp_ns==stamp_ns:
            return None
        rays=np.asarray(ranges,dtype='<f8')
        if rays.shape!=(360,):
            raise ValueError('Expected the 360-bin measured range vector')
        payload=base64.b64encode(zlib.compress(rays.tobytes(),level=1)).decode('ascii')
        ground=None
        if profile is not None:
            ground={'x_m':profile.x.tolist(),'z_m':profile.z.tolist(),'roughness_m':float(profile.roughness)}
        self.last_stamp_ns=stamp_ns
        return {'scan_stamp_ns':stamp_ns,'rays_f64le_zlib_base64':payload,'observed_ground_profile':ground}


def decode(record):
    """Unpack the exact values, including infinite no-return bins."""
    data=zlib.decompress(base64.b64decode(record['rays_f64le_zlib_base64'],validate=True))
    if len(data)!=360*8:raise ValueError('Invalid 360-bin decision trace')
    return np.frombuffer(data,dtype='<f8').copy()
