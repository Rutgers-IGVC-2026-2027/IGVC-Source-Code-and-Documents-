"""Optional high-certainty two-view box/finite-gate seam for finish only.

This retains every original image, ground, corridor and world-consistency gate
in DoubleBarFinish. The normal three-view path is unchanged. The exceptional
path requires two distinct freshly measured camera+LiDAR pairs, both complete
painted H boxes with high contrast/continuous connectors, physically coherent
world positions, and forward motion. It does not affect any drive command.
"""
import math

import numpy as np

from double_bar_finish import DoubleBarFinish
from finish_tracker import FinishTracker


def quality(out):
    c=out.get('connectors') or {}
    ridges=c.get('bar_ridges') or []
    sides=c.get('sides') or []
    near,far=out.get('observation'),out.get('far_observation')
    return (near is not None and far is not None and c.get('valid') and
            len(ridges)==2 and len(sides)==2 and
            all(r.get('coverage',0)>=.95 and min(r.get('side_coverage',[0]))>=.9
                and r.get('median_contrast',0)>=60 for r in ridges) and
            all(s.get('coverage',0)>=.95 and s.get('max_gap_m',1)<=.1 for s in sides) and
            max(near['residual_m'],far['residual_m'])<=.055 and
            min(near['width_m'],far['width_m'])>=2.8 and
            abs(near['width_m']-far['width_m'])<=.12)


class StrongTwoBarFinish:
    def __init__(self):
        self.core=DoubleBarFinish()
        self.first=None

    def update(self,observations,profile,camera_stamp,scan_stamp,pose,model,support,
               *,eligible,pitch,roll,image,features):
        out=self.core.update(observations,profile,camera_stamp,scan_stamp,pose,model,support,
                             eligible=eligible,pitch=pitch,roll=roll,image=image,features=features)
        measured=(profile is not None and abs(scan_stamp-camera_stamp)<.18 and
                  out.get('views') and not out.get('repeated_stamp') and quality(out))
        if not measured:
            if not self.core.pending:self.first=None
            return out
        if out['views']==1:
            self.first={'camera':camera_stamp,'scan':scan_stamp,'pose':tuple(pose)}
            return out
        if out['views']!=2 or self.first is None or len(self.core.pending)!=2:
            return out
        a,b=self.core.pending
        expected_first=abs(a['stamp']-self.first['camera'])<1e-6
        delta={'near_m':float(np.linalg.norm(b['world']-a['world'])),
               'far_m':float(np.linalg.norm(b['farworld']-a['farworld'])),
               'heading_rad':abs(math.atan2(math.sin(b['heading']-a['heading']),math.cos(b['heading']-a['heading']))),
               'spacing_m':abs(b['spacing']-a['spacing'])}
        strong=(expected_first and scan_stamp>self.first['scan']+.08 and
                camera_stamp>self.first['camera']+.15 and
                out['span_s']>=.15 and out['forward_m']>=.08 and
                abs(model[0])<=.14 and abs(model[1])<=.25 and
                len(support)==2 and min(support)>=4.0 and
                delta['near_m']<=.15 and delta['far_m']<=.18 and
                delta['heading_rad']<=.05 and delta['spacing_m']<=.10)
        if not strong:return out
        return dict(out,stable=True,strong_pair=True,
                    state='strong_two_measured_box',
                    independent_camera_stamps=[self.first['camera'],camera_stamp],
                    independent_scan_stamps=[self.first['scan'],scan_stamp],
                    measured_world_delta=delta,
                    confirmation_contract='two_independent_full_H_images_measured_ground_and_motion')


class StrongTwoFinishTracker(FinishTracker):
    def update(self,t,camera_stamp,pose,p,model,pitch,*,strong_pair=None,
               eligible=True,ground_profile=None,body_roll=0.,profile_stamp=None,motion_stamp=None,motion_valid=False):
        if (strong_pair and strong_pair.get('strong_pair') and eligible and
                self.gate is None and not self.invalidated and not self.finished and
                (profile_stamp is not None and abs(profile_stamp-camera_stamp)<.18)):
            obs,reason=self._observation(p,model,pitch,pose,ground_profile,body_roll)
            if obs is not None and reason is None:
                self.gate={'point':obs['point'].copy(),'normal':obs['normal'],
                           'width':obs['width'],'at':t,'last_seen':t,
                           'origin':np.array(pose[:2]),'initial_range':obs['range']}
                self.events.append(dict(event='confirmed_from_two_strong_measured_boxes',
                                        t=t,point=obs['point'].tolist(),normal=obs['normal'],
                                        width=obs['width'],
                                        camera_stamps=strong_pair['independent_camera_stamps'],
                                        scan_stamps=strong_pair['independent_scan_stamps']))
        return super().update(t,camera_stamp,pose,p,model,pitch,eligible=eligible,
                              ground_profile=ground_profile,body_roll=body_roll,
                              profile_stamp=profile_stamp,motion_stamp=motion_stamp,motion_valid=motion_valid)
