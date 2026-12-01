"""Place a confirmed camera gate in the same wheel/IMU frame as retained paint."""
import math

def wrap(h):return math.atan2(math.sin(h),math.cos(h))
def fixed(pose,x,y,h):
    px,py,yaw=pose;c,s=math.cos(yaw),math.sin(yaw)
    return px+c*x-s*y,py+s*x+c*y,wrap(yaw+h)

class RegisteredGate:
    def __init__(self):
        self.clear()
    def clear(self):
        self.confirmed=None;self.fixed=None;self.last_camera=None

    def resolve(self,gate,pose,frame_stamp,frame_pose):
        if gate is None or gate.get('confirmation_stamp') is None:
            self.clear()
            return gate
        stamp=gate['confirmation_stamp'];common=fixed(pose,gate['x_m'],gate['y_m'],gate['heading_rad'])
        if self.confirmed!=stamp:
            self.clear();self.confirmed=stamp;self.fixed=common
        obs=gate.get('accepted_body')
        if obs is not None and frame_pose is not None and frame_stamp!=self.last_camera:
            ex,ey,eh=fixed(frame_pose,*obs)
            if math.hypot(ex-self.fixed[0],ey-self.fixed[1])<.45 and abs(wrap(eh-self.fixed[2]))<.15:
                self.fixed=(.75*self.fixed[0]+.25*ex,.75*self.fixed[1]+.25*ey,wrap(self.fixed[2]+.15*wrap(eh-self.fixed[2])))
            self.last_camera=frame_stamp
        dx=self.fixed[0]-pose[0];dy=self.fixed[1]-pose[1];c,s=math.cos(pose[2]),math.sin(pose[2])
        discrepancy=math.hypot(common[0]-self.fixed[0],common[1]-self.fixed[1])
        # Both the existing finite tracker and this coordinate registration must agree.
        # A divergent transform holds until the existing tracker expires or recovers.
        if discrepancy>.45 or abs(wrap(common[2]-self.fixed[2]))>.15:return None
        return dict(gate,x_m=c*dx+s*dy,y_m=-s*dx+c*dy,heading_rad=wrap(self.fixed[2]-pose[2]),registered_disagreement_m=discrepancy)
