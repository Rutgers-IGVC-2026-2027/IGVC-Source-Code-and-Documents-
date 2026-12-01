import unittest
from collections import deque
from types import SimpleNamespace
import numpy as np
from paint_retention import PaintRetention,frame
class Retention(unittest.TestCase):
 def sample(self,profile=None,profile_stamp=4):
  pose=(0.,0.,0.);points=np.array([(x,0.,0.,0.) for x in (1.5,1.5,4.,4.)]);ranges=np.full(360,np.inf)
  guard=SimpleNamespace(frames=deque([frame(points,pose,4.,ranges)]));r=PaintRetention();r.observe(guard.frames,points,pose,4.,ranges,dict(pitch=.1,roll=0.,wheel=.4,grade=None,profile=profile,profile_stamp=profile_stamp))
  return guard,r
 def test_missing_ground_is_current_only(self):
  g,r=self.sample()
  self.assertEqual(len(g.frames[-1][3]),0)
  with r.view(g):np.testing.assert_allclose(g.frames[-1][3][:,0],[1.5,4])
  self.assertEqual(len(g.frames[-1][3]),0)
 def test_new_empty_view_replaces_previous_unmeasured_camera(self):
  g,r=self.sample();r.observe(g.frames,np.empty((0,4)),(0.,0.,0.),5.,np.full(360,np.inf),{})
  with r.view(g):self.assertFalse(any(len(f[3]) for f in g.frames))
 def test_measured_ground_preserves_far(self):
  profile=SimpleNamespace(x=np.linspace(1,5,9),z=np.zeros(9),roughness=.01)
  g,r=self.sample(profile);np.testing.assert_allclose(g.frames[-1][3][:,0],[1.5,4])
 def test_outdated_ground(self):
  profile=SimpleNamespace(x=np.linspace(1,5,9),z=np.zeros(9),roughness=.01)
  g,r=self.sample(profile,3.5);self.assertEqual(len(g.frames[-1][3]),0)
if __name__=='__main__':unittest.main()
