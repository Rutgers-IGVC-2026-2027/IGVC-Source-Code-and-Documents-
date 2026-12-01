import math
import random
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlparse

import historical_props as props


def hazard(kind, **kw):
    return dict(props.dimensions(kind), x_m=0., y_m=0., yaw_rad=0.) | kw


def mesh(geometry):
    path = Path(unquote(urlparse(geometry.findtext('mesh/uri')).path))
    vs, fs = [], []
    for line in path.read_text().splitlines():
        if line.startswith('v '): vs.append(tuple(map(float,line.split()[1:])))
        if line.startswith('f '): fs.append(tuple(int(v)-1 for v in line.split()[1:]))
    return vs,fs


def polygon(x,y,yaw,length,width):
    c,s=math.cos(yaw),math.sin(yaw)
    return [(x+c*a-s*b,y+s*a+c*b) for a,b in
            [(-length/2,-width/2),(length/2,-width/2),(length/2,width/2),(-length/2,width/2)]]


def cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def reference_intersection(a,b):
    # Independent containment + edge intersection implementation (no SAT).
    def inside(p,poly):
        return all(cross(u,v,p)>=-1e-12 for u,v in zip(poly,poly[1:]+poly[:1]))
    if any(inside(p,b) for p in a) or any(inside(p,a) for p in b): return True
    for p,q in zip(a,a[1:]+a[:1]):
        for u,v in zip(b,b[1:]+b[:1]):
            if cross(p,q,u)*cross(p,q,v)<0 and cross(u,v,p)*cross(u,v,q)<0: return True
    return False


class HistoricalPropsTest(unittest.TestCase):
    def test_xml_geometry_assets_colors(self):
        for kind in ('cone','barricade'):
            h=hazard(kind,x_m=2,y_m=-3,yaw_rad=.83)
            root=ET.fromstring(props.model_xml(h,3))
            self.assertEqual(root.findtext('pose'),'2 -3 0 0 0 0.83')
            self.assertEqual(root.findtext('static'),'true')
            visuals=root.findall('link/visual'); collisions=root.findall('link/collision')
            self.assertGreater(len(collisions),0)
            names=[x.get('name') for x in visuals+collisions]
            self.assertEqual(len(names),len(set(names)))
            for collision in collisions:
                name=collision.get('name').replace('_collision','_visual')
                visual=next(v for v in visuals if v.get('name')==name)
                self.assertEqual(ET.tostring(collision.find('geometry')),ET.tostring(visual.find('geometry')))
                self.assertEqual(collision.findtext('pose'),visual.findtext('pose'))
            colors={v.findtext('material/diffuse') for v in visuals}
            self.assertIn(props._LIME if kind=='cone' else props._ORANGE, colors)
            for part in visuals:
                g=part.find('geometry')
                if g.find('mesh') is not None:
                    vs,fs=mesh(g)
                    self.assertTrue(vs and fs)
                    self.assertTrue(all(0<=i<len(vs) for f in fs for i in f))

    def test_taper_closed_outward_mesh(self):
        root=ET.fromstring(props.model_xml(hazard('cone'),0))
        vs,fs=mesh(root.find('link/collision[@name="taper_collision"]/geometry'))
        edges={}; volume=0
        for a,b,c in fs:
            for u,v in ((a,b),(b,c),(c,a)):
                edges[(u,v)]=edges.get((u,v),0)+1
            x,y,z=vs[a]; u,v,w=vs[b]; p,q,r=vs[c]
            volume+=(x*(v*r-w*q)+y*(w*p-u*r)+z*(u*q-v*p))/6
        self.assertTrue(all(edges.get((v,u))==count for (u,v),count in edges.items()))
        expected=math.pi*.67/3*(.145**2+.145*.012+.012**2)
        self.assertAlmostEqual(volume/expected,48*math.sin(math.tau/48)/math.tau,places=9)

    def test_square_cone_contact_and_rotation(self):
        self.assertTrue(props.overlaps_robot(hazard('cone'),.19,0,0,.02,.02))
        self.assertFalse(props.overlaps_robot(hazard('cone'),.191,0,0,.02,.02))
        # Outside circular taper, inside real square black base.
        self.assertTrue(props.overlaps_robot(hazard('cone'),.17,.17,0,.01,.01))
        self.assertTrue(props.overlaps_robot(hazard('cone',yaw_rad=math.pi/4),.24,0,0,.01,.01))
        self.assertFalse(props.overlaps_robot(hazard('cone'),.24,0,0,.01,.01))

    def test_barricade_gap_not_enclosing_rectangle(self):
        h=hazard('barricade')
        self.assertFalse(props.overlaps_robot(h,0,.295,0,.10,.02))
        self.assertTrue(props.overlaps_robot(h,.405,.295,0,.02,.02))
        self.assertTrue(props.overlaps_robot(h,0,0,0,.10,.02))
        self.assertFalse(props.overlaps_robot(h,.8,0,0,.10,.02))

    def test_randomized_against_xml_projected_geometry(self):
        rng=random.Random(415)
        for kind in ('cone','barricade'):
            for _ in range(600):
                hx,hy,hyaw=(rng.uniform(-3,3) for _ in range(3))
                h=hazard(kind,x_m=hx,y_m=hy,yaw_rad=hyaw)
                x,y=hx+rng.uniform(-1,1),hy+rng.uniform(-1,1)
                yaw=rng.uniform(-math.pi,math.pi)
                length,width=rng.uniform(.02,.8),rng.uniform(.02,.6)
                robot=polygon(x,y,yaw,length,width); expected=False
                root=ET.fromstring(props.model_xml(h,0))
                for part in root.findall('link/collision'):
                    size=part.findtext('geometry/box/size')
                    if size is None: continue  # cone mesh inside base
                    lx,ly,lz=map(float,size.split())
                    px,py,pz,roll,_,_=map(float,part.findtext('pose').split())
                    depth=ly*abs(math.cos(roll))+lz*abs(math.sin(roll))
                    c,s=math.cos(hyaw),math.sin(hyaw)
                    projected=polygon(hx+c*px-s*py,hy+s*px+c*py,hyaw,lx,depth)
                    expected |= reference_intersection(robot,projected)
                self.assertEqual(props.overlaps_robot(h,x,y,yaw,length,width),expected)

    def test_collision_extents_match_declared_spec(self):
        import itertools
        for kind in ('cone','barricade'):
            spec=props.dimensions(kind)
            root=ET.fromstring(props.model_xml(hazard(kind),0))
            bounds=[]
            for part in root.findall('link/collision'):
                size=part.findtext('geometry/box/size')
                if size:
                    half=[float(v)/2 for v in size.split()]
                    vertices=[tuple(a*b for a,b in zip(signs,half))
                              for signs in itertools.product((-1,1),repeat=3)]
                else: vertices,_=mesh(part.find('geometry'))
                x,y,z,r,_,_=map(float,part.findtext('pose').split())
                c,s=math.cos(r),math.sin(r)
                bounds.extend((x+a,y+c*b-s*d,z+s*b+c*d) for a,b,d in vertices)
            self.assertAlmostEqual(max(v[0] for v in bounds)*2,spec['length_m'])
            self.assertAlmostEqual(max(v[1] for v in bounds)*2,spec['width_m'])
            self.assertAlmostEqual(max(v[2] for v in bounds),spec['height_m'])
            self.assertGreaterEqual(min(v[2] for v in bounds),-1e-10)
            self.assertTrue(all(math.hypot(v[0],v[1])<=spec['radius_m']+1e-10 for v in bounds))

    def test_invalid_and_deterministic(self):
        for bad in ('barrel',''):
            with self.assertRaises(ValueError): props.dimensions(bad)
        for kw in (dict(height_m=2),dict(radius_m=.1),dict(x_m=float('nan'))):
            with self.assertRaises(ValueError): props.model_xml(hazard('cone',**kw),0)
        with self.assertRaises(ValueError): props.overlaps_robot(hazard('cone'),0,0,0,0,.5)
        h=hazard('barricade'); before=h.copy()
        self.assertEqual(props.model_xml(h,2),props.model_xml(h,2))
        self.assertEqual(h,before)
        d=props.dimensions('cone'); d['length_m']=3
        self.assertEqual(props.dimensions('cone')['length_m'],.36)

if __name__=='__main__': unittest.main()
