"""Focused offline contracts. Run with PYTHONPATH=experiment python -m unittest discover -s tests -p test_planner_benchmark.py."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import planner_benchmark as pb


GENERATOR = r'''
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--seed',required=True,type=int)
p.add_argument('--profile',required=True,choices=['reference','legacy','historical'])
p.add_argument('--output',required=True,type=Path)
a=p.parse_args(); a.output.mkdir(parents=True)
(a.output/'texture.png').write_bytes(b'image')
(a.output/'part.mtl').write_text('newmtl drum\nmap_Kd texture.png\n')
(a.output/'part.obj').write_text('mtllib part.mtl\nv 0 0 0\n')
(a.output/'world.sdf').write_text('<sdf><world name="course"><mesh><uri>'+ (a.output/'part.obj').resolve().as_uri() +'</uri></mesh><profile>'+a.profile+'</profile><seed>'+str(a.seed)+'</seed></world></sdf>')
(a.output/'truth.json').write_text(json.dumps({'seed':a.seed,'profile':a.profile}))
(a.output/'mission.json').write_text(json.dumps({'targets':[{'latitude_deg':42+i*.001,'longitude_deg':-83} for i in range(4)]}))
'''
PREPARER = r'''
import sys
from pathlib import Path
p=Path(sys.argv[1])
s=(p/'world.sdf').read_text()
# Include a robot asset from outside the generated world directory.
s=s.replace('</world>', '<robot><uri>'+Path(__file__).with_name('robot.pilot.sdf').resolve().as_uri()+'</uri></robot></world>')
(p/'active.sdf').write_text(s)
(p/'bridge.yaml').write_text('bridge: fixed\n')
'''
PUBLIC = r'''
import sys,json
from pathlib import Path
x=json.loads(Path(sys.argv[1]).read_text())['targets']
Path(sys.argv[2]).write_text(json.dumps({'endpoints':[x[0],x[3]],'inner':x[1:3]}))
'''
JUDGE = r'''
import sys,json
from pathlib import Path
p=Path(sys.argv[1]); x=json.loads((p/'evidence.json').read_text())
Path(sys.argv[2]).write_text(json.dumps(x))
'''


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root/'source'; self.source.mkdir()
        for name, code in [('generate_course.py',GENERATOR), ('prepare.py',PREPARER),
                           ('public_mission.py',PUBLIC), ('judge_run.py',JUDGE)]:
            (self.source/name).write_text(code)
        (self.source/'robot.png').write_bytes(b'robot texture')
        (self.source/'robot.pilot.sdf').write_text('<sdf><model><albedo_map>robot.png</albedo_map></model></sdf>')

    def fixture(self, name='fixture', **kw):
        path=self.root/name
        manifest=pb.prepare(self.source,path,[1,2],['sampling','astar'],repetitions=2,**kw)
        return path,manifest

    def run_dir(self, fixture, attempt, sim=10, wall=12, status='completed'):
        path=self.root/'runs'/attempt['id']
        pb.prepare_run(fixture,attempt['id'],path)
        (path/'control/planner-config').write_bytes(b'{}')
        (path/'launch-config.json').write_bytes(b'{}')
        pb.write_json(path/'adapter.json',dict(planner_revision='revision',executor_build='executor',simulator_build='gz',config_sha256=pb.digest(b'{}'),launch_config_sha256=pb.digest(b'{}')))
        pb.write_json(path/'execution.json',dict(status=status))
        pb.write_json(path/'evidence.json',dict(clean_pass=True,gates={'all':True},course={'elapsed_s':sim},measured={'elapsed_wall':wall}))
        return path

    def score(self,fixture,name='score'):
        return pb.score(self.source,fixture,self.root/'runs',self.root/name)

    def test_portable_graph_and_profiles(self):
        fixture,manifest=self.fixture()
        other,other_manifest=self.fixture('other')
        self.assertEqual(manifest,other_manifest)
        self.assertEqual(pb.fixture_verify(fixture),manifest)
        moved=self.root/'moved'; shutil.copytree(fixture,moved)
        shutil.rmtree(fixture)
        self.assertEqual(pb.fixture_verify(moved),manifest)
        for profile in ('legacy','historical'):
            _,m=self.fixture(profile,profile=profile)
            self.assertEqual(m['profile'],profile)
            self.assertNotEqual(m['fixture_sha256'],manifest['fixture_sha256'])
        self.assertEqual(len(manifest['attempts']),8)
        self.assertEqual([a['planner'] for a in manifest['attempts'][:4]],['sampling','astar','astar','sampling'])
        self.assertEqual(manifest['attempts'][0]['simulator_seed'],manifest['attempts'][1]['simulator_seed'])

    def test_nested_asset_and_robot_tampering(self):
        fixture,manifest=self.fixture()
        case=fixture/manifest['cases'][0]['id']
        # All recursive resources must be copied and usable with source absent.
        shutil.rmtree(self.source)
        pb.fixture_verify(fixture)
        target=next(p for p in (case/'worlds/assets').glob('*.png') if p.read_bytes()==b'robot texture')
        target.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'content mismatch'):
            pb.fixture_verify(fixture)

    def test_pairing_denominator_failures_and_missing(self):
        fixture,m=self.fixture()
        a,b,c,d=m['attempts'][:4]
        self.run_dir(fixture,a,10,20)
        self.run_dir(fixture,b,7,18)
        failed=self.run_dir(fixture,c,status='timeout')
        (failed/'evidence.json').unlink()
        invalid=self.run_dir(fixture,d)
        (invalid/'evidence.json').unlink()
        report=self.score(fixture)
        self.assertEqual(report['pairs'][0]['clean_pairs'],1)
        self.assertEqual(report['pairs'][0]['mean_simulator_s'],3)
        self.assertEqual(report['pairs'][0]['mean_wall_s'],2)
        self.assertEqual(report['totals']['sampling']['scheduled'],4)
        self.assertEqual(report['totals']['sampling']['counts'],dict(clean=1,failed=0,missing=2,invalid=1,input_mismatch=0))
        self.assertEqual(report['totals']['astar']['counts']['failed'],1)
        self.assertTrue(report['runs'][2]['missing_judge_evidence'])

    def test_inputs_and_adapter_mismatch_excluded(self):
        fixture,m=self.fixture()
        a=self.run_dir(fixture,m['attempts'][0])
        b=self.run_dir(fixture,m['attempts'][1])
        (a/'control/mission.json').write_text('{}')
        (b/'worlds/bridge.yaml').write_text('different allocation')
        report=self.score(fixture)
        self.assertEqual([r['status'] for r in report['runs'][:2]],['input_mismatch']*2)
        self.assertEqual(report['pairs'][0]['clean_pairs'],0)

    def test_settings_drift_invalidates_all_affected_runs(self):
        fixture,m=self.fixture()
        a=self.run_dir(fixture,m['attempts'][0])
        self.run_dir(fixture,m['attempts'][1])
        b=self.run_dir(fixture,m['attempts'][3]) # same sampling planner, next rep
        adapter=pb.read_json(b/'adapter.json'); adapter['planner_revision']='changed'
        pb.write_json(b/'adapter.json',adapter)
        report=self.score(fixture)
        self.assertEqual(report['runs'][0]['status'],'input_mismatch')
        self.assertEqual(report['runs'][3]['status'],'input_mismatch')
        self.assertEqual(report['runs'][1]['status'],'clean')
        self.assertEqual(report['pairs'][0]['clean_pairs'],0)

    def test_robot_inline_relative_assets_are_rebased(self):
        active=self.root/'active.sdf'
        active.write_text('<sdf><world><model name="bot"><albedo_map>robot.png</albedo_map></model></world></sdf>')
        robot=self.source/'robot.pilot.sdf'
        robot.write_text('<sdf><model name="bot"><albedo_map>robot.png</albedo_map></model></sdf>')
        pb.bind_robot_assets(robot,active)
        bundle=pb.Assets(self.root/'assets')
        bundle.process(active,active)
        shutil.rmtree(self.source)
        self.assertTrue(pb.Assets().process(active)[0])

    def test_bad_clean_result_is_invalid_and_excluded(self):
        fixture,m=self.fixture()
        run=self.run_dir(fixture,m['attempts'][0],sim=True)
        self.run_dir(fixture,m['attempts'][1])
        (self.root/'runs'/'unplanned-retry').mkdir()
        report=self.score(fixture)
        self.assertEqual(report['runs'][0]['status'],'invalid')
        self.assertEqual(report['pairs'][0]['clean_pairs'],0)
        self.assertEqual(report['unexpected_run_directories'],['unplanned-retry'])

    def test_source_change_rejected(self):
        fixture,_=self.fixture()
        (self.source/'judge_run.py').write_text('# changed')
        with self.assertRaisesRegex(ValueError,'source fingerprint'):
            self.score(fixture)

    def test_unresolved_and_cyclic_assets_fail_closed(self):
        sdf=self.root/'bad.sdf'
        for uri in ('model://robot','https://example.org/model','missing.obj'):
            sdf.write_text('<sdf><uri>'+uri+'</uri></sdf>')
            with self.assertRaises((ValueError,FileNotFoundError)):
                pb.Assets().process(sdf)
        sdf.write_text('<sdf><uri>bad.sdf</uri></sdf>')
        with self.assertRaisesRegex(ValueError,'cyclic'):
            pb.Assets().process(sdf)

    def test_missing_run_does_not_import_ros_or_judge(self):
        fixture,_=self.fixture()
        report=self.score(fixture)
        self.assertEqual(report['totals']['sampling']['counts']['missing'],4)
        self.assertIsNone(report['pairs'][0]['mean_wall_s'])

    def test_no_overwrites_and_bad_controls(self):
        fixture,_=self.fixture()
        with self.assertRaises(FileExistsError):
            self.fixture()
        with self.assertRaisesRegex(ValueError,'positive'):
            self.fixture('bad',timeout=0)
        with self.assertRaisesRegex(ValueError,'distinct'):
            pb.prepare(self.source,self.root/'bad2',[1],['x','x'])


if __name__=='__main__':
    unittest.main()
