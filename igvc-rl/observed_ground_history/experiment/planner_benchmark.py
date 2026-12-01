"""Offline matched-course fixtures and independent scoring; never starts ROS or planners.

See COURSE_BENCHMARK.md for the adapter/receipt contract. Only Python's
standard library is imported here; generator/preparer/judge dependencies are lazy
subprocess dependencies. Install beside generate_course.py for the default source.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from urllib.parse import unquote, urlparse

SCHEMA = 1
REF_TAGS = {'uri', 'albedo_map', 'normal_map', 'roughness_map', 'metalness_map',
            'emissive_map', 'environment_map', 'light_map', 'diffuse', 'init_from'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def read_json(path):
    def bad(value):
        raise ValueError('nonfinite JSON constant: ' + value)
    return json.loads(Path(path).read_text(), parse_constant=bad)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


class Assets:
    """Recursive content graph, rejecting unresolved/cyclic resources.

    Hash XML with referenced resources replaced by their recursive content hash.
    Freeze XML, OBJ->MTL and MTL->texture resources into a private bundle. Reject
    model:// and network resources rather than silently fingerprinting a URI.
    """
    def __init__(self, bundle=None):
        self.bundle = Path(bundle).resolve() if bundle else None
        self.cache = {}
        self.busy = set()

    def local(self, value, parent):
        uri = urlparse(value)
        if uri.scheme and uri.scheme != 'file':
            raise ValueError('unresolved resource scheme: ' + value)
        if uri.netloc not in ('', 'localhost'):
            raise ValueError('nonlocal file resource: ' + value)
        name = unquote(uri.path) if uri.scheme else value
        path = Path(name)
        return (path if path.is_absolute() else parent / path).resolve(strict=True)

    def process(self, path, target=None):
        path = Path(path).resolve(strict=True)
        if path in self.busy:
            raise ValueError('cyclic asset dependency: ' + str(path))
        if path in self.cache and target is None:
            return self.cache[path]
        self.busy.add(path)
        try:
            data = path.read_bytes()
            refs = []
            suffix = path.suffix.lower()
            if suffix in ('.sdf', '.world', '.dae', '.xml'):
                root = ET.fromstring(data, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
                for node in root.iter():
                    if not isinstance(node.tag, str):
                        continue
                    tag = node.tag.rsplit('}', 1)[-1]
                    value = (node.text or '').strip()
                    # diffuse is a color in SDF and a file in some material XML.
                    if tag in REF_TAGS and value and not (tag == 'diffuse' and re.fullmatch(r'[\d.eE+\-\s]+', value)):
                        refs.append((node, self.local(value, path.parent)))
                children = [(node, self.process(child)) for node, child in refs]
                for node, (sha, _) in children:
                    node.text = 'sha256:' + sha
                canonical = ET.tostring(root, encoding='utf-8')
                sha = digest(canonical)
                dest = Path(target) if target else (self.bundle / (sha + suffix) if self.bundle else path)
                if self.bundle:
                    for node, (_, child_dest) in children:
                        node.text = os.path.relpath(child_dest, dest.parent)
                    data = ET.tostring(root, encoding='utf-8', xml_declaration=True)
            elif suffix in ('.obj', '.mtl'):
                # Each mtllib/map directive must have one filename. MTL options
                # are deliberately rejected: guessing their arity hides assets.
                lines = data.decode().splitlines()
                canonical_lines = []
                output_lines = []
                for line in lines:
                    words = line.strip().split(maxsplit=1)
                    is_ref = words and (words[0] == 'mtllib' or words[0].lower().startswith('map_') or words[0].lower() in ('bump', 'disp', 'decal', 'norm'))
                    if is_ref:
                        if len(words) != 2 or words[1].startswith('-'):
                            raise ValueError('unsupported asset directive: ' + line)
                        child = self.local(words[1], path.parent)
                        child_sha, child_dest = self.process(child)
                        canonical_lines.append(words[0] + ' sha256:' + child_sha)
                        output_lines.append((words[0], child_dest))
                    else:
                        canonical_lines.append(line)
                        output_lines.append(line)
                sha = digest(('\n'.join(canonical_lines) + '\n').encode())
                dest = Path(target) if target else (self.bundle / (sha + suffix) if self.bundle else path)
                if self.bundle:
                    data = ('\n'.join(v if isinstance(v, str) else v[0] + ' ' + os.path.relpath(v[1], dest.parent) for v in output_lines) + '\n').encode()
            else:
                sha = digest(data)
                dest = Path(target) if target else (self.bundle / (sha + suffix) if self.bundle else path)
            if self.bundle:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            self.cache[path] = (sha, dest)
            return sha, dest
        finally:
            self.busy.remove(path)


def source_fingerprint(source):
    source = Path(source)
    # Only the generator, preparer, evaluator and their local imports define
    # the common fixture. An unrelated planner edit must not invalidate it.
    pending = [source / name for name in ('generate_course.py','prepare.py','public_mission.py','judge_run.py')]
    files = {}
    while pending:
        module = pending.pop()
        if module.name in files:
            continue
        data = module.read_bytes()
        files[module.name] = digest(data)
        for node in ast.walk(ast.parse(data)):
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module] if node.module else [item.name for item in node.names]
            else:
                continue
            for name in names:
                dependency = source / (name.split('.')[0] + '.py')
                if dependency.is_file():
                    pending.append(dependency)
    files['robot.pilot.sdf'] = Assets().process(source / 'robot.pilot.sdf')[0]
    if not files or 'generate_course.py' not in files or 'judge_run.py' not in files:
        raise ValueError('source must be the experiment directory')
    return {'sha256': digest(packed(files)), 'files': files}


def public_packet(source, mission_path, output):
    invoke(source, ['public_mission.py', str(mission_path), str(output)])


def invoke(source, args, log=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, str(Path(source) / args[0]), *args[1:]],
                            capture_output=True, text=True, env=env)
    if log:
        Path(log).write_text(result.stdout + result.stderr)
    if result.returncode:
        raise ValueError(f'{args[0]} exited {result.returncode}: {result.stderr[-2000:]}')


def bind_robot_assets(robot_path, active_path):
    """prepare.py embeds the robot XML without rebasing relative asset paths.

    Rebase only references inside the corresponding embedded robot model, using
    paths from the original robot input; world resources retain their own base.
    """
    robot_path, active_path = Path(robot_path), Path(active_path)
    robot = ET.parse(robot_path).getroot().find('model')
    if robot is None:
        raise ValueError('robot SDF has no model')
    references = {}
    for node in robot.iter():
        value = (node.text or '').strip()
        tag = node.tag.rsplit('}', 1)[-1]
        if tag in REF_TAGS and value and not (tag == 'diffuse' and re.fullmatch(r'[\d.eE+\-\s]+', value)):
            references[(tag, value)] = Assets().local(value, robot_path.parent).as_uri()
    tree = ET.parse(active_path)
    for model in tree.getroot().iter('model'):
        if model.get('name') != robot.get('name'):
            continue
        for node in model.iter():
            key = (node.tag.rsplit('}', 1)[-1], (node.text or '').strip())
            if key in references:
                node.text = references[key]
    if references:
        tree.write(active_path, encoding='utf-8', xml_declaration=True)


def case_fingerprint(directory):
    directory = Path(directory)
    roots = ['worlds/world.sdf', 'worlds/active.sdf', 'worlds/bridge.yaml',
             'course/truth.json', 'course/mission.json', 'public/mission.json', 'robot.pilot.sdf']
    return {name: Assets().process(directory / name)[0] for name in roots}


def fixture_verify(fixture):
    fixture = Path(fixture)
    manifest = read_json(fixture / 'manifest.json')
    body = {k: v for k, v in manifest.items() if k != 'fixture_sha256'}
    if manifest['fixture_sha256'] != digest(packed(body)):
        raise ValueError('fixture manifest fingerprint mismatch')
    for case in manifest['cases']:
        if case_fingerprint(fixture / case['id']) != case['files']:
            raise ValueError('fixture content mismatch: ' + case['id'])
    return manifest


def prepare(source, output, seeds, planners, repetitions=1, profile='reference',
            simulator_seed=0, planner_seed=0, timeout=360, dashed=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError('seeds must be nonempty and unique')
    if len(set(planners)) != len(planners) or len(planners) < 2:
        raise ValueError('supply at least two distinct planner names')
    if repetitions < 1 or timeout <= 0:
        raise ValueError('repetitions and executor timeout must be positive')
    if profile not in ('reference', 'legacy', 'schematic', 'historical'):
        raise ValueError('unknown profile')
    initial_source = source_fingerprint(source)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema=SCHEMA, profile=profile, source=initial_source,
                    timeout_s=timeout, dashed=dashed, planners=planners, cases=[], attempts=[])
    for seed in seeds:
        case_id = f'{profile}-{seed}'
        case_dir = output / case_id
        case_dir.mkdir()
        worlds = case_dir / 'worlds'
        invoke(source, ['generate_course.py', '--seed', str(seed), '--profile', profile,
                        '--output', str(worlds), *(['--dashed'] if dashed else [])], case_dir / 'generate.log')
        invoke(source, ['prepare.py', str(worlds)], case_dir / 'prepare.log')
        bind_robot_assets(source / 'robot.pilot.sdf', worlds / 'active.sdf')
        (case_dir / 'course').mkdir()
        (case_dir / 'public').mkdir()
        for name in ('truth.json', 'mission.json'):
            shutil.copy2(worlds / name, case_dir / 'course' / name)
        public_packet(source, worlds / 'mission.json', case_dir / 'public/mission.json')
        assets = Assets(worlds / 'assets')
        # Explicitly include robot dependencies even if the assembled world has
        # removed an unused robot asset. This pins the actual preparer input.
        assets.process(source / 'robot.pilot.sdf', case_dir / 'robot.pilot.sdf')
        for name in ('world.sdf', 'active.sdf'):
            assets.process(worlds / name, worlds / name)
        case = dict(id=case_id, seed=seed, files=case_fingerprint(case_dir))
        case['sha256'] = digest(packed(case))
        manifest['cases'].append(case)
    sequence = 0
    for case_index, case in enumerate(manifest['cases']):
        for rep in range(repetitions):
            offset = (case_index + rep) % len(planners)
            order = planners[offset:] + planners[:offset]
            for planner in order:
                sequence += 1
                manifest['attempts'].append(dict(id=f'attempt-{sequence:05d}', case=case['id'],
                    case_sha256=case['sha256'], planner=planner, repetition=rep,
                    simulator_seed=simulator_seed + rep, planner_seed=planner_seed + rep,
                    order=sequence, timeout_s=timeout))
    if initial_source != source_fingerprint(source):
        raise ValueError('source changed during preparation; retain failed output, prepare a new ID')
    manifest['fixture_sha256'] = digest(packed(manifest))
    write_json(output / 'manifest.json', manifest)
    return manifest


def prepare_run(fixture, attempt_id, output):
    fixture, output = Path(fixture).resolve(), Path(output).resolve()
    manifest = fixture_verify(fixture)
    attempt = next((a for a in manifest['attempts'] if a['id'] == attempt_id), None)
    if attempt is None:
        raise ValueError('unknown scheduled attempt')
    output.mkdir(parents=True, exist_ok=False)
    case_dir = fixture / attempt['case']
    for name in ('course', 'worlds', 'public'):
        shutil.copytree(case_dir / name, output / name)
    shutil.copy2(case_dir / 'robot.pilot.sdf', output / 'robot.pilot.sdf')
    (output / 'control').mkdir()
    shutil.copy2(output / 'public/mission.json', output / 'control/mission.json')
    write_json(output / 'attempt.json', dict(attempt=attempt,
               fixture_sha256=manifest['fixture_sha256'], source_sha256=manifest['source']['sha256']))
    return attempt


def finite_time(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def summarize(manifest, rows):
    pairs = []
    for index, left in enumerate(manifest['planners']):
        for right in manifest['planners'][index + 1:]:
            diffs = []
            navigation_diffs = []
            for case in manifest['cases']:
                reps = sorted({a['repetition'] for a in manifest['attempts'] if a['case'] == case['id']})
                for rep in reps:
                    group = {r['attempt']['planner']: r for r in rows if r['attempt']['case'] == case['id'] and r['attempt']['repetition'] == rep}
                    a, b = group.get(left), group.get(right)
                    if (a and b and all(row['status'] in ('clean','failed') and row.get('navigation_finish')
                                        for row in (a, b))):
                        navigation_diffs.append(dict(case=case['id'], repetition=rep,
                            simulator_s=a['navigation_simulator_s'] - b['navigation_simulator_s'],
                            wall_s=a['navigation_wall_s'] - b['navigation_wall_s']))
                    if a and b and a['status'] == b['status'] == 'clean':
                        diffs.append(dict(case=case['id'], repetition=rep,
                            simulator_s=a['simulator_s'] - b['simulator_s'],
                            wall_s=a['wall_s'] - b['wall_s']))
            pairs.append(dict(left=left, right=right, difference='left minus right',
                clean_pairs=len(diffs), differences=diffs,
                clean_navigation_pairs=len(navigation_diffs), navigation_differences=navigation_diffs,
                mean_simulator_s=sum(v['simulator_s'] for v in diffs) / len(diffs) if diffs else None,
                mean_wall_s=sum(v['wall_s'] for v in diffs) / len(diffs) if diffs else None))
    totals = {}
    for planner in manifest['planners']:
        selected = [r for r in rows if r['attempt']['planner'] == planner]
        counts = {status: sum(r['status'] == status for r in selected) for status in ('clean', 'failed', 'missing', 'invalid', 'input_mismatch')}
        totals[planner] = dict(scheduled=len(selected), counts=counts,
                              clean_navigation_finishes=sum(r['status'] in ('clean','failed') and bool(r.get('navigation_finish')) for r in selected),
                              clean_completion_rate=counts['clean'] / len(selected) if selected else None)
    return dict(schema=SCHEMA, fixture_sha256=manifest['fixture_sha256'], totals=totals, pairs=pairs, runs=rows)


def score(source, fixture, runs, output):
    source, fixture, runs, output = map(Path, (source, fixture, runs, output))
    manifest = fixture_verify(fixture)
    if source_fingerprint(source) != manifest['source']:
        raise ValueError('scorer/source fingerprint differs from frozen fixture')
    output.mkdir(parents=True, exist_ok=False)
    expected = {a['id'] for a in manifest['attempts']}
    unexpected = sorted(p.name for p in runs.iterdir() if p.is_dir() and p.name not in expected) if runs.exists() else []
    rows = []
    for attempt in manifest['attempts']:
        directory = runs / attempt['id']
        row = dict(attempt=attempt, status='missing')
        rows.append(row)
        if not directory.is_dir():
            continue
        try:
            receipt = read_json(directory / 'attempt.json')
            if receipt != dict(attempt=attempt, fixture_sha256=manifest['fixture_sha256'], source_sha256=manifest['source']['sha256']):
                raise ValueError('attempt receipt mismatch')
            expected_case = next(c for c in manifest['cases'] if c['id'] == attempt['case'])
            if case_fingerprint(directory) != expected_case['files']:
                raise ValueError('world/course/robot/bridge/public mission mismatch')
            if read_json(directory / 'control/mission.json') != read_json(directory / 'public/mission.json'):
                raise ValueError('adapter mission differs from public GPS mission')
            adapter = read_json(directory / 'adapter.json')
            for key in ('planner_revision', 'executor_build', 'simulator_build', 'config_sha256', 'launch_config_sha256'):
                if not isinstance(adapter.get(key), str) or not adapter[key].strip():
                    raise ValueError('missing adapter provenance: ' + key)
            if not re.fullmatch('[0-9a-f]{64}', adapter['config_sha256']):
                raise ValueError('config_sha256 must be a SHA-256 hex digest')
            if digest((directory / 'control/planner-config').read_bytes()) != adapter['config_sha256']:
                raise ValueError('planner config fingerprint mismatch')
            if digest((directory / 'launch-config.json').read_bytes()) != adapter['launch_config_sha256']:
                raise ValueError('launch config fingerprint mismatch')
            execution = read_json(directory / 'execution.json')
            if execution.get('status') not in ('completed', 'failed', 'timeout', 'invalid_capture'):
                raise ValueError('invalid execution status')
            row['execution'] = execution
            row['adapter'] = adapter
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
            row.update(status='input_mismatch', reason=str(error))
            continue
        if execution['status'] == 'invalid_capture':
            row.update(status='invalid', reason=execution.get('reason', 'invalid capture'))
            continue
        result_path = output / (attempt['id'] + '.judge.json')
        try:
            invoke(source, ['judge_run.py', str(directory.resolve()), str(result_path.resolve())], output / (attempt['id'] + '.judge.log'))
            result = read_json(result_path)
            row['judge'] = result
            sim = result.get('course', {}).get('elapsed_s')
            wall = result.get('measured', {}).get('elapsed_wall')
            gates = result.get('gates', {})
            row['failed_gates'] = sorted(k for k, v in gates.items() if v is not True)
            if result.get('course_outcomes', {}).get('clean_navigation_finish') is True:
                if not finite_time(sim) or not finite_time(wall):
                    raise ValueError('navigation finish lacks valid paired times')
                row.update(navigation_finish=True, navigation_simulator_s=sim, navigation_wall_s=wall)
            if result.get('clean_pass') is True and execution['status'] == 'completed':
                if not gates or not all(v is True for v in gates.values()) or not finite_time(sim) or not finite_time(wall):
                    raise ValueError('clean judge result lacks valid gates/paired times')
                row.update(status='clean', simulator_s=sim, wall_s=wall)
            else:
                row.update(status='failed', reason=result.get('reason', 'independent judge gates failed'))
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
            row.update(status='failed' if execution['status'] in ('failed', 'timeout') else 'invalid',
                       reason=str(error), missing_judge_evidence=True)
    # All scheduled runs of a planner use frozen settings; all runs share one
    # executor/launch allocation. Exclude every conflicting run, not an arbitrary
    # first winner, so directory order cannot choose the accepted baseline.
    proven = [r for r in rows if 'adapter' in r and r['status'] != 'input_mismatch']
    common_keys = ('executor_build', 'simulator_build', 'launch_config_sha256')
    common_drift = any(len({r['adapter'][k] for r in proven}) > 1 for k in common_keys)
    for planner in manifest['planners']:
        selected = [r for r in proven if r['attempt']['planner'] == planner]
        planner_drift = any(len({r['adapter'][k] for r in selected}) > 1
                            for k in ('planner_revision', 'config_sha256'))
        if common_drift or planner_drift:
            for r in selected:
                r.update(status='input_mismatch', reason='executor or frozen planner configuration drift')
    if source_fingerprint(source) != manifest['source']:
        raise ValueError('source changed while scoring; retain output and retry under a new ID')
    report = summarize(manifest, rows)
    report['unexpected_run_directories'] = unexpected
    write_json(output / 'summary.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent,
                        help='directory containing generator, prepare.py, judge_run.py')
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--output', required=True, type=Path)
    prep.add_argument('--seeds', nargs='+', required=True, type=int)
    prep.add_argument('--planners', nargs='+', required=True)
    prep.add_argument('--profile', choices=['reference', 'legacy', 'schematic', 'historical'], default='reference')
    prep.add_argument('--repetitions', type=int, default=1)
    prep.add_argument('--simulator-seed', type=int, default=0)
    prep.add_argument('--planner-seed', type=int, default=0)
    prep.add_argument('--dashed', action='store_true', help='Matched marking sensitivity case')
    prep.add_argument('--timeout', type=int, default=360)
    run = sub.add_parser('prepare-run')
    run.add_argument('--fixture', required=True, type=Path)
    run.add_argument('--attempt', required=True)
    run.add_argument('--output', required=True, type=Path)
    check = sub.add_parser('verify')
    check.add_argument('--fixture', required=True, type=Path)
    scoring = sub.add_parser('score')
    scoring.add_argument('--fixture', required=True, type=Path)
    scoring.add_argument('--runs', required=True, type=Path)
    scoring.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare':
            prepare(args.source, args.output, args.seeds, args.planners, args.repetitions,
                    args.profile, args.simulator_seed, args.planner_seed, args.timeout, args.dashed)
        elif args.command == 'prepare-run':
            prepare_run(args.fixture, args.attempt, args.output)
        elif args.command == 'verify':
            fixture_verify(args.fixture)
        else:
            score(args.source, args.fixture, args.runs, args.output)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        parser.exit(2, str(error) + '\n')
    print(args.command + ': complete')


if __name__ == '__main__':
    main()
