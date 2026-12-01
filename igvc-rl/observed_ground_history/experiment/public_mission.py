"""Export the controller's GPS-only input from a judge course mission."""
import argparse
import json
from pathlib import Path

from mission_pairs import canonical_pairs


def public_mission(course_mission):
    targets = course_mission['targets']
    if len(targets) != 4:
        raise ValueError('expected four judge targets')
    points = [
        {key: target[key] for key in ('latitude_deg', 'longitude_deg')}
        for target in targets
    ]
    return canonical_pairs({'endpoints': [points[0], points[3]], 'inner': points[1:3]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('course_mission', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    packet = public_mission(json.loads(args.course_mission.read_text()))
    with args.output.open('x') as stream:
        stream.write(json.dumps(packet, indent=2) + '\n')
