"""Qualification CLI: strict public schema and optional private judge agreement."""
import argparse,hashlib,json,sys
from pathlib import Path
from mission_pairs import canonical_pairs,load_pairs

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mission',type=Path)
    parser.add_argument('--course-mission',type=Path,help='Evaluator-only expected private course mission')
    args=parser.parse_args()
    try:
        payload=args.mission.read_bytes();packet=load_pairs(payload.decode())
        original=json.loads(payload)
        if original!=packet:raise ValueError('emitted pair members must be in canonical coordinate order')
        if args.course_mission:
            targets=json.loads(args.course_mission.read_text())['targets']
            point=lambda p:{key:p[key] for key in ('latitude_deg','longitude_deg')}
            expected=canonical_pairs(dict(endpoints=[point(targets[0]),point(targets[3])],inner=[point(targets[1]),point(targets[2])]))
            if packet!=expected:raise ValueError('public pairs disagree with private judge pairs')
        print(json.dumps(dict(valid=True,schema='igvc-mission-two-unordered-pairs-v1',sha256=hashlib.sha256(payload).hexdigest(),canonical_member_order=True,private_pairs_match=True if args.course_mission else None),sort_keys=True))
        return 0
    except (OSError,UnicodeError,ValueError,TypeError,KeyError,IndexError) as error:
        print(json.dumps(dict(valid=False,error=str(error))),file=sys.stderr);return 1
if __name__=='__main__':raise SystemExit(main())
