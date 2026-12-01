"""Judge-only creation of a seeded world and separate GPS mission."""
import argparse
import json
from pathlib import Path

from course import mission
from mixed_course import make_field, render, overview, apply_light
from obstacle_appearance import apply as varied_obstacles
from paint_mesh import batch_visuals
from photo_field import render as outdoor_render


def generate(seed, output, profile="2027", dashed=False, *, obstacle_seed=None, nml_case="straight"):
    output.mkdir(exist_ok=False, parents=True)
    try:
        truth = make_field(seed, profile, obstacle_seed=obstacle_seed, nml_case=nml_case, dashed=dashed)
    except ValueError as error:
        try:
            rejection = json.loads(str(error))
        except json.JSONDecodeError:
            rejection = dict(seed=seed, obstacle_seed=obstacle_seed, nml_case=nml_case,
                             profile=profile, reason=str(error))
        (output / "rejection.json").write_text(json.dumps(rejection, indent=2) + "\n")
        raise
    truth["appearance"] = "photo-lot-cc0-v2"
    for name, result in [("truth.json", truth), ("mission.json", mission(truth))]:
        (output / name).write_text(json.dumps(result, indent=2) + "\n")
    world = apply_light(batch_visuals(render(truth, seed, output, outdoor_render), output), truth)
    world, _ = varied_obstacles(world, seed, output, orange_drums=profile != "legacy")
    (output / "world.sdf").write_text(world)
    (output / "overview.svg").write_text(overview(truth))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("2027", "historical-2025-2026", "reference", "schematic", "historical", "legacy"), default="2027")
    parser.add_argument("--dashed", action="store_true", help="Use the one-sided dash stress pattern")
    parser.add_argument("--obstacle-seed", type=int, help="Independent obstacle layout seed")
    parser.add_argument("--nml-case", choices=("straight", "side-change"), default="straight")
    args = parser.parse_args()
    generate(args.seed, args.output, args.profile, args.dashed, obstacle_seed=args.obstacle_seed, nml_case=args.nml_case)
