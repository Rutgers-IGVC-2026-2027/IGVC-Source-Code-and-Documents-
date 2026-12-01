"""Both saved-map launch paths must respect installed YAML and explicit overrides."""

import importlib.util
from pathlib import Path

import pytest
import yaml

launch = pytest.importorskip("launch")
pytest.importorskip("launch_ros")
from launch.actions import DeclareLaunchArgument, OpaqueFunction  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("entry", ["astar_controller", "robot_sim"])
@pytest.mark.parametrize("override", [None, "0.45"])
def test_controller_speed_parameter_precedence(entry, override, monkeypatch):
    path = ROOT / f"sim/gazebo/igvc_blender_course/launch/{entry}.launch.py"
    spec = importlib.util.spec_from_file_location(entry, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    definitions = []
    real_node = module.Node

    def record_node(**kwargs):
        if kwargs.get("name") == "astar_controller":
            definitions.append(kwargs["parameters"])
        return real_node(**kwargs)

    monkeypatch.setattr(module, "Node", record_node)
    context = launch.LaunchContext()
    context.launch_configurations.update(navigation="true", ramp="false")
    if override is not None:
        context.launch_configurations["max_speed"] = override
    for action in module.generate_launch_description().entities:
        if isinstance(action, (DeclareLaunchArgument, OpaqueFunction)):
            action.execute(context)

    (parameters,) = definitions
    assert (
        yaml.safe_load(Path(parameters[0]).read_text())["astar_controller"]["ros__parameters"][
            "max_speed"
        ]
        > 0
    )
    speed_overrides = [p["max_speed"] for p in parameters[1:] if "max_speed" in p]
    assert speed_overrides == ([] if override is None else [float(override)])
