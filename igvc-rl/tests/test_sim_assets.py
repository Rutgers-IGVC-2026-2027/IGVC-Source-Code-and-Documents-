"""Static asset contracts only; no ROS, Gazebo, Blender or optional XML packages."""

import ast
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "sim/gazebo/igvc_blender_course"


def test_asset_inventory_and_manifest():
    manifest = json.loads((ROOT / "docs/migration_manifest.json").read_text())
    assert len(list((PKG / "models").rglob("*.obj"))) == 73
    assert manifest["counts"]["obj_meshes"] == 73
    assert manifest["counts"]["imported_files"] == len(manifest["files"])
    # The migration ledger records import-time bytes. These two build files
    # subsequently gained the team LiDAR detector and ROS dependencies.
    integrated_hashes = {
        PKG / "CMakeLists.txt": "162d8b32677733b721153f2bf108d23786f65b3781fec174b8140a07ce241e0e",
        PKG / "package.xml": "e72080423b4e8c79323b19660bd9bd8e4cd47a60251a392ac109f85535f8285e",
    }
    for item in manifest["files"]:
        path = ROOT / item["destination"]
        assert path.is_file()
        expected = integrated_hashes.get(path, item["final_sha256"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
        assert len(item["original_sha256"]) == 64
        assert (item["original_sha256"] != item["final_sha256"]) == bool(item["modifications"])
    for name in ["metadata.json", "geometry.json", "course-report.json", "render-config.json"]:
        json.loads((ROOT / "sim/fixtures/course_6200" / name).read_text())
    assert len(list((ROOT / "sim/fixtures/course_6200").glob("source-generate*.py"))) == 2


def test_physical_robot():
    model = ET.parse(ROOT / "robot/description/igvc_robot.sdf").getroot().find("model")
    assert model.findtext("static") == "false"
    links = model.findall("link")
    assert len(links) == 5
    assert sum(float(link.findtext("inertial/mass")) for link in links) == 50
    assert model.findtext("link[@name='base_link']/collision/geometry/box/size").split() == [
        ".90",
        ".60",
        ".22",
    ]
    positions = []
    for link in links:
        for field in ["ixx", "iyy", "izz"]:
            assert float(link.findtext("inertial/inertia/" + field)) > 0
        if not link.get("name").endswith("_wheel"):
            continue
        positions.append([float(v) for v in link.findtext("pose").split()[:3]])
        for kind in ["visual", "collision"]:
            assert float(link.findtext(kind + "/geometry/cylinder/radius")) == 0.14
            assert float(link.findtext(kind + "/geometry/cylinder/length")) == 0.08
            roll = float(link.findtext(kind + "/pose").split()[3])
            assert math.isclose(abs(math.sin(roll)), 1)
        assert math.isclose(float(link.findtext("inertial/inertia/iyy")), 2 * 0.14**2 / 2)
    assert max(p[0] for p in positions) - min(p[0] for p in positions) == 0.5
    assert math.isclose(max(p[1] for p in positions) - min(p[1] for p in positions) + 0.08, 0.74)
    joints = model.findall("joint")
    assert len(joints) == 4
    assert all(j.get("type") == "revolute" and j.findtext("axis/xyz") == "0 1 0" for j in joints)
    drive = model.find("plugin")
    assert len(drive.findall("left_joint")) == len(drive.findall("right_joint")) == 2
    expected = {
        "wheel_separation": 0.66,
        "wheel_radius": 0.14,
        "max_linear_velocity": 1.5,
        "min_linear_velocity": -0.3,
        "min_angular_velocity": -1.5,
        "max_angular_velocity": 1.5,
        "min_linear_acceleration": -1.2,
        "max_linear_acceleration": 0.8,
        "max_angular_acceleration": 2,
    }
    for field, value in expected.items():
        assert float(drive.findtext(field)) == value
    urdf = ET.parse(ROOT / "robot/description/igvc_robot.urdf.xacro").getroot()
    assert sum(float(m.get("value")) for m in urdf.findall("link/inertial/mass")) == 50
    assert len(urdf.findall("joint[@type='continuous']")) == 4
    for joint in urdf.findall("joint[@type='continuous']"):
        assert joint.find("axis").get("xyz") == "0 1 0"


def test_sensors_world_and_installs():
    model = ET.parse(ROOT / "robot/description/igvc_robot.sdf").getroot().find("model")
    camera = model.find("link/sensor[@type='camera']")
    assert camera.findtext("topic") == "/camera/image"
    assert camera.findtext("pose").split()[4] == ".0934"
    assert camera.findtext("camera/image/width") == "640"
    assert camera.findtext("camera/image/height") == "360"
    assert camera.findtext("camera/image/format") == "R8G8B8"
    assert float(camera.findtext("camera/horizontal_fov")) == 1.371
    lidar = model.find("link/sensor[@type='gpu_lidar']")
    assert lidar.findtext("topic") == "/lidar"
    assert lidar.findtext("update_rate") == "10"
    assert lidar.findtext("lidar/scan/horizontal/samples") == "640"
    assert lidar.findtext("lidar/scan/vertical/samples") == "32"
    assert math.isclose(float(lidar.findtext("lidar/scan/vertical/min_angle")), -math.pi / 6)
    assert math.isclose(float(lidar.findtext("lidar/scan/vertical/max_angle")), math.pi / 12)
    assert float(lidar.findtext("lidar/range/min")) == 0.1
    assert float(lidar.findtext("lidar/range/max")) == 20
    world = ET.parse(PKG / "worlds/igvc_6200.sdf").getroot().find("world")
    assert world.find("plugin[@name='gz::sim::systems::Sensors']/render_engine").text == "ogre2"
    cmake = (PKG / "CMakeLists.txt").read_text()
    assert (
        "install(DIRECTORY models worlds launch config DESTINATION share/${PROJECT_NAME})" in cmake
    )
    assert (
        "install(DIRECTORY ../../../robot/description DESTINATION share/${PROJECT_NAME})" in cmake
    )
    assert "install(PROGRAMS verify_target.sh DESTINATION lib/${PROJECT_NAME})" in cmake
    bridge = (PKG / "config/robot_bridge.yaml").read_text()
    for topic in ["/clock", "/cmd_vel", "/odom", "/lidar/points", "/camera/image"]:
        assert "ros_topic_name: " + topic + "\n" in bridge
        assert "gz_topic_name: " + topic + "\n" in bridge
    assert bridge.count("direction: ROS_TO_GZ") == 1
    assert bridge.count("direction: GZ_TO_ROS") == 8
    assert "ros_topic_name: /camera/camera_info\n" in bridge
    assert "ros_topic_name: /ground_truth/odom\n" in bridge
    ground_truth = model.find("plugin[@name='gz::sim::systems::OdometryPublisher']")
    assert ground_truth.findtext("odom_frame") == "world"
    assert ground_truth.findtext("odom_topic") == "/ground_truth/odom"
    launch = PKG / "launch/robot_sim.launch.py"
    compile(launch.read_text(), str(launch), "exec")
    tree = ast.parse(launch.read_text())
    constants = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)]
    assert "create" in constants and "GZ_SIM_RESOURCE_PATH" in constants
    for path in PKG.rglob("*.sdf"):
        ET.parse(path)


def test_lidar_frames_and_rviz_contract():
    model = ET.parse(ROOT / "robot/description/igvc_robot.sdf").getroot().find("model")
    base = model.find("link[@name='base_link']")
    lidar = base.find("sensor[@type='gpu_lidar']")
    urdf = ET.parse(ROOT / "robot/description/igvc_robot.urdf.xacro").getroot()
    urdf_lidar = urdf.find("gazebo/sensor[@type='gpu_lidar']")
    for field in (
        "pose", "topic", "gz_frame_id", "lidar/scan/horizontal/samples",
        "lidar/scan/vertical/samples", "lidar/scan/vertical/min_angle",
        "lidar/scan/vertical/max_angle",
    ):
        assert lidar.findtext(field) == urdf_lidar.findtext(field)
    ground_truth = model.find("plugin[@name='gz::sim::systems::OdometryPublisher']")
    assert ground_truth.findtext("dimensions") == "3"
    assert ground_truth.findtext("xyz_offset").split() == base.findtext("pose").split()[:3]
    mount = urdf.find("joint[@name='lidar_joint']/origin").get("xyz")
    assert list(map(float, mount.split())) == list(map(float, lidar.findtext("pose").split()[:3]))
    bridge = {
        entry["ros_topic_name"]: entry
        for entry in yaml.safe_load((PKG / "config/robot_bridge.yaml").read_text())
    }
    cloud = bridge["/lidar/points"]
    assert cloud["gz_topic_name"] == lidar.findtext("topic") + "/points"
    assert cloud["ros_type_name"] == "sensor_msgs/msg/PointCloud2"
    assert cloud["gz_type_name"] == "gz.msgs.PointCloudPacked"
    assert cloud["qos_profile"] == "SENSOR_DATA"
    assert bridge["/tf"]["gz_topic_name"] == ground_truth.findtext("tf_topic")
    rviz = yaml.safe_load((PKG / "config/lidar.rviz").read_text())["Visualization Manager"]
    assert rviz["Global Options"]["Fixed Frame"] == "world"
    display = next(d for d in rviz["Displays"] if d["Class"] == "rviz_default_plugins/PointCloud2")
    assert display["Topic"]["Value"] == "/lidar/points"
    assert display["Topic"]["Reliability Policy"] == "Best Effort"
    robot = yaml.safe_load((ROOT / "configs/robot/provisional_skid_steer.yaml").read_text())
    assert robot["lidar"]["vertical_samples"] == 32
    assert robot["lidar"]["mount_height"] == (
        float(base.findtext("pose").split()[2]) + float(lidar.findtext("pose").split()[2])
    )


def test_obstacle_launch_and_rviz_contract():
    config = yaml.safe_load((PKG / "config/obstacle_detector.yaml").read_text())
    params = config["obstacle_detector"]["ros__parameters"]
    assert params["input_topic"] == "/lidar/points"
    assert params["target_frame"] == "base_link"
    assert params["height_axis"] == "z"
    assert params["min_height_m"] == -0.2
    assert params["max_distance_m"] == 8.0
    assert params["dbscan_min_samples"] == 5
    displays = yaml.safe_load((PKG / "config/lidar.rviz").read_text())["Visualization Manager"]["Displays"]
    clouds = {d["Topic"]["Value"]: d for d in displays if d["Class"].endswith("/PointCloud2")}
    assert clouds["/obstacles/clusters"]["Color Transformer"] == "RGB8"
    assert clouds["/obstacles/clusters"]["Topic"]["Reliability Policy"] == "Best Effort"
    markers = next(d for d in displays if d["Class"].endswith("/MarkerArray"))
    assert markers["Topic"]["Value"] == "/obstacles/markers"
    cmake = (PKG / "CMakeLists.txt").read_text()
    assert "obstacle_detector_compat.py" in cmake and "RENAME obstacle_detector.py" in cmake
    assert '"${ROBOT_SOURCE_DIR}/ros/cpp/obstacle_detector_node.cpp"' in cmake
    assert (ROOT / "src/igvc_rl/perception/cpp/obstacle_detection.cpp").is_file()
    assert not list((PKG / "src").glob("*.cpp"))
    for name in ("robot_sim.launch.py", "obstacles.launch.py"):
        path = PKG / "launch" / name
        compile(path.read_text(), str(path), "exec")
        assert 'executable="obstacle_detector"' in path.read_text()
