"""Launch only native CMU terrainAnalysis and localPlanner; no command publisher."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    shared = [
        ('/state_estimation', '/benchmark/pose'),
        ('/registered_scan', '/benchmark/cloud_registered'),
        ('/joy', '/benchmark/cmu/joy'),
    ]
    # ASSUMPTION (tunable; benchmark integration): require explicit footprint and obstacle-height ceiling.
    args = [DeclareLaunchArgument(n) for n in
            ('path_folder', 'vehicle_length', 'vehicle_width', 'vehicle_height')]
    # ASSUMPTION (tunable; shared benchmark contract): plan at 1.2 m/s without altering actuators.
    args.append(DeclareLaunchArgument('speed', default_value='1.2'))
    # ASSUMPTION (tunable; parent owns clock): live Gazebo runs use its clock; fixture uses wall time.
    args.append(DeclareLaunchArgument('use_sim_time', default_value='true'))
    def number(key):
        return ParameterValue(LaunchConfiguration(key), value_type=float)
    clock = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    terrain = {
        'use_sim_time': clock,
        # ASSUMPTION (tunable; odom is base_link): height filters reference the supplied body pose.
        'vehicleHeight': number('vehicle_height'),
        # ASSUMPTION (tunable; upstream launch): keep ground samples 1.5 m below body origin.
        'minRelZ': -1.5,
        # ASSUMPTION (tunable; upstream launch): retain its 5 cm scan sampling and one-second decay.
        'scanVoxelSize': 0.05, 'decayTime': 1.0,
        # ASSUMPTION (tunable; synthetic fixture has no dynamic returns): disable dynamic clearing.
        'clearDyObs': False,
        # ASSUMPTION (pilot body origin; snapshot 1475318): disable the lidar-height near override that marks flat ground as 1 m obstacles.
        'nearObstacle': False,
        # ASSUMPTION (tunable; base_link origin): include obstacle points above the body origin.
        'maxRelZ': 2.0,
    }
    planner = {
        'use_sim_time': clock,
        'pathFolder': ParameterValue(LaunchConfiguration('path_folder'), value_type=str),
        'vehicleLength': number('vehicle_length'), 'vehicleWidth': number('vehicle_width'),
        # ASSUMPTION (tunable; body origin odometry): no extra sensor-to-body XY displacement.
        'sensorOffsetX': 0.0, 'sensorOffsetY': 0.0,
        # ASSUMPTION (tunable; shared forward-only actuator): disable reverse and mecanum goal mode.
        'twoWayDrive': False, 'omniDirGoalThre': -1.0,
        # ASSUMPTION (tunable; genuine terrain pipeline): use native terrain heights and collision test.
        'useTerrainAnalysis': True, 'checkObstacle': True,
        # ASSUMPTION (tunable; upstream planner defaults): 20 cm obstacle threshold, no cost weighting.
        'obstacleHeightThre': 0.2, 'useCost': False,
        # ASSUMPTION (tunable; benchmark public goals): operate autonomously at explicit shared speed.
        'autonomyMode': True, 'maxSpeed': number('speed'), 'autonomySpeed': number('speed'),
        # ASSUMPTION (tunable; parent owns goal sequencing): do not pause changes of goal direction.
        'freezeTime': 0.0,
    }
    return LaunchDescription(args + [
        Node(package='terrain_analysis', executable='terrainAnalysis', name='terrainAnalysis',
             output='screen', parameters=[terrain], remappings=shared + [
                 ('/terrain_map', '/benchmark/cmu/terrain'),
                 ('/map_clearing', '/benchmark/cmu/map_clearing')]),
        Node(package='local_planner', executable='localPlanner', name='localPlanner',
             output='screen', parameters=[planner], remappings=shared + [
                 ('/terrain_map', '/benchmark/cmu/terrain'),
                 ('/way_point', '/benchmark/goal'), ('/path', '/benchmark/cmu_path'),
                 ('/navigation_boundary', '/benchmark/cmu/boundary'),
                 ('/added_obstacles', '/benchmark/cmu/added_obstacles'),
                 ('/check_obstacle', '/benchmark/cmu/check_obstacle'),
                 ('/speed', '/benchmark/cmu/speed'), ('/slow_down', '/benchmark/cmu/slow_down'),
                 ('/surrounding_block', '/benchmark/cmu/surrounding_block'),
                 ('/free_paths', '/benchmark/cmu/free_paths')]),
    ])
