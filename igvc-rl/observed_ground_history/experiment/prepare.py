"""Assemble a generated world and the Rutgers simulated robot, keeping judge assets separate."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
def build(directory,spawn_pose=None):
    src = (directory / 'world.sdf').read_text()
    assert '<!-- ROBOT -->' in src
    robot = ET.parse(HERE / 'robot.pilot.sdf').getroot().find('model')
    base = robot.find("link[@name='base_link']")
    base.find("sensor[@name='camera']/update_rate").text = '30'
    for contact in robot.findall(".//sensor[@type='contact']"):
        rate=contact.find('update_rate')
        if rate is None: rate=ET.SubElement(contact,'update_rate')
        rate.text='50'
    spot = ET.SubElement(robot,'pose')
    spot.text='0 0 0.012 0 0 0' if spawn_pose is None else '%f %f .012 0 0 %f' % tuple(spawn_pose)
    base.append(ET.fromstring("""<sensor name="gnss" type="navsat"><always_on>true</always_on><update_rate>10</update_rate><topic>/onboard/gps</topic><navsat><position_sensing><horizontal><noise type="gaussian"><mean>0</mean><stddev>0.0000011</stddev></noise></horizontal><vertical><noise type="gaussian"><mean>0</mean><stddev>0.20</stddev></noise></vertical></position_sensing></navsat></sensor>"""))
    tree = ET.fromstring(src.replace('<!-- ROBOT -->',ET.tostring(robot,encoding='unicode')))
    world = tree.find('world')
    world.find('physics/max_step_size').text='0.003333333'
    world.find('physics/real_time_factor').text='1.06'
    for name in ['Imu','NavSat','Contact']:
        if not any(p.get('name','').endswith('::'+name) for p in world.findall('plugin')):
            ET.SubElement(world,'plugin',{'filename':'gz-sim-'+name.lower()+'-system','name':'gz::sim::systems::'+name})
    if world.find('spherical_coordinates') is None:
        world.append(ET.fromstring('<spherical_coordinates><surface_model>EARTH_WGS84</surface_model><world_frame_orientation>ENU</world_frame_orientation><latitude_deg>42</latitude_deg><longitude_deg>-83</longitude_deg><elevation>0</elevation><heading_deg>0</heading_deg></spherical_coordinates>'))
    ET.ElementTree(tree).write(directory/'active.sdf',encoding='utf-8',xml_declaration=True)
    sensors=[('/clock','rosgraph_msgs/msg/Clock','Clock'),('/camera/image','sensor_msgs/msg/Image','Image'),('/lidar/points','sensor_msgs/msg/PointCloud2','PointCloudPacked'),('/onboard/gps','sensor_msgs/msg/NavSatFix','NavSat'),('/igvc/imu','sensor_msgs/msg/Imu','IMU'),('/ground_truth/odom','nav_msgs/msg/Odometry','Odometry'),('/odom','nav_msgs/msg/Odometry','Odometry')]
    sensors += [(f'/evaluation/contact/{k}_collision','ros_gz_interfaces/msg/Contacts','Contacts') for k in ['chassis','payload','front_left','front_right','rear_left','rear_right']]
    bridge=[dict(ros_topic_name=t,gz_topic_name=t,ros_type_name=r,gz_type_name='gz.msgs.'+g,direction='GZ_TO_ROS') for t,r,g in sensors]
    bridge[0]['gz_topic_name']='/world/course/clock'
    for item in bridge: item['qos_profile']='CLOCK' if item['ros_topic_name']=='/clock' else 'SENSOR_DATA'
    bridge.append(dict(ros_topic_name='/cmd_vel',gz_topic_name='/cmd_vel',ros_type_name='geometry_msgs/msg/Twist',gz_type_name='gz.msgs.Twist',direction='ROS_TO_GZ'))
    (directory/'bridge.yaml').write_text(yaml.safe_dump(bridge))

if __name__ == '__main__':
    build(Path(sys.argv[1]))
