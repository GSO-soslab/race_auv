"""Launch race_auv_factorgraph (the docking factor graph) with the vehicle config.

Runs as /race_auv/race_auv_factorgraph. Inputs: the EKF odometry
(robot_localization on the front-seat computer, over zenoh), the DVL bottom
lock and the cameras' corner detections from tag_factorgraph_detection.launch.py.
Outputs: the AUV pose in race_auv/odom_graph (~/odometry), the station
(~/dock_state, ~/dock_pose) and the TF frames; see
race_auv_factorgraph/docs/ROS_INTERFACE.md.

Parameters: config/station_tags.yaml (shared with the tag detector), then
config/race_auv_factorgraph.yaml. The camera matrix comes from the detector's
camera_info. See bringup_camera_tag_factorgraph.launch.py for the combined bringup.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config_dir = os.path.join(get_package_share_directory('race_auv_bringup'), 'config')
    params = [os.path.join(config_dir, 'station_tags.yaml'),
              os.path.join(config_dir, 'race_auv_factorgraph.yaml')]
    return LaunchDescription([
        Node(
            package='race_auv_factorgraph',
            executable='factorgraph_node',
            namespace='race_auv',
            name='race_auv_factorgraph',
            output='screen',
            parameters=params,
        ),
    ])
