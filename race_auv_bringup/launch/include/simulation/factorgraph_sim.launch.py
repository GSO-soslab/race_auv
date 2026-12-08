"""Simulation: the factor-graph tag detectors and race_auv_factorgraph.

The simulation counterpart of tag_factorgraph_detection.launch.py plus
factorgraph.launch.py (the vehicle's, via bringup_camera_tag_factorgraph.launch.py):
the same nodes, names and topics, with the simulation configs from
config/simulation/:

* one race_auv_camera_tag_factorgraph ``tag_detector_node`` per camera, named
  ``tag_detector`` in the camera's namespace, on the Stonefish images
  (params: config/station_tags.yaml, then config/simulation/tag_factorgraph_detector.yaml);
* ``race_auv_factorgraph`` as /race_auv/race_auv_factorgraph
  (params: config/station_tags.yaml, then config/simulation/race_auv_factorgraph.yaml).

Outputs: the AUV pose in race_auv/odom_graph (~/odometry), the station
(~/dock_state, ~/dock_pose) and the TF frames; see
race_auv_factorgraph/docs/ROS_INTERFACE.md.

No start-up delays are needed, unlike on the vehicle (where the camera
drivers must open their devices first): the detectors simply wait for
images, and race_auv_factorgraph waits for the detectors' latched
camera_info.

Launch argument ``cameras`` (comma-separated, default ``cam_front,cam_down``)
picks which detectors run. Whether race_auv_factorgraph *uses* a camera is set
in config/simulation/race_auv_factorgraph.yaml.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    config_dir = os.path.join(get_package_share_directory('race_auv_bringup'), 'config')
    # The station's tag list first (shared by the detector and the graph), then each node's own.
    station_tags = os.path.join(config_dir, 'station_tags.yaml')
    detector_params = [station_tags,
                       os.path.join(config_dir, 'simulation', 'tag_factorgraph_detector.yaml')]
    graph_params = [station_tags,
                    os.path.join(config_dir, 'simulation', 'race_auv_factorgraph.yaml')]

    cameras = [c.strip() for c in LaunchConfiguration('cameras').perform(context).split(',')
               if c.strip()]
    detectors = [
        Node(
            package='race_auv_camera_tag_factorgraph',
            executable='tag_detector_node',
            name='tag_detector',
            namespace=camera,
            output='screen',
            parameters=detector_params,
        )
        for camera in cameras
    ]
    graph = Node(
        package='race_auv_factorgraph',
        executable='factorgraph_node',
        namespace='race_auv',
        name='race_auv_factorgraph',
        output='screen',
        parameters=graph_params,
    )
    return detectors + [graph]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('cameras', default_value='cam_front,cam_down',
                              description='comma-separated cameras to run a tag detector for'),
        OpaqueFunction(function=_nodes),
    ])
