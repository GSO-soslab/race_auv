import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    """Bring up the two cameras, the factor-graph tag detectors, and the factor graph.

    The cameras (multi_camera.launch.py), one race_auv_camera_tag_factorgraph
    detector per camera (publishing on /<camera>/apriltag_detection/...), and
    the race_auv_factorgraph node that turns the corners and the EKF odometry
    into the station pose and the drift-corrected AUV pose.
    Simulation counterpart: include/simulation/factorgraph_sim.launch.py.
    """
    include_dir = os.path.join(
        get_package_share_directory('race_auv_bringup'), 'launch', 'include'
    )

    def include(name):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(include_dir, name))
        )

    return LaunchDescription([
        include('multi_camera.launch.py'),
        # Give the camera drivers a few seconds to open the devices and
        # start publishing before the detectors subscribe.
        TimerAction(period=5.0, actions=[include('tag_factorgraph_detection.launch.py')]),
        # The factor graph last, once the detectors are up (their camera_info
        # is latched, so it is received even if it was published earlier).
        TimerAction(period=12.0, actions=[include('factorgraph.launch.py')]),
    ])
