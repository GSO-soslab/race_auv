# The docking station as estimated by race_auv_factorgraph.
#
# Published on /race_auv/race_auv_factorgraph/dock_state once per keyframe,
# i.e. once per cam_front tag-detector message (5 Hz), from node start on,
# also while no tag is in view.
#
# The dock pose is expressed in odom_graph (race_auv/odom_graph), the factor
# graph's drift-corrected odom frame. The station does not move in that frame,
# so a target taken from "dock" stays valid while no tag is seen. The AUV pose
# in the same frame is /race_auv/race_auv_factorgraph/odometry (20 Hz).
# Guidance: docs/ROS_INTERFACE.md in race_auv_factorgraph.

# ---- Station estimate states (field "state") ------------------------------
# No station tag seen yet. "dock" is not valid.
uint8 NO_STATION = 0
# Station tags seen; initialization is collecting consistent views of them
# (>= 5 agreeing frames within 3 s). "dock" is not valid yet.
uint8 CANDIDATE = 1
# Station initialized. "dock" is valid and is refined with every tag seen.
# The estimator never leaves TRACKING on its own; it falls back to
# NO_STATION only if the node restarts or its optimizer has to be reset.
uint8 TRACKING = 2

# stamp: the keyframe time (the camera image stamp this estimate is for).
# frame_id: odom_graph, the frame of "dock".
std_msgs/Header header

uint8 state

# dock_point in odom_graph. Valid only when state == TRACKING; identity
# with an all-zero covariance otherwise.
# Covariance: ROS order (x, y, z, rot x, rot y, rot z) along the odom_graph
# axes. It is the uncertainty of the dock RELATIVE TO THE AUV at this keyframe
# (the quantity docking depends on): small while tags are seen, growing with
# the odometry noise while none is. All zero = not computed
# (estimator.covariance_mode: none).
geometry_msgs/PoseWithCovariance dock

# Stamp of the newest keyframe that added at least one tag factor (any
# camera). now - last_tag_stamp = how long the dock has gone unseen.
# Zero (sec = nanosec = 0) if no tag factor was added since the node started
# or the station was last reset.
builtin_interfaces/Time last_tag_stamp

# Tag factors this keyframe added to the graph (keyframe camera + attached
# cameras). 0 while not TRACKING: before initialization the detections are
# only buffered, and enter the graph all at once on the initializing keyframe.
uint8 n_tag_factors
