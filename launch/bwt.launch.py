"""Run the organized range-image helper and BWT detector together."""
from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    clock = {"use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)}
    config = str(get_package_share_path("manhole_detector") / "config/bwt.yaml")
    points = LaunchConfiguration("pointcloud")
    odometry = LaunchConfiguration("odometry")
    image = "/img_node/range_image"
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("pointcloud", default_value="/rmf_obelix/velodyne_points"),
        DeclareLaunchArgument("odometry", default_value="/rmf_obelix/ground_truth/odometry_throttled"),
        Node(package="manhole_detector", executable="depth_img_publisher",
             parameters=[clock], remappings=[("input_cloud", points), ("depth_img_out", image)],
             on_exit=Shutdown(reason="Range image helper exited")),
        Node(package="manhole_detector", executable="manhole_detector_node",
             parameters=[config, clock], remappings=[("odometry", odometry), ("pcl_in", points),
                                                    ("depth_img_in", image)],
             on_exit=Shutdown(reason="Opening detector exited")),
    ])
