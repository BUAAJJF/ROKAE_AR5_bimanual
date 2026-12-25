from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_fake = LaunchConfiguration("use_fake_hardware")
    desc_pkg = FindPackageShare("rokae_ar5_bimanual_description")
    cfg_pkg = FindPackageShare("rokae_ar5_bimanual_moveit_config")
    xacro_file = PathJoinSubstitution([desc_pkg, "urdf", "rokae_ar5_bimanual.urdf.xacro"])
    srdf_file = PathJoinSubstitution([cfg_pkg, "config", "rokae_ar5_bimanual.srdf"])
    ctrl_yaml = PathJoinSubstitution([cfg_pkg, "config", "ros2_controllers.yaml"])

    robot_description = {
        "robot_description": ParameterValue(
            Command([
                FindExecutable(name="xacro"), " ", xacro_file,
                " use_fake_hardware:=", use_fake,
            ]),
            value_type=str,
        )
    }
    robot_description_semantic = {
        "robot_description_semantic": ParameterValue(
            Command(["cat ", srdf_file]),
            value_type=str,
        )
    }

    return LaunchDescription([
        DeclareLaunchArgument("use_fake_hardware", default_value="true"),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[robot_description],
            output="screen",
        ),
        Node(
            package="controller_manager",
            executable="ros2_control_node",
            parameters=[robot_description, ctrl_yaml],
            output="screen",
        ),
        Node(
            package="controller_manager",
            executable="spawner",
            arguments=["joint_state_broadcaster", "left_arm_controller", "right_arm_controller"],
            output="screen",
        ),
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            parameters=[
                robot_description,
                robot_description_semantic,
                PathJoinSubstitution([cfg_pkg, "config", "kinematics.yaml"]),
                PathJoinSubstitution([cfg_pkg, "config", "joint_limits.yaml"]),
                PathJoinSubstitution([cfg_pkg, "config", "moveit_controllers.yaml"]),
            ],
            output="screen",
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", PathJoinSubstitution([desc_pkg, "rviz", "bimanual.rviz"])],
            output="screen",
        ),
    ])
