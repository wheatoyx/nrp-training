from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.actions import IncludeLaunchDescription
from launch.actions import ExecuteProcess
from launch.actions import RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch.actions import ExecuteProcess
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_arg = DeclareLaunchArgument('urdf_package', default_value='moving_bot')
    
    model_arg = DeclareLaunchArgument('urdf_package_path', default_value='urdf_files/robot_structure.urdf.xacro')

    world_arg = DeclareLaunchArgument(
        'world_name',
        default_value='/home/matt/training_ws_second/RL/training_worlds/WORLD1_TXT_27.sdf',
        description='Full path to the world file to load'
    )
    
    gui_arg = DeclareLaunchArgument(
        'gui',
        default_value='true',
        description='Whether to launch Gazebo GUI'
    )
    
    gazebo_launch = IncludeLaunchDescription(
        PathJoinSubstitution([FindPackageShare('moving_bot'), 'launch', 'gazebo_launch.py']),
        launch_arguments={
            'urdf_package': LaunchConfiguration('urdf_package'),
            'urdf_package_path': LaunchConfiguration('urdf_package_path'),
            'world': LaunchConfiguration('world_name'),
        }.items(),
    )
    
    # push robot_description to factory and spawn robot in gazebo
    urdf_spawner_node = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        name='urdf_spawner',
        arguments=['-topic', '/robot_description', '-entity', 'robot', '-z', '0.5', '-unpause'],
        output='screen',
    )
    
    load_joint_state_controller = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller', '--set-state', 'active',
             'joint_state_broadcaster'],
        output='screen'
    )
    
    load_dd_controller = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller', '--set-state', 'active',
             'diff_drive_base_controller'],
        output='screen'
    )
    
    slam_toolbox = IncludeLaunchDescription(
	PythonLaunchDescriptionSource(
	    PathJoinSubstitution([
		FindPackageShare('slam_toolbox'),
		'launch',
		'online_async_launch.py'
	    ])
	),
	launch_arguments={
            'use_sim_time': 'true',
	}.items()
    )
    
    reward_node = Node(
    	package='moving_bot',
    	executable='reward_sys',
    )
    
    # -- Chain Reaction --
    spawn_then_jsb = RegisterEventHandler(
        OnProcessExit(
            target_action=urdf_spawner_node,
            on_exit=[load_joint_state_controller],
        )
    )

    jsb_then_dd = RegisterEventHandler(
        OnProcessExit(
            target_action=load_joint_state_controller,
            on_exit=[load_dd_controller],
        )
    )

    dd_then_rest = RegisterEventHandler(
        OnProcessExit(
            target_action=load_dd_controller,
            on_exit=[slam_toolbox, reward_node],
        )
    )

    return LaunchDescription([
        package_arg,
        model_arg,
        world_arg,
        gui_arg,
        gazebo_launch,
        urdf_spawner_node,
        spawn_then_jsb,
        jsb_then_dd,
        dd_then_rest,
    ])
