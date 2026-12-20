
import time
from pathlib import Path
import math

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped

import gazebo_control_cpp as gaz
import rl_utils as cfg


class ExperimentWatcher(Node):

    def __init__(self):
        super().__init__(
            'experiment_watcher',
            parameter_overrides=[
                Parameter(
                    'use_sim_time',
                    Parameter.Type.BOOL,
                    True
                )
            ]
        )

        self.odom = None

        self.goal_pub = self.create_publisher(
            PoseStamped,
            '/goal_pose',
            10
        )

        self.create_subscription(
            Odometry,
            cfg.TOPIC_ODOM,
            self.odom_callback,
            10
        )

    def odom_callback(self, msg):
        self.odom = msg

    def ready(self):
        return self.odom is not None

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def sim_sleep(self, dt, wall_timeout=15.0):
        start = self.now()
        wall_start = time.monotonic()

        while True:
            current = self.now()

            if current < start:
                start = current

            if current - start >= dt:
                break

            rclpy.spin_once(self, timeout_sec=0.01)

            if time.monotonic() - wall_start > wall_timeout:
                raise RuntimeError("Simulation clock stalled.")

    def publish_goal(self, goal_x, goal_y):
        msg = PoseStamped()

        msg.header.stamp = self.get_clock().now().to_msg()

        # Use the same frame as the odometry.
        msg.header.frame_id = self.odom.header.frame_id

        msg.pose.position.x = float(goal_x)
        msg.pose.position.y = float(goal_y)
        msg.pose.position.z = 0.0

        msg.pose.orientation.w = 1.0

        self.goal_pub.publish(msg)

    def distance_to_goal(self, goal_x, goal_y):
        if self.odom is None:
            return float('inf')

        x = self.odom.pose.pose.position.x
        y = self.odom.pose.pose.position.y

        return math.hypot(goal_x - x, goal_y - y)


def main():

    world_path = Path(
        input("Paste the full path to the .sdf world: ")
        .strip().strip('"').strip("'")
    ).expanduser()

    if not world_path.is_file() or world_path.suffix.lower() != '.sdf':
        raise FileNotFoundError("Please provide a valid .sdf world.")

    world_num = cfg.world_number(world_path)
    goals = cfg.load_goals(cfg.GOALS_FILE)

    if world_num not in goals:
        raise ValueError(f"No goal found for world {world_num}.")

    goal_x, goal_y = goals[world_num]

    rclpy.init()
    node = ExperimentWatcher()
    proc = None

    try:
        proc = gaz.open_world(
            str(world_path),
            gui=True,
            use_slam=False
        )

        start = time.monotonic()

        while not node.ready():
            rclpy.spin_once(node, timeout_sec=0.1)

            if time.monotonic() - start > 60:
                raise RuntimeError(
                    "Robot odometry failed to initialise."
                )

        node.sim_sleep(0.05)

        print(f"World: {world_path.name}")
        print(f"Goal: ({goal_x}, {goal_y})")

        # Give the C++ node time to initialise.
        print("Waiting for C++ navigation controller...")
        node.sim_sleep(1.0)

        node.publish_goal(goal_x, goal_y)

        print("Goal published. Starting experiment.")

        episode_start = node.now()
        steps = 0
        success = False

        while True:

            # Wait for one simulation step.
            node.sim_sleep(cfg.STEP_DT)
            steps += 1

            distance = node.distance_to_goal(goal_x, goal_y)
            elapsed = node.now() - episode_start

            if steps % 10 == 0:
                print(
                    f"Time: {elapsed:.1f}s | "
                    f"Distance: {distance:.3f}m"
                )

            if distance <= cfg.GOAL_RADIUS:
                success = True
                print("Goal reached!")
                break

            if elapsed >= cfg.EP_TIME:
                print("Episode time limit reached.")
                break

        print("\n========== EXPERIMENT RESULT ==========")
        print(f"World: {world_path.name}")
        print(f"Success: {success}")
        print(f"Simulation time: {elapsed:.2f}s")
        print(f"Steps: {steps}")
        print(f"Final distance: {distance:.3f}m")
        print("=======================================")

    finally:
        if proc is not None:
            gaz.close_world(proc)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

