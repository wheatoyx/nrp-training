
import time
import re
from pathlib import Path

import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

import gazebo_control as gaz
import model_structure


# ------------------------- CONFIG --------------------------------

WORLD_FOLDER = Path(
    '/home/matt/training_ws_second/RL/training_worlds/'
)

GOALS_FILE = WORLD_FOLDER / 'goals.txt'
CHECKPOINT_PATH = Path(
    '/home/matt/training_ws_second/RL/td3_checkpoint.pt'
)

N_SECTORS = 16
STATE_DIM = 5 + N_SECTORS

MAX_ACTION = np.array([0.5, 1.0])
MAX_GOAL_DIST = 20.0

STEP_DT = 0.1
EP_TIME = 30.0
GOAL_RADIUS = 0.06

TOPIC_ODOM = '/diff_drive_base_controller/odom'
TOPIC_SCAN = '/scan'
TOPIC_CMD = '/diff_drive_base_controller/cmd_vel_unstamped'

# ---------------------------------------------------------------


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class WatchNode(Node):

    def __init__(self):
        super().__init__(
            'robot_watcher',
            parameter_overrides=[
                Parameter(
                    'use_sim_time',
                    Parameter.Type.BOOL,
                    True
                )
            ]
        )

        self.odom = None
        self.scan = None

        self.create_subscription(
            Odometry,
            TOPIC_ODOM,
            self.odom_callback,
            10
        )

        self.create_subscription(
            LaserScan,
            TOPIC_SCAN,
            self.scan_callback,
            10
        )

        self.cmd_pub = self.create_publisher(
            Twist,
            TOPIC_CMD,
            10
        )

    def odom_callback(self, msg):
        self.odom = msg

    def scan_callback(self, msg):
        self.scan = msg

    def ready(self):
        return self.odom is not None and self.scan is not None

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def sim_sleep(self, dt):
        start = self.now()

        while self.now() - start < dt:
            rclpy.spin_once(self, timeout_sec=0.01)

    def send_action(self, action):
        msg = Twist()

        msg.linear.x = float(
            action[0] * MAX_ACTION[0]
        )

        msg.angular.z = float(
            action[1] * MAX_ACTION[1]
        )

        self.cmd_pub.publish(msg)

    def stop_robot(self):
        self.send_action(np.zeros(2))

    def get_observation(self, goal_x, goal_y):

        o = self.odom

        # Robot velocity
        v = o.twist.twist.linear.x / MAX_ACTION[0]
        w = o.twist.twist.angular.z / MAX_ACTION[1]

        # Robot orientation
        q = o.pose.pose.orientation

        yaw = np.arctan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y * q.y + q.z * q.z)
        )

        # Goal direction and distance
        robot_x = o.pose.pose.position.x
        robot_y = o.pose.pose.position.y

        dx = goal_x - robot_x
        dy = goal_y - robot_y

        err = wrap_angle(
            np.arctan2(dy, dx) - yaw
        )

        dist = min(
            np.hypot(dx, dy) / MAX_GOAL_DIST,
            1.0
        )

        # Lidar processing
        ranges = np.array(
            self.scan.ranges,
            dtype=np.float32
        )

        ranges[~np.isfinite(ranges)] = self.scan.range_max

        ranges = np.clip(
            ranges,
            0.0,
            self.scan.range_max
        )

        lidar = np.array([
            sector.min()
            for sector in np.array_split(ranges, N_SECTORS)
        ]) / self.scan.range_max

        state = np.concatenate([
            [v, w, np.sin(err), np.cos(err), dist],
            lidar
        ]).astype(np.float32)

        return state

    def distance_to_goal(self, goal_x, goal_y):

        x = self.odom.pose.pose.position.x
        y = self.odom.pose.pose.position.y

        return float(
            np.hypot(goal_x - x, goal_y - y)
        )


def load_goals(path):

    goals = {}

    with open(path) as file:
        for line in file:
            parts = line.split()

            if len(parts) != 3:
                continue

            goals[int(parts[0])] = (
                float(parts[1]),
                float(parts[2])
            )

    return goals


def world_number(world_path):

    match = re.match(r'WORLD(\d+)_', world_path.name)

    return int(match.group(1)) if match else None


def main():

    input("Press Enter to start watching the robot...")

    rclpy.init()
    node = WatchNode()
    proc = None

    try:

        device = (
            'cuda'
            if torch.cuda.is_available()
            else 'cpu'
        )

        print(f"Using device: {device}")

        # Create the same TD3 architecture
        # but only use its trained actor.

        agent = model_structure.TD3(
            STATE_DIM,
            128,
            device=device
        )

        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {CHECKPOINT_PATH}"
            )

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=True
        )

        agent.actor.load_state_dict(
            checkpoint['actor']
        )

        agent.actor.eval()

        print("Trained actor loaded!")

        goals = load_goals(GOALS_FILE)

        worlds = sorted(
            w for w in WORLD_FOLDER.glob('*.sdf')
            if world_number(w) in goals
        )

        print(f"Found {len(worlds)} worlds.")

        for world in worlds:

            goal_x, goal_y = goals[world_number(world)]

            print("\n================================")
            print(f"Starting world: {world.name}")
            print(f"Goal: ({goal_x}, {goal_y})")
            print("================================")

            node.odom = None
            node.scan = None

            proc = gaz.open_world(str(world))

            try:

                # Wait for sensors
                print("Waiting for robot sensors...")

                start = time.monotonic()

                while not node.ready():

                    rclpy.spin_once(
                        node,
                        timeout_sec=0.1
                    )

                    if time.monotonic() - start > 60:
                        raise RuntimeError(
                            "Robot sensors failed to initialise."
                        )

                print("Robot sensors ready!")
                print("Robot is driving...\n")

                episode_start = node.now()
                last_print = time.monotonic()

                steps = 0

                while True:

                    # Observe current state
                    state = node.get_observation(
                        goal_x,
                        goal_y
                    )

                    # Use trained actor WITHOUT exploration noise
                    action = agent.select_action(
                        state,
                        0.0
                    )

                    # Move robot
                    node.send_action(action)

                    node.sim_sleep(STEP_DT)

                    steps += 1

                    # Check progress
                    distance = node.distance_to_goal(
                        goal_x,
                        goal_y
                    )

                    # Print progress once per second
                    if time.monotonic() - last_print >= 1.0:

                        print(
                            f"Step: {steps} | "
                            f"Distance to goal: {distance:.3f} m"
                        )

                        last_print = time.monotonic()

                    # Goal reached
                    if distance <= GOAL_RADIUS:

                        print("\nRobot reached the goal!")
                        break

                    # Time limit
                    elapsed = node.now() - episode_start

                    if elapsed >= EP_TIME:

                        print("\nTime limit reached.")
                        break

                node.stop_robot()

            finally:

                node.stop_robot()
                gaz.close_world(proc)
                proc = None

            print(f"Finished world: {world.name}")

        print("\nFinished watching all worlds!")

    finally:

        if proc is not None:
            gaz.close_world(proc)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
