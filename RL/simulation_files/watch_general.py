import time

import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from pathlib import Path

import gazebo_control as gaz
import model_structure
import rl_utils as cfg


class WatchNode(Node):
    def __init__(self):
        super().__init__('robot_watcher', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.odom = None
        self.scan = None
        self.create_subscription(Odometry, cfg.TOPIC_ODOM, lambda m: setattr(self, 'odom', m), 10)
        self.create_subscription(LaserScan, cfg.TOPIC_SCAN, lambda m: setattr(self, 'scan', m), 10)
        self.cmd_pub = self.create_publisher(Twist, cfg.TOPIC_CMD, 10)

    def ready(self):
        return self.odom is not None and self.scan is not None

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def sim_sleep(self, dt, wall_timeout=15.0):
        start, wall_t0 = self.now(), time.monotonic()
        while True:
            now = self.now()
            if now < start:  # handle /clock resetting backward on a new Gazebo world
                start = now
            if now - start >= dt:
                break
            rclpy.spin_once(self, timeout_sec=0.01)
            if time.monotonic() - wall_t0 > wall_timeout:
                raise RuntimeError("Simulation clock stalled during sim_sleep")

    def send_action(self, action):
        v, w = cfg.scale_action(action)
        msg = Twist()
        msg.linear.x = v
        msg.angular.z = w
        self.cmd_pub.publish(msg)

    def stop_robot(self):
        self.cmd_pub.publish(Twist())

    def get_observation(self, goal_x, goal_y):
        # Uses identical normalisation and LiDAR binning as train.py
        return cfg.build_observation(
            self.odom.pose.pose, self.odom.twist.twist, self.scan, goal_x, goal_y
        )

    def distance_to_goal(self, goal_x, goal_y):
        pos = self.odom.pose.pose.position
        return float(np.hypot(goal_x - pos.x, goal_y - pos.y))


def main():
    input("Press Enter to start watching the robot...")

    rclpy.init()
    node = WatchNode()
    proc = None

    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {device}")

        agent = model_structure.TD3(cfg.STATE_DIM, 128, device=device)
        if not cfg.CHECKPOINT_PATH.exists():
            raise FileNotFoundError(f"Checkpoint not found: {cfg.CHECKPOINT_PATH}")

        ckpt = torch.load(cfg.CHECKPOINT_PATH, map_location=device, weights_only=False)
        agent.actor.load_state_dict(ckpt['actor'])
        agent.actor.eval()
        print("Trained actor loaded!")

        goals = cfg.load_goals(cfg.GOALS_FILE)
        worlds = sorted(w for w in cfg.WORLD_FOLDER.glob('*.sdf') if cfg.world_number(w) in goals)
        print(f"Found {len(worlds)} worlds.")
        total_episodes = 0
        successful_episodes = 0
        successful_times = []
        for world in worlds:
            goal_x, goal_y = goals[cfg.world_number(world)]
            print(f"\n=== {world.name} | Goal: ({goal_x}, {goal_y}) ===")

            node.odom = node.scan = None
            proc = gaz.open_world(str(world), gui=False, use_slam=False)

            try:
                start = time.monotonic()
                while not node.ready():
                    rclpy.spin_once(node, timeout_sec=0.1)
                    if time.monotonic() - start > 60.0:
                        raise RuntimeError("Robot sensors failed to initialise.")

                node.sim_sleep(0.05)  # sync /clock for the new world before timing episode
                episode_start = node.now()
                last_print = time.monotonic()
                steps = 0

                while True:
                    state = node.get_observation(goal_x, goal_y)
                    action = agent.select_action(state, 0.0)  # deterministic evaluation
                    node.send_action(action)
                    v, w = cfg.scale_action(action)
                    if steps % 5 == 0:
                        print(f"velocity:{v} | angular:{w}")
                    node.sim_sleep(cfg.STEP_DT)
                    steps += 1

                    distance = node.distance_to_goal(goal_x, goal_y)
                    if time.monotonic() - last_print >= 1.0:
                        print(f"Step: {steps} | Distance: {distance:.3f} m")
                        last_print = time.monotonic()

                    if distance <= cfg.GOAL_RADIUS:
                        print("Goal reached!")
                        break
                    if node.now() - episode_start >= cfg.EP_TIME:
                        print("Time limit reached.")
                        break
                episode_time = node.now() - episode_start
                total_episodes += 1

                if distance <= cfg.GOAL_RADIUS:
                    successful_episodes += 1
                    successful_times.append(episode_time)
                    print(f"Episode successful in {episode_time:.2f} simulated seconds.")
                else:
                    print(f"Episode failed after {episode_time:.2f} simulated seconds.")

                success_rate = successful_episodes / total_episodes * 100.0

                print("\n--- Running Statistics ---")
                print(f"Episodes: {total_episodes}")
                print(f"Successful: {successful_episodes}")
                print(f"Success rate: {success_rate:.2f}%")

                if successful_times:
                    print(f"Average successful time: {np.mean(successful_times):.2f} simulated seconds")
                else:
                    print("Average successful time: N/A (no successful episodes yet)")
                        
            finally:
                node.stop_robot()
                gaz.close_world(proc)
                proc = None
        print("\n========== FINAL EVALUATION ==========")
        print(f"Total episodes: {total_episodes}")
        print(f"Successful episodes: {successful_episodes}")
        print(f"Failed episodes: {total_episodes - successful_episodes}")
        print(f"Success rate: {successful_episodes / total_episodes * 100.0:.2f}%"
            if total_episodes > 0 else "Success rate: N/A")

        if successful_times:
            print(f"Average successful time: {np.mean(successful_times):.2f} s")
            print(f"Fastest successful time: {np.min(successful_times):.2f} s")
            print(f"Slowest successful time: {np.max(successful_times):.2f} s")
        else:
            print("No successful episodes.")
        print("======================================")
        print("\nFinished watching all worlds!")
    finally:
        if proc is not None:
            gaz.close_world(proc)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
