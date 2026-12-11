import time
from pathlib import Path

import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, Bool, Float32MultiArray
from rl_interfaces.srv import RewardStep
from controller_manager_msgs.srv import ListControllers

import gazebo_control as gaz
import model_structure
import re

# ------------------------- config  --------------------------------------
WORLD_FOLDER = Path('/home/matt/training_ws_second/RL/training_worlds/')
GOALS_FILE = WORLD_FOLDER / 'goals.txt'   # copy goals.txt in here alongside the .sdf files
CHECKPOINT_PATH = Path("td3_checkpoint.pt")

N_SECTORS    = 16                    # lidar sectors        # (channels, H, W) fed to the CNN
STATE_DIM    = 5 + N_SECTORS         # [v, w, sin(err), cos(err), goal_dist] + lidar
MAX_ACTION   = np.array([0.5, 1.0])  # m/s, rad/s
MAX_GOAL_DIST = 10.0                 # metres, used to normalise goal distance

STEP_DT      = 0.1                   # seconds per control step
EP_TIME      = 30.0                 # episode cutoff in seconds
WARMUP_STEPS = 2000                  # random actions before using the policy
NOISE_STD    = 0.2                   # exploration noise (normalised scale)
BUFFER_SIZE  = 50_000
N_PASSES     = 10                    # times to loop over all worlds

TOPIC_ODOM, TOPIC_SCAN= '/diff_drive_base_controller/odom', '/scan'
TOPIC_REWARD, TOPIC_DONE, TOPIC_CMD ='/rl/reward', '/rl/done', '/diff_drive_base_controller/cmd_vel_unstamped'
# -----------------------------------------------------------------------


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class RLNode(Node):
    def __init__(self):
        super().__init__('rl_node', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.reset_cache()
        self.create_subscription(Odometry, TOPIC_ODOM, lambda m: setattr(self, 'odom', m), 10)
        self.create_subscription(LaserScan, TOPIC_SCAN, lambda m: setattr(self, 'scan', m), 10)
        self.cmd_pub = self.create_publisher(Twist, TOPIC_CMD, 10)

        self.goal_x = None
        self.goal_y = None

        self.goal_publisher = self.create_publisher(
            Float32MultiArray,
            '/rl/goal',
            10
        )
    
        self.reset_publisher = self.create_publisher(
            Bool,
            '/rl/reset',
            10
        )

        self.reward_client = self.create_client(
            RewardStep,
            '/rl/get_reward'
        )
        
    def get_reward(self):

        # Wait for service
        if not self.reward_client.wait_for_service(
            timeout_sec=2.0
        ):
            self.get_logger().error(
                'Reward service unavailable!'
            )
            return None

        request = RewardStep.Request()

        future = self.reward_client.call_async(request)

        rclpy.spin_until_future_complete(
            self,
            future,
            timeout_sec=2.0
        )

        if not future.done():
            self.get_logger().error(
                'Reward service timed out!'
            )
            return None

        result = future.result()

        if result is None or not result.valid:
            return None

        return result

    def reset_cache(self):
        """Clear everything so stale data from the previous world is never used."""
        self.reward, self.done = 0.0, False
        self.odom = self.scan = self.goal_x = self.goal_y = None

    def set_goal(self, x, y):
        self.goal_x = float(x)
        self.goal_y = float(y)

        msg = Float32MultiArray()
        msg.data = [self.goal_x, self.goal_y]
        self.goal_publisher.publish(msg)

    def reset_reward(self):
        msg = Bool()
        msg.data = True
        self.reset_publisher.publish(msg)

    def on_reward(self, msg):
        self.reward = msg.data

    def on_done(self, msg):
        if msg.data:                       # sticky: stays True until reset_cache()
            self.done = True

    def ready(self):
        return (
            self.odom is not None
            and self.scan is not None
            and self.goal_x is not None
        )

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def sim_sleep(self, dt):
        t0 = self.now()
        while self.now() - t0 < dt:
            rclpy.spin_once(self, timeout_sec=0.01)

    def send_action(self, a):
        t = Twist()
        t.linear.x = float(a[0] * MAX_ACTION[0])     # scale to real units ONLY here
        t.angular.z = float(a[1] * MAX_ACTION[1])
        self.cmd_pub.publish(t)

    def get_observation(self):
        # --- odometry: velocities and yaw ---
        o = self.odom
        v = o.twist.twist.linear.x / MAX_ACTION[0]
        w = o.twist.twist.angular.z / MAX_ACTION[1]
        q = o.pose.pose.orientation
        yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

        # goal: heading error + distance
        dx = self.goal_x - o.pose.pose.position.x
        dy = self.goal_y - o.pose.pose.position.y
        err = wrap_angle(np.arctan2(dy, dx) - yaw)
        dist = min(np.hypot(dx, dy) / MAX_GOAL_DIST, 1.0)

        # lidar: min range per sector, normalised to [0, 1]
        s = self.scan
        r = np.array(s.ranges, dtype=np.float32)
        r[~np.isfinite(r)] = s.range_max
        r = np.clip(r, 0.0, s.range_max)
        lidar = np.array([c.min() for c in np.array_split(r, N_SECTORS)]) / s.range_max

        state = np.concatenate([[v, w, np.sin(err), np.cos(err), dist], lidar]).astype(np.float32)

        return state

def load_goals(path):
    """goals.txt lines: 'world_num goal_x goal_y' -> {world_num: (x, y)}"""
    goals = {}
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 3:
                continue
            goals[int(parts[0])] = (float(parts[1]), float(parts[2]))  # later lines win
    return goals


def world_number(world_path):
    m = re.match(r'WORLD(\d+)_', world_path.name)
    return int(m.group(1)) if m else None


def wait_for_controllers(node, timeout=60.0):
    required = {
        'joint_state_broadcaster',
        'diff_drive_base_controller'
    }

    client = node.create_client(
        ListControllers,
        '/controller_manager/list_controllers'
    )

    print("Waiting for controller manager...")

    start = time.monotonic()

    while time.monotonic() - start < timeout:

        if not client.service_is_ready():
            client.wait_for_service(timeout_sec=1.0)
            continue

        future = client.call_async(ListControllers.Request())

        rclpy.spin_until_future_complete(
            node, future, timeout_sec=2.0
        )

        if future.done() and future.exception() is None:
            response = future.result()

            states = {
                c.name: c.state
                for c in response.controller
            }

            if all(states.get(name) == 'active'
                   for name in required):

                print("All required controllers are ACTIVE!")
                node.destroy_client(client)
                return

            print("Controller states:", states)

        time.sleep(0.5)

    node.destroy_client(client)

    raise RuntimeError(
        "Controllers failed to become active within timeout"
    )

def wait_for_reward_service(node, timeout=30.0):
    start = time.monotonic()

    while time.monotonic() - start < timeout:
        if node.reward_client.service_is_ready():
            print("Reward service available!")
            return

        rclpy.spin_once(node, timeout_sec=0.05)

    raise RuntimeError("Reward service failed to start")
    
def main():
    if int(input("Start training? (1/0): ")) == 0:
        return

    rclpy.init()
    node = RLNode()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    agent = model_structure.TD3(STATE_DIM, 128, device=device)
    buffer = model_structure.ReplayBuffer(STATE_DIM, 2, BUFFER_SIZE)
    total_steps = 0
    
    if CHECKPOINT_PATH.exists():
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=True
        )

        agent.actor.load_state_dict(checkpoint["actor"])
        agent.critic1.load_state_dict(checkpoint["critic1"])
        agent.critic2.load_state_dict(checkpoint["critic2"])

        agent.target_actor.load_state_dict(checkpoint["target_actor"])
        agent.target_critic1.load_state_dict(checkpoint["target_critic1"])
        agent.target_critic2.load_state_dict(checkpoint["target_critic2"])

        print("Loaded existing TD3 checkpoint!")
        total_steps = checkpoint.get("total_steps", 0)
        print(f"Resuming from step {total_steps}")
    else:
        print("No checkpoint found. Starting fresh training.")
        total_steps = 0

    goals = load_goals(GOALS_FILE)
    worlds = sorted(w for w in WORLD_FOLDER.glob('*.sdf') if world_number(w) in goals)
    print(f"{len(worlds)} worlds with goals found")
    try:
        for _ in range(N_PASSES):
            for world in worlds:
                goal_x, goal_y = goals[world_number(world)]
                node.reset_cache() # before launching so that old data is dropped
                proc = gaz.open_world(str(world))

                print("Gazebo launched. Waiting for controllers...")

                wait_for_controllers(node, timeout=60.0)

                print("Waiting for robot sensors...")

                sensor_start = time.monotonic()
                node.set_goal(goal_x, goal_y)  
                while not node.ready():
                    rclpy.spin_once(node, timeout_sec=0.1)

                    if time.monotonic() - sensor_start > 30:
                        gaz.close_world(proc)
                        raise RuntimeError("Robot sensors failed to initialise")

                wait_for_reward_service(node)
                
                print("Simulation is READY. Starting training!")  
                print(f"Goal_x is: {goal_x} and goal_y is {goal_y}")   
                node.set_goal(goal_x, goal_y) 
                node.reset_reward()
                
                try:
                    while not node.ready():        # wait for every sensor to publish
                    
                        rclpy.spin_once(node, timeout_sec=0.1)
                    node.done, node.reward = False, 0.0

                    ep_start, ep_return, ep_steps = node.now(), 0.0, 0
                    node.set_goal(goal_x, goal_y) 
                    state = node.get_observation()
                    
                    print("Waiting for reward service to initialise...")
                    result = None
                    start = time.monotonic()
                    while result is None:
                        result = node.get_reward()
                        if result is None:
                            if time.monotonic() - start > 30:
                                raise RuntimeError("Reward service failed to initialise")
                        time.sleep(0.5)
                    print("Reward service is responding!")
                    past_reward = result.reward

                    while True:
                        # 1. choose action (normalised, [-1, 1])
                        if total_steps < WARMUP_STEPS:
                            action = np.random.uniform(-1, 1, size=2).astype(np.float32)
                        else:
                            action = agent.select_action(state, NOISE_STD)
			
                        # 2. act, then let the sim run one control step
                        node.send_action(action)
                        node.sim_sleep(STEP_DT)

                        # 3. observe the result
                        result = node.get_reward()
                        if result is None:
                            raise RuntimeError(
                                "Failed to obtain reward from service"
                            )
                        curr_reward = result.reward
                        net_reward = curr_reward - past_reward
                        past_reward = curr_reward
                        next_state = node.get_observation()
                        terminated = result.done                      # collision / goal reached
                        timed_out = (node.now() - ep_start) > EP_TIME

                        # 4. store + learn (only `terminated` counts as done, never a timeout)
                        buffer.add(state, action, next_state, 
                                   net_reward, float(terminated))
                        info = agent.train(buffer)
                        if info and total_steps % 200 == 0:
                            print(f"step {total_steps}: critic={info['critic_loss']:.4f} "
                                  f"actor={info.get('actor_loss')}")

                        state = next_state
                        ep_return += net_reward
                        ep_steps += 1
                        total_steps += 1
                        if terminated or timed_out:
                            break

                    print(f"{world.name}: return={ep_return:.1f}, steps={ep_steps}, "
                          f"total={total_steps}, terminated={terminated}")
                finally:
                    node.send_action(np.zeros(2))
                    gaz.close_world(proc)          # always shut Gazebo down

                torch.save({
                    "actor": agent.actor.state_dict(),
                    "critic1": agent.critic1.state_dict(),
                    "critic2": agent.critic2.state_dict(),
                    "target_actor": agent.target_actor.state_dict(),
                    "target_critic1": agent.target_critic1.state_dict(),
                    "target_critic2": agent.target_critic2.state_dict(),
                    "total_steps": total_steps
                }, "td3_checkpoint.pt")
        print("Full Run Completed. Congratulations!")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
