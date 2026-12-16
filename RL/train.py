import random
import time

import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32MultiArray
from gazebo_msgs.msg import ModelStates
from gazebo_msgs.srv import SetEntityState
from rl_interfaces.srv import RewardStep
from controller_manager_msgs.srv import ListControllers

import gazebo_control as gaz
import model_structure
import rl_utils as cfg

# ------------------------- training config ------------------------------
WARMUP_STEPS = 2000          # random actions before using policy
MIN_BUFFER_TO_TRAIN = 1000   # avoids overfitting right after resuming from checkpoint
TRA_NOISE_STD = 0.15              # exploration noise (normalised scale)
ANG_NOISE_STD = 0.45
BUFFER_SIZE = 50_000
N_PASSES = 15                # full passes over all worlds
EPISODES_PER_WORLD = 5      # reuse one Gazebo launch across multiple episodes
SPAWN_YAW_JITTER = 0.15      # rad; small heading randomisation for generalisation
angular_bias = 0.0
BIAS_INTERVAL = 10
# ------------------------------------------------------------------------


class RLNode(Node):
    def __init__(self):
        super().__init__('rl_node', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.reset_cache()
        self.create_subscription(Odometry, cfg.TOPIC_ODOM, lambda m: setattr(self, 'odom', m), 10)
        self.create_subscription(LaserScan, cfg.TOPIC_SCAN, lambda m: setattr(self, 'scan', m), 10)
        self.create_subscription(ModelStates, cfg.TOPIC_MODEL_STATES, self.on_model_states, 10)

        self.cmd_pub = self.create_publisher(Twist, cfg.TOPIC_CMD, 10)
        self.goal_pub = self.create_publisher(Float32MultiArray, '/rl/goal', 10)
        self.reset_pub = self.create_publisher(Bool, '/rl/reset', 10)

        self.reward_client = self.create_client(RewardStep, '/rl/get_reward')
        self.set_state_client = self.create_client(SetEntityState, '/gazebo/set_entity_state')

    def on_model_states(self, msg):
        # Use Gazebo ground-truth pose so training matches reward_system and survives teleport resets
        if cfg.ROBOT_NAME in msg.name:
            self.model_pose = msg.pose[msg.name.index(cfg.ROBOT_NAME)]

    def reset_cache(self):
        self.odom = self.scan = self.model_pose = None
        self.goal_x = self.goal_y = None

    def set_goal(self, x, y):
        self.goal_x, self.goal_y = float(x), float(y)
        msg = Float32MultiArray()
        msg.data = [self.goal_x, self.goal_y]
        self.goal_pub.publish(msg)

    def reset_reward(self):
        msg = Bool()
        msg.data = True
        self.reset_pub.publish(msg)

    def get_reward(self):
        if not self.reward_client.wait_for_service(timeout_sec=2.0):
            return None
        future = self.reward_client.call_async(RewardStep.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        if not future.done() or future.exception() is not None:
            return None
        result = future.result()
        return result if (result is not None and result.valid) else None

    def reset_robot_pose(self, yaw=0.0):
        """Stop wheels, then teleport robot back to origin without restarting Gazebo."""
        self.stop_robot()
        self.sim_sleep(0.25)  # let diff_drive velocity ramp reach zero before teleporting
        if not self.set_state_client.wait_for_service(timeout_sec=2.0):
            return False

        req = SetEntityState.Request()
        req.state.name = cfg.ROBOT_NAME
        req.state.pose.position.z = 0.02
        req.state.pose.orientation.z = float(np.sin(yaw / 2.0))
        req.state.pose.orientation.w = float(np.cos(yaw / 2.0))
        req.state.reference_frame = 'world'

        future = self.set_state_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        if not future.done() or future.result() is None or not future.result().success:
            return False

        # Drop stale pre-reset readings and wait for fresh sensors at the origin
        self.model_pose = self.scan = None
        self.sim_sleep(0.15)
        start = time.monotonic()
        while not self.ready() and time.monotonic() - start < 5.0:
            rclpy.spin_once(self, timeout_sec=0.05)
        return self.ready()

    def ready(self):
        return None not in (self.odom, self.scan, self.model_pose)

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def sim_sleep(self, dt, wall_timeout=15.0):
        t0, wall_t0 = self.now(), time.monotonic()
        while True:
            now = self.now()
            if now < t0:  # handle /clock resetting backward when a new Gazebo world starts
                t0 = now
            if now - t0 >= dt:
                break
            rclpy.spin_once(self, timeout_sec=0.01)
            if time.monotonic() - wall_t0 > wall_timeout:
                raise RuntimeError("Simulation clock stalled during sim_sleep")

    def send_action(self, action):
        v, w = cfg.scale_action(action)
        t = Twist()
        t.linear.x = v
        t.angular.z = w
        self.cmd_pub.publish(t)

    def stop_robot(self):
        # Publish literal zero twist (safe even when action[0]=0 maps to non-zero forward speed)
        self.cmd_pub.publish(Twist())

    def get_observation(self):
        return cfg.build_observation(
            self.model_pose, self.odom.twist.twist, self.scan, self.goal_x, self.goal_y
        )


def wait_for_controllers(node, timeout=60.0):
    required = {'joint_state_broadcaster', 'diff_drive_base_controller'}
    client = node.create_client(ListControllers, '/controller_manager/list_controllers')
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if not client.service_is_ready():
            client.wait_for_service(timeout_sec=1.0)
            continue
        future = client.call_async(ListControllers.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=2.0)
        if future.done() and future.exception() is None:
            states = {c.name: c.state for c in future.result().controller}
            if all(states.get(name) == 'active' for name in required):
                node.destroy_client(client)
                return
        time.sleep(0.5)
    node.destroy_client(client)
    raise RuntimeError("Controllers failed to become active within timeout")


_NET_KEYS = ('actor', 'critic1', 'critic2', 'target_actor', 'target_critic1', 'target_critic2')
_OPT_KEYS = ('actor_optimizer', 'critic_optimizer')



def save_checkpoint(agent, total_steps, buffer):
    ckpt = {k: getattr(agent, k).state_dict() for k in _NET_KEYS + _OPT_KEYS}
    ckpt.update(
        total_steps=total_steps,
        total_it=agent.total_it,
        replay_buffer=buffer.__dict__
    )
    torch.save(ckpt, cfg.CHECKPOINT_PATH)
    print(f"Checkpoint and replay buffer saved ({len(buffer)} transitions)")


def load_checkpoint(agent, device, buffer):
    if not cfg.CHECKPOINT_PATH.exists():
        print("No checkpoint found. Starting fresh training.")
        return 0

    ckpt = torch.load(cfg.CHECKPOINT_PATH, map_location=device, weights_only=False)

    for k in _NET_KEYS:
        getattr(agent, k).load_state_dict(ckpt[k])

    for k in _OPT_KEYS:
        if k in ckpt:
            getattr(agent, k).load_state_dict(ckpt[k])

    agent.total_it = ckpt.get("total_it", 0)

    if "replay_buffer" in ckpt:
        buffer.__dict__.update(ckpt["replay_buffer"])
        print(f"Replay buffer restored: {len(buffer)} transitions")

    total_steps = ckpt.get("total_steps", 0)
    print(f"Loaded checkpoint, resuming from step {total_steps}")
    return total_steps



def main():
    if int(input("Start training? (1/0): ")) == 0:
        return

    rclpy.init()
    node = RLNode()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    agent = model_structure.TD3(cfg.STATE_DIM, 128, device=device)
    buffer = model_structure.ReplayBuffer(cfg.STATE_DIM, 2, BUFFER_SIZE)
    total_steps = load_checkpoint(agent, device, buffer)
    exploration_steps = WARMUP_STEPS - int(input("Enter number of random steps: "))

    goals = cfg.load_goals(cfg.GOALS_FILE)
    worlds = sorted(w for w in cfg.WORLD_FOLDER.glob('*.sdf') if cfg.world_number(w) in goals)
    print(f"Found {len(worlds)} worlds with goals.")

    try:
        for pass_idx in range(N_PASSES):
            random.shuffle(worlds)  # shuffle worlds each pass to reduce sequential bias
            for world in worlds:
                goal_x, goal_y = goals[cfg.world_number(world)]
                node.reset_cache()
                proc = gaz.open_world(str(world), gui=False, use_slam=False)

                try:
                    wait_for_controllers(node, timeout=60.0)
                    if not node.reward_client.wait_for_service(timeout_sec=30.0):
                        raise RuntimeError("Reward service failed to start")

                    sensor_start = time.monotonic()
                    while not node.ready():
                        rclpy.spin_once(node, timeout_sec=0.1)
                        if time.monotonic() - sensor_start > 30.0:
                            raise RuntimeError("Robot sensors failed to initialise")

                    for ep in range(EPISODES_PER_WORLD):
                        if ep > 0:
                            yaw = random.uniform(-SPAWN_YAW_JITTER, SPAWN_YAW_JITTER)
                            if not node.reset_robot_pose(yaw=yaw):
                                print("SetEntityState unavailable; falling back to 1 episode/launch.")
                                break

                        node.set_goal(goal_x, goal_y)
                        node.reset_reward()

                        # Wait >1 LiDAR period (0.1s) for fresh non-terminal reward baseline
                        result = None
                        t_wait = time.monotonic()
                        while result is None or result.done:
                            node.set_goal(goal_x, goal_y)
                            if result is not None and result.done:
                                node.reset_reward()
                            node.sim_sleep(0.15)
                            result = node.get_reward()
                            if time.monotonic() - t_wait > 15.0:
                                raise RuntimeError("Reward service failed to reset")

                        past_reward = result.reward
                        ep_start, ep_return, ep_steps = node.now(), 0.0, 0
                        state = node.get_observation()
                        net_reward, terminated, timed_out = 0.0, False, False

                        while True:
                            if exploration_steps < WARMUP_STEPS:
                                action = np.random.uniform(-1.0, 1.0, size=2).astype(np.float32)
                            else:
                                if exploration_steps % BIAS_INTERVAL == 0:
                                    angular_bias = np.random.choice([-0.0, 0.0])

                                noise = np.array([
                                    np.random.normal(0.0, TRA_NOISE_STD),
                                    np.random.normal(angular_bias, ANG_NOISE_STD)
                                ], dtype=np.float32)
                                action = agent.select_action(
                                    state,
                                    TRA_NOISE_STD,
                                    ANG_NOISE_STD,
                                    angular_bias
                                )
                            node.send_action(action)
                            node.sim_sleep(cfg.STEP_DT)

                            result = node.get_reward()
                            if result is None:
                                raise RuntimeError("Failed to obtain reward from service")

                            net_reward = result.reward - past_reward
                            past_reward = result.reward
                            next_state = node.get_observation()
                            terminated = result.done
                            timed_out = (node.now() - ep_start) >= cfg.EP_TIME

                            # Only mark true terminal states (goal/collision) as done, not timeouts
                            buffer.add(state, action, next_state, net_reward, float(terminated))

                            # Delay updates until warmup finishes and buffer has enough samples
                            if len(buffer) >= MIN_BUFFER_TO_TRAIN:
                                info = agent.train(buffer)
                                # Log on even total_it so actor_loss (updated every policy_delay=2) is present
                                if info and 'actor_loss' in info and agent.total_it % 200 == 0:
                                    print(f"step {total_steps}: critic={info['critic_loss']:.4f} "
                                          f"actor={info['actor_loss']:.4f}")

                            state = next_state
                            ep_return += net_reward
                            ep_steps += 1
                            exploration_steps += 1
                            total_steps += 1
                            if terminated or timed_out:
                                break

                        node.stop_robot()
                        dist_left = np.hypot(goal_x - node.model_pose.position.x,
                                             goal_y - node.model_pose.position.y)
                        reached = result.goal_reached
                        outcome = "GOAL" if reached else ("TIMEOUT" if timed_out else "COLLISION")
                        print(f"[pass {pass_idx+1}] {world.name} ep {ep+1}/{EPISODES_PER_WORLD}: "
                              f"{outcome} | ret={ep_return:.1f} | steps={ep_steps} | time_elapsed={node.now()-ep_start} total={total_steps}")
                finally:
                    node.stop_robot()
                    gaz.close_world(proc)

                save_checkpoint(agent, total_steps, buffer)
        print("Full Run Completed!")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
