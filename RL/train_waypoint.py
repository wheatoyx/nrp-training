
import random
import time
import copy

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


# ---------------------------------------------------------------------------
# TRAINING CONFIG
# ---------------------------------------------------------------------------

MIN_BUFFER_TO_TRAIN = 1000
BUFFER_SIZE = 50_000

N_PASSES = 15
EPISODES_PER_WORLD = 5

SPAWN_YAW_JITTER = 0.15

# Waypoint & demonstration settings
WAYPOINT_RADIUS = 0.12
TEACHER_NOISE_STD = 0.05   # Gaussian noise std added to teacher actions
BC_WEIGHT = 1.5            # BC MSE loss weight in TD3+BC
USE_MIRROR_AUG = True      # store left-right mirrored transitions

# Separate checkpoint: never overwrite your original TD3 checkpoint.
WAYPOINT_CHECKPOINT = (
    cfg.RL_DIR / "waypoint_td3_checkpoint.pt"
)

# ---------------------------------------------------------------------------


class RLNode(Node):

    def __init__(self):
        super().__init__(
            'rl_node',
            parameter_overrides=[
                Parameter('use_sim_time', Parameter.Type.BOOL, True)
            ]
        )

        self.reset_cache()

        self.create_subscription(
            Odometry,
            cfg.TOPIC_ODOM,
            lambda m: setattr(self, 'odom', m),
            10
        )

        self.create_subscription(
            LaserScan,
            cfg.TOPIC_SCAN,
            lambda m: setattr(self, 'scan', m),
            10
        )

        self.create_subscription(
            ModelStates,
            cfg.TOPIC_MODEL_STATES,
            self.on_model_states,
            10
        )

        self.cmd_pub = self.create_publisher(
            Twist, cfg.TOPIC_CMD, 10
        )

        self.goal_pub = self.create_publisher(
            Float32MultiArray, '/rl/goal', 10
        )

        self.reset_pub = self.create_publisher(
            Bool, '/rl/reset', 10
        )

        self.reward_client = self.create_client(
            RewardStep, '/rl/get_reward'
        )

        self.set_state_client = self.create_client(
            SetEntityState, '/gazebo/set_entity_state'
        )

    # -----------------------------------------------------------------------

    def reset_cache(self):
        self.odom = None
        self.scan = None
        self.model_pose = None

        self.goal_x = None
        self.goal_y = None

    # -----------------------------------------------------------------------

    def on_model_states(self, msg):

        if cfg.ROBOT_NAME in msg.name:

            self.model_pose = msg.pose[
                msg.name.index(cfg.ROBOT_NAME)
            ]

    # -----------------------------------------------------------------------

    def set_goal(self, x, y):

        self.goal_x = float(x)
        self.goal_y = float(y)

        msg = Float32MultiArray()
        msg.data = [self.goal_x, self.goal_y]

        self.goal_pub.publish(msg)

    # -----------------------------------------------------------------------

    def reset_reward(self):

        msg = Bool()
        msg.data = True

        self.reset_pub.publish(msg)

    # -----------------------------------------------------------------------

    def get_reward(self):

        if not self.reward_client.wait_for_service(
            timeout_sec=2.0
        ):
            return None

        future = self.reward_client.call_async(
            RewardStep.Request()
        )

        rclpy.spin_until_future_complete(
            self, future, timeout_sec=2.0
        )

        if not future.done() or future.exception() is not None:
            return None

        result = future.result()

        return (
            result
            if result is not None and result.valid
            else None
        )

    # -----------------------------------------------------------------------

    def reset_robot_pose(self, yaw=0.0):

        self.stop_robot()
        self.sim_sleep(0.25)

        if not self.set_state_client.wait_for_service(
            timeout_sec=2.0
        ):
            return False

        req = SetEntityState.Request()

        req.state.name = cfg.ROBOT_NAME
        req.state.pose.position.z = 0.02

        req.state.pose.orientation.z = float(
            np.sin(yaw / 2.0)
        )

        req.state.pose.orientation.w = float(
            np.cos(yaw / 2.0)
        )

        req.state.reference_frame = 'world'

        future = self.set_state_client.call_async(req)

        rclpy.spin_until_future_complete(
            self, future, timeout_sec=2.0
        )

        if (
            not future.done()
            or future.result() is None
            or not future.result().success
        ):
            return False

        self.model_pose = None
        self.scan = None

        self.sim_sleep(0.15)

        start = time.monotonic()

        while not self.ready():

            rclpy.spin_once(self, timeout_sec=0.05)

            if time.monotonic() - start > 5.0:
                return False

        return True

    # -----------------------------------------------------------------------

    def ready(self):

        return (
            self.odom is not None
            and self.scan is not None
            and self.model_pose is not None
        )

    # -----------------------------------------------------------------------

    def now(self):

        return self.get_clock().now().nanoseconds / 1e9

    # -----------------------------------------------------------------------

    def sim_sleep(self, dt, wall_timeout=15.0):

        t0 = self.now()
        wall_t0 = time.monotonic()

        while True:

            now = self.now()

            if now < t0:
                t0 = now

            if now - t0 >= dt:
                break

            rclpy.spin_once(self, timeout_sec=0.01)

            if time.monotonic() - wall_t0 > wall_timeout:
                raise RuntimeError(
                    "Simulation clock stalled during sim_sleep"
                )

    # -----------------------------------------------------------------------

    def send_action(self, action):

        v, w = cfg.scale_action(action)

        msg = Twist()
        msg.linear.x = v
        msg.angular.z = w

        self.cmd_pub.publish(msg)

    # -----------------------------------------------------------------------

    def stop_robot(self):

        self.cmd_pub.publish(Twist())

    # -----------------------------------------------------------------------

    def get_student_observation(self):

        # Student ALWAYS observes the actual final goal.

        return cfg.build_observation(
            self.model_pose,
            self.odom.twist.twist,
            self.scan,
            self.goal_x,
            self.goal_y
        )

    # -----------------------------------------------------------------------

    def get_teacher_observation(self, waypoint_x, waypoint_y):

        # Teacher sees the CURRENT WAYPOINT instead of the final goal.
        # Same observation dimensions as the student.

        return cfg.build_observation(
            self.model_pose,
            self.odom.twist.twist,
            self.scan,
            waypoint_x,
            waypoint_y
        )


# ---------------------------------------------------------------------------
# CONTROLLER MANAGER
# ---------------------------------------------------------------------------

def wait_for_controllers(node, timeout=60.0):

    required = {
        'joint_state_broadcaster',
        'diff_drive_base_controller'
    }

    client = node.create_client(
        ListControllers,
        '/controller_manager/list_controllers'
    )

    start = time.monotonic()

    while time.monotonic() - start < timeout:

        if not client.service_is_ready():
            client.wait_for_service(timeout_sec=1.0)
            continue

        future = client.call_async(
            ListControllers.Request()
        )

        rclpy.spin_until_future_complete(
            node, future, timeout_sec=2.0
        )

        if future.done() and future.exception() is None:

            states = {
                c.name: c.state
                for c in future.result().controller
            }

            if all(
                states.get(name) == 'active'
                for name in required
            ):

                node.destroy_client(client)
                return

        time.sleep(0.5)

    node.destroy_client(client)

    raise RuntimeError(
        "Controllers failed to become active"
    )


# ---------------------------------------------------------------------------
# WAYPOINT READER
# ---------------------------------------------------------------------------

def load_waypoints(path):
    """
    Expected format:

    world 1 waypoint_count 3
    1 0.5 1.0
    2 1.0 1.5
    3 2.0 1.0

    Returns:
        {1: [(0.5, 1.0), (1.0, 1.5), (2.0, 1.0)]}
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Waypoint file not found: {path}"
        )

    worlds = {}

    current_world = None
    expected_count = 0
    current_points = {}

    def finish_world():

        if current_world is None:
            return

        if len(current_points) != expected_count:
            raise ValueError(
                f"World {current_world}: expected "
                f"{expected_count} waypoints, "
                f"found {len(current_points)}"
            )

        ordered = []

        for i in range(1, expected_count + 1):

            if i not in current_points:
                raise ValueError(
                    f"Missing waypoint {i} in world {current_world}"
                )

            ordered.append(current_points[i])

        worlds[current_world] = ordered

    with open(path, 'r') as fh:

        for line in fh:

            parts = line.split()

            if not parts:
                continue

            if parts[0] == 'world':

                finish_world()

                if len(parts) != 4:
                    raise ValueError(
                        f"Invalid waypoint header: {line}"
                    )

                current_world = int(parts[1])

                if parts[2] != 'waypoint_count':
                    raise ValueError(
                        f"Invalid waypoint header: {line}"
                    )

                expected_count = int(parts[3])

                if expected_count < 0:
                    raise ValueError(
                        "Invalid negative waypoint count"
                    )

                current_points = {}

            else:

                if current_world is None:
                    raise ValueError(
                        "Waypoint data before world header"
                    )

                if len(parts) != 3:
                    raise ValueError(
                        f"Invalid waypoint line: {line}"
                    )

                index = int(parts[0])
                x = float(parts[1])
                y = float(parts[2])

                if index < 1 or index > expected_count:
                    raise ValueError(
                        f"Invalid waypoint index: {index}"
                    )

                if index in current_points:
                    raise ValueError(
                        f"Duplicate waypoint {index}"
                    )

                if not np.isfinite(x) or not np.isfinite(y):
                    raise ValueError(
                        f"Invalid waypoint coordinates: {line}"
                    )

                current_points[index] = (x, y)

    finish_world()

    return worlds


# ---------------------------------------------------------------------------
# TEACHER ACTOR
# ---------------------------------------------------------------------------

def create_teacher(agent, device):

    # Duplicate the PRETRAINED actor.
    teacher = copy.deepcopy(agent.actor).to(device)

    # Freeze its weights.
    teacher.eval()

    for param in teacher.parameters():
        param.requires_grad = False

    print("Teacher actor created from pretrained actor.")
    print("Teacher actor is frozen.")

    return teacher


def teacher_select_action(teacher, state, device, noise_std=0.0):

    state_tensor = torch.as_tensor(
        state,
        dtype=torch.float32,
        device=device
    ).unsqueeze(0)

    with torch.no_grad():

        action = teacher(state_tensor).cpu().numpy()[0]

    if noise_std > 0.0:
        action = action + np.random.normal(0.0, noise_std, size=action.shape)

    return np.clip(
        action,
        -1.0,
        1.0
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# CHECKPOINTS
# ---------------------------------------------------------------------------

_NET_KEYS = (
    'actor',
    'critic1',
    'critic2',
    'target_actor',
    'target_critic1',
    'target_critic2'
)

_OPT_KEYS = (
    'actor_optimizer',
    'critic_optimizer'
)


def load_training(agent, buffer, teacher, device):

    # Resume waypoint training if its checkpoint already exists.
    if WAYPOINT_CHECKPOINT.exists():

        path = WAYPOINT_CHECKPOINT
        resuming = True

    else:

        path = cfg.CHECKPOINT_PATH
        resuming = False

    if not path.exists():

        raise FileNotFoundError(
            f"No pretrained checkpoint found: {path}"
        )

    ckpt = torch.load(
        path,
        map_location=device,
        weights_only=False
    )

    for key in _NET_KEYS:

        getattr(agent, key).load_state_dict(
            ckpt[key]
        )

    for key in _OPT_KEYS:

        if key in ckpt:
            getattr(agent, key).load_state_dict(
                ckpt[key]
            )

    agent.total_it = ckpt.get('total_it', 0)

    if resuming:

        if 'teacher_actor' not in ckpt:
            raise RuntimeError(
                "Waypoint checkpoint has no teacher actor."
            )

        teacher.load_state_dict(
            ckpt['teacher_actor']
        )

        print("Resuming waypoint training.")

    else:

        # Initial teacher is copied from the original pretrained actor.
        teacher.load_state_dict(
            agent.actor.state_dict()
        )

        print("Loaded original pretrained TD3 checkpoint.")

    if 'replay_buffer' in ckpt:

        buffer.__dict__.update(
            ckpt['replay_buffer']
        )

        print(
            f"Replay buffer restored: {len(buffer)} transitions"
        )

    total_steps = ckpt.get('total_steps', 0)

    print(f"Starting at step {total_steps}")

    return total_steps


def save_checkpoint(agent, teacher, total_steps, buffer):

    ckpt = {
        key: getattr(agent, key).state_dict()
        for key in _NET_KEYS + _OPT_KEYS
    }

    ckpt.update({

        'teacher_actor': teacher.state_dict(),

        'total_steps': total_steps,
        'total_it': agent.total_it,

        'replay_buffer': buffer.__dict__

    })

    torch.save(
        ckpt,
        WAYPOINT_CHECKPOINT
    )

    print(
        f"Waypoint checkpoint saved: "
        f"{len(buffer)} transitions"
    )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():

    if int(input(
        "Start waypoint-guided TD3 training? (1/0): "
    )) == 0:
        return

    rclpy.init()

    node = RLNode()

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    agent = model_structure.TD3(
        cfg.STATE_DIM,
        128,
        device=device
    )

    buffer = model_structure.ReplayBuffer(
        cfg.STATE_DIM,
        2,
        BUFFER_SIZE
    )

    # Create a separate actor with the same architecture.
    teacher = copy.deepcopy(agent.actor).to(device)

    total_steps = load_training(
        agent,
        buffer,
        teacher,
        device
    )

    # Freeze teacher AFTER loading its checkpoint.
    teacher.eval()

    for param in teacher.parameters():
        param.requires_grad = False

    # -------------------------------------------------------
    # LOAD WORLD INFORMATION
    # -------------------------------------------------------

    goals = cfg.load_goals(cfg.GOALS_FILE)

    waypoint_file = (
        cfg.WORLD_FOLDER / "waypoints.txt"
    )

    waypoint_worlds = load_waypoints(
        waypoint_file
    )

    worlds = sorted(
        (
            w for w in cfg.WORLD_FOLDER.glob('*.sdf')
            if cfg.world_number(w) in goals
            and cfg.world_number(w) in waypoint_worlds
        ),
        key=lambda w: cfg.world_number(w)
    )

    print(
        f"Found {len(worlds)} worlds with goals and waypoints."
    )

    if not worlds:
        raise RuntimeError(
            "No worlds with both goals and waypoints found."
        )

    missing = set(goals) - set(waypoint_worlds)

    if missing:
        print(
            f"WARNING: {len(missing)} worlds have no waypoint data."
        )

    try:

        for pass_idx in range(N_PASSES):

            random.shuffle(worlds)

            for world in worlds:

                world_num = cfg.world_number(world)

                goal_x, goal_y = goals[world_num]

                waypoints = waypoint_worlds[world_num]

                print("\n" + "=" * 60)
                print(f"World {world_num}")
                print(f"Waypoints: {len(waypoints)}")
                print("=" * 60)

                node.reset_cache()

                proc = gaz.open_world(
                    str(world),
                    gui=False,
                    use_slam=False
                )

                try:

                    wait_for_controllers(node)

                    if not node.reward_client.wait_for_service(
                        timeout_sec=30.0
                    ):
                        raise RuntimeError(
                            "Reward service failed to start"
                        )

                    sensor_start = time.monotonic()

                    while not node.ready():

                        rclpy.spin_once(
                            node,
                            timeout_sec=0.1
                        )

                        if (
                            time.monotonic() - sensor_start
                            > 30.0
                        ):
                            raise RuntimeError(
                                "Robot sensors failed to initialise"
                            )

                    # ---------------------------------------------------
                    # EPISODES
                    # ---------------------------------------------------

                    for ep in range(EPISODES_PER_WORLD):

                        if ep > 0:

                            yaw = random.uniform(
                                -SPAWN_YAW_JITTER,
                                SPAWN_YAW_JITTER
                            )

                            if not node.reset_robot_pose(yaw=yaw):

                                print(
                                    "Robot reset failed; "
                                    "skipping remaining episodes."
                                )

                                break

                        # Actual final goal remains published.
                        node.set_goal(goal_x, goal_y)

                        node.reset_reward()

                        result = None
                        t_wait = time.monotonic()

                        while result is None or result.done:

                            node.set_goal(goal_x, goal_y)

                            if result is not None and result.done:
                                node.reset_reward()

                            node.sim_sleep(0.15)

                            result = node.get_reward()

                            if (
                                time.monotonic() - t_wait
                                > 15.0
                            ):
                                raise RuntimeError(
                                    "Reward service failed to reset"
                                )

                        past_reward = result.reward

                        ep_start = node.now()

                        ep_return = 0.0
                        ep_steps = 0

                        waypoint_idx = 0

                        state = node.get_student_observation()

                        terminated = False
                        timed_out = False

                        # ------------------------------------------------
                        # MAIN TRAINING LOOP
                        # ------------------------------------------------

                        while True:

                            # --------------------------------------------
                            # 1. SELECT CURRENT WAYPOINT
                            # --------------------------------------------

                            if waypoint_idx < len(waypoints):

                                waypoint_x, waypoint_y = (
                                    waypoints[waypoint_idx]
                                )

                                dx = (
                                    waypoint_x
                                    - node.model_pose.position.x
                                )

                                dy = (
                                    waypoint_y
                                    - node.model_pose.position.y
                                )

                                waypoint_dist = np.hypot(dx, dy)

                                if waypoint_dist <= WAYPOINT_RADIUS:

                                    print(
                                        f"Reached waypoint "
                                        f"{waypoint_idx + 1}/"
                                        f"{len(waypoints)}"
                                    )

                                    waypoint_idx += 1

                                    continue

                            else:

                                # After the mini-goals, follow actual goal.
                                waypoint_x = goal_x
                                waypoint_y = goal_y

                            # --------------------------------------------
                            # 2. TEACHER OBSERVATION
                            # --------------------------------------------

                            teacher_state = (
                                node.get_teacher_observation(
                                    waypoint_x,
                                    waypoint_y
                                )
                            )

                            # --------------------------------------------
                            # 3. FROZEN TEACHER SELECTS ACTION
                            # --------------------------------------------

                            action = teacher_select_action(
                                teacher,
                                teacher_state,
                                device,
                                noise_std=TEACHER_NOISE_STD
                            )

                            # --------------------------------------------
                            # 4. EXECUTE TEACHER ACTION
                            # --------------------------------------------

                            node.send_action(action)

                            node.sim_sleep(cfg.STEP_DT)

                            result = node.get_reward()

                            if result is None:
                                raise RuntimeError(
                                    "Failed to obtain reward"
                                )

                            net_reward = (
                                result.reward - past_reward
                            )

                            past_reward = result.reward

                            # --------------------------------------------
                            # 5. STUDENT NEXT OBSERVATION
                            # --------------------------------------------

                            next_state = (
                                node.get_student_observation()
                            )

                            terminated = result.done

                            timed_out = (
                                node.now() - ep_start
                                >= cfg.EP_TIME
                            )

                            # --------------------------------------------
                            # 6. STORE IN NORMAL REPLAY BUFFER
                            # --------------------------------------------

                            # IMPORTANT:
                            # State and next_state use the actual final goal.
                            # Action is generated by the frozen teacher.

                            buffer.add(
                                state,
                                action,
                                next_state,
                                net_reward,
                                float(terminated)
                            )
                            if USE_MIRROR_AUG:
                                ms, ma, mns = cfg.mirror_transition(
                                    state, action, next_state
                                )
                                buffer.add(
                                    ms,
                                    ma,
                                    mns,
                                    net_reward,
                                    float(terminated)
                                )

                            # --------------------------------------------
                            # 7. TRAIN STUDENT ACTOR + BOTH CRITICS (TD3+BC)
                            # --------------------------------------------

                            if len(buffer) >= MIN_BUFFER_TO_TRAIN:

                                info = agent.train(
                                    buffer,
                                    bc_weight=BC_WEIGHT
                                )

                                if (
                                    info
                                    and 'actor_loss' in info
                                    and agent.total_it % 200 == 0
                                ):

                                    print(
                                        f"step {total_steps}: "
                                        f"critic={info['critic_loss']:.4f} "
                                        f"actor={info['actor_loss']:.4f} "
                                        f"bc={info.get('bc_loss', 0.0):.4f}"
                                    )

                            # --------------------------------------------
                            # 8. UPDATE EPISODE VARIABLES
                            # --------------------------------------------

                            state = next_state

                            ep_return += net_reward

                            ep_steps += 1
                            total_steps += 1

                            if terminated or timed_out:
                                break

                        # ------------------------------------------------
                        # EPISODE END
                        # ------------------------------------------------

                        node.stop_robot()

                        reached = result.goal_reached

                        outcome = (
                            "GOAL"
                            if reached
                            else (
                                "TIMEOUT"
                                if timed_out
                                else "COLLISION"
                            )
                        )

                        print(
                            f"[pass {pass_idx + 1}] "
                            f"{world.name} "
                            f"ep {ep + 1}/{EPISODES_PER_WORLD}: "
                            f"{outcome} | "
                            f"return={ep_return:.1f} | "
                            f"steps={ep_steps} | "
                            f"waypoints={waypoint_idx}/"
                            f"{len(waypoints)} | "
                            f"total={total_steps}"
                        )

                finally:

                    node.stop_robot()

                    gaz.close_world(proc)

                # Save after each world.
                save_checkpoint(
                    agent,
                    teacher,
                    total_steps,
                    buffer
                )

        print("\nWaypoint-guided TD3 training completed!")

    finally:

        node.stop_robot()

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

