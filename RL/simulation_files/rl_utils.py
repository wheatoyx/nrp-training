from pathlib import Path
import re
import numpy as np

# Relative paths so the repo runs on any machine without editing paths
RL_DIR = Path(__file__).resolve().parent.parent
WORLD_FOLDER = RL_DIR / 'training_worlds'
GOALS_FILE = WORLD_FOLDER / 'goals.txt'
CHECKPOINT_PATH = RL_DIR / 'td3_checkpoint.pt'

# Shared RL parameters (single source of truth for train.py and watch.py)
N_SECTORS = 16
STATE_DIM = 5 + N_SECTORS          # [v, w, sin(err), cos(err), dist] + lidar
MAX_ACTION = np.array([0.2, 1.0])  # m/s, rad/s (matches diffdrive_bot.yaml)
MAX_GOAL_DIST = 2.0                # metres (avoids squashing short-range distances)
MAX_LIDAR_RANGE = 3.0              # metres (fixed scale for sim-to-real transfer)
GOAL_RADIUS = 0.10                 # metres

STEP_DT = 0.1                      # seconds per control step
EP_TIME = 30.0                     # episode timeout in sim-seconds
ROBOT_NAME = 'robot'

TOPIC_ODOM = '/diff_drive_base_controller/odom'
TOPIC_SCAN = '/scan'
TOPIC_CMD = '/diff_drive_base_controller/cmd_vel_unstamped'
TOPIC_MODEL_STATES = '/gazebo/model_states'


def wrap_angle(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def scale_action(action):
    """Map normalized actor output [-1, 1]^2 to physical (linear_x, angular_z)."""
    # Map linear velocity to [0, v_max] for forward obstacle avoidance;
    # change to `np.clip(action[0], -1.0, 1.0) * MAX_ACTION[0]` if reverse is needed.
    v = float(0.5 * (np.clip(action[0], -1.0, 1.0) + 1.0) * MAX_ACTION[0])
    w = float(np.clip(action[1], -1.0, 1.0) * MAX_ACTION[1])
    return v, w


def process_lidar(scan, n_sectors=N_SECTORS, max_range=MAX_LIDAR_RANGE):
    """Bin beams by actual angle in [-pi, pi) for hardware-agnostic LiDAR input."""
    r = np.asarray(scan.ranges, dtype=np.float32)
    # Treat -inf (< range_min) as obstacle (0.0), and +inf/nan as open space
    r = np.where(np.isneginf(r), 0.0, r)
    r = np.where(np.isfinite(r), r, max_range)
    r = np.clip(r, 0.0, max_range)

    angles = wrap_angle(scan.angle_min + np.arange(len(r), dtype=np.float32) * scan.angle_increment)
    bins = np.clip(np.floor((angles + np.pi) / (2.0 * np.pi) * n_sectors).astype(int), 0, n_sectors - 1)

    sectors = np.full(n_sectors, max_range, dtype=np.float32)
    np.minimum.at(sectors, bins, r)
    return sectors / max_range


def build_observation(pose, twist, scan, goal_x, goal_y):
    """Construct normalized state vector [v, w, sin(err), cos(err), dist, lidar...]."""
    v = float(np.clip(twist.linear.x / MAX_ACTION[0], -1.0, 1.0))
    w = float(np.clip(twist.angular.z / MAX_ACTION[1], -1.0, 1.0))

    q = pose.orientation
    yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    dx = goal_x - pose.position.x
    dy = goal_y - pose.position.y
    err = wrap_angle(np.arctan2(dy, dx) - yaw)
    dist = min(np.hypot(dx, dy) / MAX_GOAL_DIST, 1.0)

    lidar = process_lidar(scan)
    return np.concatenate([[v, w, np.sin(err), np.cos(err), dist], lidar]).astype(np.float32)


def mirror_transition(state, action, next_state):
    """Return left-right mirrored (state, action, next_state)."""
    def flip(s):
        m = np.array(s, dtype=np.float32, copy=True)
        m[1], m[2], m[5:] = -m[1], -m[2], m[5:][::-1]  # flip w, sin(err), and LiDAR sectors
        return m
    a = np.array(action, dtype=np.float32, copy=True)
    a[1] = -a[1]  # flip commanded angular velocity
    return flip(state), a, flip(next_state)


def load_goals(path):
    """Parse 'world_num goal_x goal_y' lines into {world_num: (x, y)}."""
    goals = {}
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 3:
                goals[int(parts[0])] = (float(parts[1]), float(parts[2]))
    return goals


def world_number(world_path):
    m = re.match(r'WORLD(\d+)_', world_path.name)
    return int(m.group(1)) if m else None
