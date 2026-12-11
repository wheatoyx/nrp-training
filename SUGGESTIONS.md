# Suggestions & Code Fixes (`taoran_advise`)

Great progress on the ROS 2 + Gazebo + TD3 pipeline! **Splitting global planning (classical) and local obstacle avoidance (RL) is the right call**—it is much easier to train and more reliable on a real robot.

---

## 1. Key Fixes Made in This Branch

- **Matched velocity & acceleration limits**: `train.py` commanded `±0.5 m/s` while `diffdrive_bot.yaml` clipped linear speed to `±0.2 m/s`. Now aligned in `RL/rl_utils.py` (`[0, 0.2] m/s` forward, `±1.0 rad/s`), and fixed `min_acceleration: -6.0` in `diffdrive_bot.yaml`.
- **Unified observation & LiDAR scaling**: Created `RL/rl_utils.py` so `train.py` and `watch.py` use the exact same config (`MAX_GOAL_DIST = 2.0m`, fixed `MAX_LIDAR_RANGE = 3.0m`). LiDAR rays are now binned by real angle in `[-pi, pi)` and `-inf` (`< range_min`) is treated as `0.0m` (obstacle), not open space.
- **Fixed reward & collision detection (`reward_system.py`)**:
  - Enabled `use_sim_time=True` so time penalty uses Gazebo time.
  - Added LiDAR collision check (`< 0.095m`) to catch wheel scrapes missed by the chassis bumper, plus a smooth penalty near walls (`< 0.18m`).
  - Set `GOAL_RADIUS = 0.10m`, `TIME_PENALTY = 1.5/s` (discourages freezing), and lowered spawn height from `-z 0.5` to `-z 0.02`.
- **Faster & cleaner training (`train.py`, `diff_launch.py`, `Sample World.txt`)**:
  - Headless Gazebo (`gui:=false`), `slam_toolbox` disabled during training (`use_slam:=false`), and unlocked sim speed (`real_time_update_rate = 0`).
  - Reuses one Gazebo launch for 20 episodes via `/gazebo/set_entity_state` instead of restarting Gazebo every episode.
  - Shuffles worlds, delays training until warmup/buffer is ready, and saves optimizers in checkpoints.
- **Maze wall fix (`generation_wall.cpp`)**: Single-cell walls now keep thickness `t` instead of `size_x = 0`.

> **Before running**: Run `colcon build` in your ROS 2 workspace, and delete any old `td3_checkpoint.pt` so the model trains fresh with the updated observation/action scale.

---

## 2. How to Add the Global Planner (Keep It Simple)

No need to write a C++ Nav2 plugin. Use a simple Python **lookahead waypoint** node:

1. Run a global planner (Nav2 `NavfnPlanner` or a simple Python A\* on `/map`) to publish `/plan`.
2. In your Python RL node (10 Hz):
   - Get robot pose from **TF (`map -> base_footprint`)** instead of raw `/odom` to avoid drift.
   - Pick a point on `/plan` about **0.6–0.8 m ahead** of the robot as the local goal.
   - Feed that local goal + `/scan` into your TD3 actor and publish `/cmd_vel`.

---

## 3. Recommended Next Steps

**Before Dec 18 (Simulation)**
- Add harder local-avoidance training worlds: corridors with offset obstacles, 90° corners, narrow gaps, and varied start angles.
- *(Optional)* If Gazebo is still slow on your laptop, pre-train TD3 in a lightweight 2D Python raycast simulator first, then test/fine-tune in Gazebo.
- Benchmark **Global Planner + TD3** vs **Nav2 (DWB or Regulated Pure Pursuit)** on the same worlds.

**Real-World Phase (2 Weeks)**
- Double-check real robot dimensions, wheel specs, max speed, and LiDAR orientation against your URDF (currently `5.0 kg` for a `12x8 cm` robot).
- Add a simple **safety stop** on hardware (e.g., set `v = 0` if front LiDAR `< 0.12 m`).
- Log 5–10 runs per scenario: **success rate, collisions, time to goal, path length, and inference latency** (bonus: test with an unmapped obstacle placed in a known corridor).
