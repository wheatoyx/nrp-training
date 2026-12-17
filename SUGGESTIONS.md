# Model Diagnostics, Code Fixes & Next-Step Suggestions (`taoran_advise`)

Great progress on the waypoint demonstration idea (`train_waypoint.py`)! Using a frozen straight-line teacher with mini-waypoints to populate the replay buffer is a classic off-policy **learning-from-demonstrations** technique, and getting ~70–90% on single-obstacle worlds (73 goals vs 26 collisions in the last quarter of `level_1_veteran.pt`) shows the policy is genuinely learning.

I probed your saved checkpoints (`level_0_master.pt` and `level_1_veteran.pt`) and reviewed your latest commits. Below is a clear breakdown of **why each issue is happening**, **what was fixed in this branch**, and **how to proceed smoothly into the global planner and real-robot stage**.

---

## 1. Root Causes of Current Issues (Verified on Your Checkpoints)

### A. Freezing / Rotating in Place Near Walls (and Occasionally in Empty Worlds)
- **Critic prefers stopping over moving near obstacles**: Probing `level_1_veteran.pt`'s critic when a wall is `0.10–0.12 m` ahead gives:
  - At `0.12 m`: `Q(stop) = +7.2` vs `Q(forward) = -11.9`
  - At `0.10 m`: `Q(stop) = +3.8` vs `Q(forward) = -21.0`
- **Why**: Collision gives `-50` immediately, while idling (`v = 0`) only costs `-0.25/step` (`V_freeze ≈ -25`). Once TD3 pushes `action[0]` toward `-1.0` (`v = 0`), the final `Tanh` layer saturates (near-zero gradient) and small linear noise (`0.15`) gets clipped, trapping the actor in place.
- **Why empty worlds also stalled sometimes**: Switching `GOAL_RADIUS` back to `0.06 m` made early random exploration rarely hit the goal (`level_0` had only 11 goals vs 40 collisions in its first 2,500 steps, causing `a0 < -0.8` to spike to `42.7%` before recovering). Also, in `level_0 -> level_1`, `level_0` completely ignored LiDAR (`v = 0.20 m/s` even at `0.10 m` from a wall), so introducing obstacles caused immediate collisions and shocked the critic into freezing.

### B. Curvy Motion When There Are No Obstacles
- Probing `level_1_veteran.pt` in an open room with the goal **straight ahead (`0°`)** outputs `w = +0.66 rad/s` (strong left bias), and even when the goal is `15°` to the right (`-15°`) it still turns left (`w = +0.33`).
- **Three causes**:
  1. **No angular velocity penalty** in `reward_system.py` (zigzagging and driving straight earn almost identical return).
  2. **Catastrophic forgetting**: Clearing the buffer and training exclusively on obstacle worlds caused the policy to forget straight-line empty-world driving.
  3. **Left/right data imbalance**: Unequal left vs right detours in training worlds / waypoints bias the actor toward one side.

### C. Long Walls & Narrow-Corridor Pitfall
- **Long walls**: With Euclidean distance reward (`REWARD_PER_METRE = 70`), going around a long wall requires temporarily moving sideways/away from the goal (negative progress reward + time/proximity penalties), creating a local minimum. Pure memoryless local RL is not meant to solve long-wall pathfinding—that is the **global planner's job**.
- **Missing recovery trajectories in `train_waypoint.py`**: Because the frozen teacher turns early around waypoints, the buffer rarely sees "close to wall (`0.12 m`) → steer away safely" recovery states. Also, pure TD3 on offline demonstrations suffers from Q-extrapolation drift without a Behavior Cloning (BC) anchor.
- **Narrow corridor trap**: `SAFE_LIDAR_DIST` was `0.18 m`. In a corridor narrower than `0.36 m`, the robot gets penalized by `PROXIMITY_PENALTY` **even when centered**, which will make freezing worse rather than better.
- **Small bugs noticed in `train.py`**:
  - `angular_bias = np.random.choice([-0.0, 0.0])` was always `0.0`, and the `noise` array computed right below it was unused.
  - Updates checked only `len(buffer) >= MIN_BUFFER_TO_TRAIN` without waiting for `exploration_steps >= WARMUP_STEPS`.

---

## 2. Code Fixes Applied in This Branch

All changes remain **100% compatible with your existing `level_0_master.pt` and `level_1_veteran.pt` checkpoints** (same 21-D state and action scaling):

1. **Left-Right Mirror Augmentation (`RL/rl_utils.py`, `RL/train.py`, `RL/train_waypoint.py`)**
   - Added `mirror_transition()` (`-w`, `-sin(err)`, `lidar[::-1]`, `-action[1]`).
   - Every real step adds both the original and mirrored transition to the replay buffer, **doubling data and enforcing left/right steering symmetry** to remove curvy bias.
2. **Anti-Freeze, Straight-Driving & Corridor-Safe Rewards (`src/moving_bot/moving_bot/reward_system.py`, `RL/rl_utils.py`)**
   - Subscribed to `/diff_drive_base_controller/odom` to add:
     - `STALL_PENALTY = 2.5/s` when `v < 0.03 m/s` (combined with `TIME_PENALTY = 2.5/s` and `COLLISION_PENALTY = 40.0`, idling now has discounted value `≈ -54 < -40`, making freezing strictly worse than moving).
     - `ANGULAR_PENALTY = 0.4 * |w| / s` to encourage smooth, straight paths when clear.
   - Lowered `SAFE_LIDAR_DIST` from `0.18 m` → **`0.14 m`** so narrow corridors (~`0.30 m` wide) are not penalized in the center.
   - Restored `GOAL_RADIUS = 0.10 m` (matches both `rl_utils.py` and `reward_system.py`).
3. **TD3+BC & Teacher Jitter for Waypoint Demos (`RL/model_structure.py`, `RL/train_waypoint.py`)**
   - Added optional `bc_weight` in `TD3.train()` using normalized TD3+BC loss (`-lambda * Q + bc_weight * MSE(pi, demo_action)`), enabled with `BC_WEIGHT = 1.5` in `train_waypoint.py` so the student tracks demonstrations reliably without Q-drift.
   - Added mild teacher noise (`TEACHER_NOISE_STD = 0.05`) so demonstration episodes naturally include wall-recovery trajectories.
4. **Cleaned Up `RL/train.py`**
   - Removed dead `angular_bias` / unused `noise` code, balanced exploration noise (`TRA_NOISE_STD = 0.20`, `ANG_NOISE_STD = 0.25`), and restored the `exploration_steps >= WARMUP_STEPS` guard.

> **Before running**: Rebuild your ROS 2 package (`colcon build`) so the updated `reward_system.py` takes effect. You can continue directly from `level_1_veteran.pt` (or `level_0_master.pt`)—no need to discard your checkpoints.

---

## 3. Recommended Training Workflow

1. **Mix 20–30% empty-world maps into every training stage**
   - Put a few `no_obstacles` worlds alongside your `obstacles` / narrow-corridor worlds in `RL/training_worlds/` so the policy stays straight in open space while learning avoidance.
2. **Short demo phase → online fine-tuning**
   - Run `train_waypoint.py` (now with TD3+BC + mirror augmentation) for ~3,000–5,000 steps on mixed worlds (obstacles + corridors + a few empty worlds).
   - Switch to `train.py` (keep the buffer, e.g. `trim_checkpoint.py --keep all`, and enter `0` random steps) for online fine-tuning with the updated anti-freeze reward.
3. **Optional speed / precision tips**
   - In `RL/Sample World.txt`, `<real_time_update_rate>` is currently `1000` (1× real time). Setting it to `0` speeds up headless Gazebo training if your CPU stays stable.
   - *(Only if you ever retrain completely from scratch)*: Since your arenas are `1.8m × 1.8m` and average `min_lidar` is `0.26 m`, lowering `MAX_LIDAR_RANGE` from `3.0 m` to `1.5 m` would double close-range sensitivity (kept at `3.0 m` here so your existing `.pt` models stay compatible).

---

## 4. Don't Over-Optimize Long Walls — Move to Global Planner + Real Robot

Your single-obstacle performance is already close to what a local controller needs. **Do not spend too many days forcing pure RL to navigate around very long walls alone.**

1. **Global Planner + Lookahead Bridge (Python, ~1 day)**
   - Run Nav2's `NavfnPlanner` (or a simple Python A\* on `/map`) to publish `/plan`.
   - In your RL controller node (10 Hz), get robot pose via **TF (`map -> base_footprint`)** (avoids wheel odometry drift), pick a moving lookahead point **`0.5–0.6 m` ahead** on `/plan`, transform it into `base_footprint`, and feed it into your TD3 actor.
   - The global planner handles long walls and turns; your RL actor handles smooth local obstacle avoidance (including unmapped obstacles!).
2. **Real-Robot Benchmarking Checklist**
   - Confirm physical robot specs (wheel radius/separation, max speed, LiDAR mounting orientation) against URDF/YAML.
   - Add a hard **safety stop** on hardware (`if front_min_lidar < 0.12 m: v = 0.0`).
   - Benchmark **Global Planner + TD3** vs **Nav2 (DWB or Regulated Pure Pursuit)** on the exact same maps and start/goal pairs, logging **success rate, collisions, time to goal, path length, and control latency** over 5–10 trials each.
