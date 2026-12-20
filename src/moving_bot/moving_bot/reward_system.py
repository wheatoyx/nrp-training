import math
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from gazebo_msgs.msg import ContactsState, ModelStates
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray, Bool
from rl_interfaces.srv import RewardStep


# Reward config
GOAL_RADIUS = 0.10           # metres
GOAL_REWARD = 100.0
REWARD_PER_METRE = 70.0
COLLISION_PENALTY = 40.0
TIME_PENALTY = 2.5           # per sim-second
STALL_PENALTY = 2.5          # per sim-second when linear_v < STALL_VEL_THRESH
STALL_VEL_THRESH = 0.04      # m/s
ANGULAR_PENALTY = 0.4        # per sim-second * |angular_w|
PROXIMITY_PENALTY = 4.0      # per sim-second within SAFE_LIDAR_DIST
COLLISION_LIDAR_DIST = 0.095 # metres
SAFE_LIDAR_DIST = 0.14       # metres
ROBOT_NAME = 'robot'


class RewardMonitor(Node):
    def __init__(self):
        # Always use Gazebo sim time so dt stays consistent regardless of sim speed
        super().__init__(
            'collision_checker',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)],
        )
        self.goal_x = self.goal_y = None
        self.reset_values()

        self.create_subscription(ContactsState, '/bumper_states', self.collision_callback, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.create_subscription(Odometry, '/diff_drive_base_controller/odom', self.odom_callback, 10)
        self.create_subscription(ModelStates, '/gazebo/model_states', self.model_callback, 10)
        self.create_subscription(Float32MultiArray, '/rl/goal', self.goal_callback, 10)
        self.create_subscription(Bool, '/rl/reset', self.reset_callback, 10)
        self.create_service(RewardStep, '/rl/get_reward', self.update_reward)

        self.get_logger().info('Reward System Node started')

    def goal_callback(self, msg):
        if len(msg.data) >= 2:
            self.goal_x, self.goal_y = float(msg.data[0]), float(msg.data[1])

    def odom_callback(self, msg):
        self.linear_v = float(msg.twist.twist.linear.x)
        self.angular_w = float(msg.twist.twist.angular.z)

    def reset_callback(self, msg):
        if msg.data:
            self.reset_values()

    def reset_values(self):
        self.prev_dist = None
        self.curr_time = self.get_clock().now().nanoseconds / 1e9
        self.curr_reward = 0.0
        self.collision_just_happened = False
        self.done = False
        self.robot_x = self.robot_y = self.min_lidar = None
        self.linear_v = self.angular_w = 0.0
        self.goal_reached = False

    def collision_callback(self, msg):
        if not self.done and len(msg.states) > 0:
            self.collision_just_happened = True

    def scan_callback(self, msg):
        # Treat -inf (< range_min) as 0.0m, and ignore +inf/nan (clear space)
        min_r = msg.range_max
        for r in msg.ranges:
            if r == float('-inf'):
                min_r = 0.0
                break
            if math.isfinite(r) and 0.0 <= r < min_r:
                min_r = r

        self.min_lidar = min_r
        if not self.done and min_r < COLLISION_LIDAR_DIST:
            self.collision_just_happened = True

    def goal_distance(self):
        return float(math.hypot(self.robot_x - self.goal_x, self.robot_y - self.goal_y))

    def model_callback(self, msg):
        if ROBOT_NAME not in msg.name:
            return
        idx = msg.name.index(ROBOT_NAME)
        self.robot_x = msg.pose[idx].position.x
        self.robot_y = msg.pose[idx].position.y
        if not self.done and not self.collision_just_happened and self.goal_x is not None and self.goal_distance() <= GOAL_RADIUS:
            self.done = True
            self.goal_reached = True
            self.curr_reward += GOAL_REWARD

    def update_reward(self, request, response):
        ready = None not in (self.robot_x, self.robot_y, self.goal_x, self.goal_y, self.min_lidar)
        if not ready or self.done:
            response.reward = float(self.curr_reward)
            response.done = bool(self.done and ready)
            response.valid = ready
            response.goal_reached = self.goal_reached
            return response

        now_sec = self.get_clock().now().nanoseconds / 1e9
        dt = max(0.0, now_sec - self.curr_time)
        self.curr_time = now_sec

        collided = self.collision_just_happened
        self.collision_just_happened = False
        collision_penalty = COLLISION_PENALTY if collided else 0.0

        curr_dist = self.goal_distance()
        dist_reward = 0.0 if self.prev_dist is None else (self.prev_dist - curr_dist) * REWARD_PER_METRE
        self.prev_dist = curr_dist

        # Smooth penalty when approaching obstacles before actual collision
        prox_penalty = 0.0
        if self.min_lidar < SAFE_LIDAR_DIST:
            prox_penalty = PROXIMITY_PENALTY * (SAFE_LIDAR_DIST - self.min_lidar) / SAFE_LIDAR_DIST * dt

        # Stall and angular velocity penalties
        stall_penalty = STALL_PENALTY * dt if self.linear_v < STALL_VEL_THRESH else 0.0
        angular_penalty = ANGULAR_PENALTY * abs(self.angular_w) * dt

        if collided:
            self.done = True

        self.curr_reward += (
            dist_reward - collision_penalty - TIME_PENALTY * dt
            - prox_penalty - stall_penalty - angular_penalty
        )
        response.reward = float(self.curr_reward)
        response.done = self.done
        response.valid = True
        response.goal_reached = self.goal_reached
        return response


def main():
    rclpy.init()
    node = RewardMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
