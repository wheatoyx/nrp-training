import rclpy
from rclpy.node import Node
from gazebo_msgs.msg import ContactsState
from gazebo_msgs.msg import ModelStates
from std_msgs.msg import Float32, Float32MultiArray, Bool
from rl_interfaces.srv import RewardStep
import math


# config
goal_radius = 0.06 # in metres
reward_per_metre = 50
penalty_per_collision = 50.0
penalty_per_time = 0.5
ROBOT_NAME = 'robot'

class RewardMonitor(Node):
    def __init__(self):
        super().__init__('collision_checker')

        self.current_collision = False
        self.collision_just_happened = False
        self.prev_dist = None
        self.curr_dist = None
        self.curr_time = self.get_clock().now().nanoseconds / 1e9
        self.curr_reward = 0.0
        self.done = False

        self.goal_x = None
        self.goal_y = None
        self.robot_x = None
        self.robot_y = None

        self.collision_sub = self.create_subscription(
            ContactsState,
            '/bumper_states',
            self.collision_callback,
            10
        )

        self.model_sub = self.create_subscription(
            ModelStates,
            '/gazebo/model_states',
            self.model_callback,
            10
        )

        self.goal_sub = self.create_subscription(
            Float32MultiArray,
            '/rl/goal',
            self.goal_callback,
            10
        )

        self.reset_sub = self.create_subscription(
            Bool,
            '/rl/reset',
            self.reset_callback,
            10
        )
        
        self.reward_service = self.create_service(
            RewardStep,
            '/rl/get_reward',
            self.update_reward
        )
        
        self.get_logger().info('Reward System Node started, leaves and vines are art')

    def goal_callback(self, msg):
        if len(msg.data) < 2:
            return

        self.goal_x = msg.data[0]
        self.goal_y = msg.data[1]

        self.get_logger().info(
            f'New goal: x={self.goal_x:.3f}, y={self.goal_y:.3f}'
        )

    def reset_callback(self, msg):
        if msg.data:
            self.reset_values()

    def reset_values(self):
        self.prev_dist = None
        self.curr_dist = None

        self.curr_time = (
            self.get_clock().now().nanoseconds / 1e9
        )

        self.curr_reward = 0.0
        self.current_collision = False
        self.collision_just_happened = False
        self.done = False
        self.robot_x = self.robot_y = None

    def collision_callback(self, msg):

        new_collision = len(msg.states) > 0
        # collision started
        if new_collision and not self.current_collision:
            self.collision_just_happened = True
            self.get_logger().info("Collision happened")

        self.current_collision = new_collision
    
    def goal_distance(self):
        return float(math.sqrt( (self.robot_x - self.goal_x)**2 + (self.robot_y - self.goal_y)**2 ))
    
    def check_goal_reached(self):
        if None in (self.robot_x, self.robot_y, self.goal_x, self.goal_y):
            return

        if self.done:
            return

        distance = self.goal_distance()

        if distance <= goal_radius:
            self.done = True
            self.curr_reward += 200.0
            self.get_logger().info("Goal happened")


    def model_callback(self, msg):
        if ROBOT_NAME not in msg.name:
            return

        index = msg.name.index(ROBOT_NAME)
	
        self.robot_x = msg.pose[index].position.x
        self.robot_y = msg.pose[index].position.y
        self.check_goal_reached()
    
    def update_reward(self, request, response):    
        if None in (
            self.robot_x,
            self.robot_y,
            self.goal_x,
            self.goal_y
        ):
            response.reward = self.curr_reward
            response.done = False
            response.valid = False
            return response

        # if episode already ended
        if self.done:
            response.reward = self.curr_reward
            response.done = True
            response.valid = True
            return response

        now = self.get_clock().now()
        dt = now.nanoseconds / 1e9 - self.curr_time
        self.curr_time = now.nanoseconds / 1e9

        time_penalty = penalty_per_time*dt
        collision_penalty=0
        
        collided = self.collision_just_happened
        self.collision_just_happened = False
        collision_penalty = penalty_per_collision if collided else 0.0

        self.curr_dist = self.goal_distance()
        dist_reward = 0.0
        if self.prev_dist is None: # start of run
            self.prev_dist = self.curr_dist
            dist_reward = 0.0
        else:
            dist_reward = (self.prev_dist - self.curr_dist)*reward_per_metre
            self.prev_dist = self.curr_dist

        if collision_penalty > 0:
            self.done = True

        net_reward = dist_reward - collision_penalty - time_penalty
        self.curr_reward += net_reward

        response.reward = float(self.curr_reward)
        response.done = self.done
        response.valid = True

        return response
        # self.publish_reward(net_reward) # publish reward for the training to sees

        # if (collision_penalty != 0):
            
        #     self.get_logger().info(
        #         f'\n'
        #         f'===== REWARD =====\n'
        #         f'Time penalty:     -{time_penalty:.3f}\n'
        #         f'Collision penalty: {collision_penalty:.3f}\n'
        #         f'Nearer to goal reward: {dist_reward:.3f}\n'
        #         f'Reached goal reward: {reach_reward:.3f}\n'
        #         f'------------------\n'
        #         f'Net reward:        {net_reward:.3f}\n'
        #         f'Curr Total reward:        {self.curr_reward:.3f}\n'
        #         f'=================='
        #     )
            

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
