import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from tf_transformations import euler_from_quaternion  # Import the transformation

import random
import numpy as np
import time

class RecoveryNode(Node):

    def __init__(self):
        super().__init__('recovery_node')
        self.laser_subscription = self.create_subscription(
            LaserScan,
            '/tbot4/laser/out',
            self.laser_callback,
            10
        )
        self.odom_subscription = self.create_subscription(
            Odometry,
            '/tbot4/odom',
            self.odom_callback,
            10
        )
        self.velocity_publisher = self.create_publisher(Twist, '/tbot4/cmd_vel', 10)
        self.timer1 = self.create_timer(0.2, self.move_robot)
        self.timer2 = self.create_timer(0.1, self.check_stuck)

        self.front_range_mean = float('inf')
        self.left_range_mean = float('inf')
        self.back_range_mean = float('inf')
        self.right_range_mean = float('inf')

        self.front_range_min = float('inf')
        self.left_range_min = float('inf')
        self.back_range_min = float('inf')
        self.right_range_min = float('inf')

        self.safety_front_threshold = 0.5  # Stop if obstacle is closer than 0.5 meters
        self.safety_side_threshold = 0.4 # Turn if obstacle is closer than 0.3 meters
        self.safety_back_threshold = 0.3 # Turn if obstacle is closer than 0.2 meters

        self.last_pose = None
        self.current_pose = None
        self.current_yaw = None
        self.last_yaw = None

        self.is_stuck = False
        self.stuck_start_time = None
        self.stuck_duration_threshold = 1.0
        self.stuck_distance_threshold = 0.0001
        self.stuck_yaw_threshold = 0.01
        self.recovery_in_progress = False

        self.turn_direction = None  # Track last turn direction (None, 'left', or 'right')
        self.turn_start_time = None  # Time when the last turn started
        self.turn_duration_threshold = 0.5  # Duration to persist in a turn (in seconds)

        self.vel_linear_x = 0.0
        self.vel_angular_z = 0.0

        self.front_recovery_flag = False
        self.back_recovery_flag = False
        self.left_recovery_flag = False
        self.right_recovery_flag = False

        # Random velocity ranges as class variables for flexibility
        self.backward_velocity_range = (-0.5, -0.1)  # Range for backward linear velocity
        self.forward_velocity_range = (0.1, 0.5)     # Range for forward linear velocity

        self.left_turn_velocity_range = (0.8, 1.5)   # Range for turning left (angular velocity)
        self.right_turn_velocity_range = (-1.5, -0.8) # Range for turning right (angular velocity)
        self.rotate_in_place_velocity_range = (-0.8, 0.8) # Range for rotation (angular velocity)

    def laser_callback(self, msg):
        if msg is None or len(msg.ranges) == 0:
            self.get_logger().error("Laser scan data missing or invalid.")
            return

        valid_ranges = np.array(msg.ranges)

        # If all LiDAR values are 'inf', log a warning
        if np.all(valid_ranges == float('inf')):
            self.get_logger().error("All laser scan values are 'inf'. Possible sensor failure.")
            return

        window_size = 10
        fallback_value = 0.5
        # Iterate over the valid_ranges array
        for i in range(len(valid_ranges)):
            if valid_ranges[i] == float('inf'):
                # Get a window of nearby valid values (within the specified window size)
                start_idx = max(0, i - window_size)
                end_idx = min(len(valid_ranges), i + window_size + 1)
                neighbors = valid_ranges[start_idx:end_idx]

                # Take the mean of the non-inf neighbors
                valid_neighbors = neighbors[neighbors != float('inf')]

                # Replace inf with the mean of the valid neighbors, or use fallback value
                if len(valid_neighbors) > 0:
                    valid_ranges[i] = np.mean(valid_neighbors)
                    #self.get_logger().info(f'Replaced inf value at index {i} with mean of valid neighbors: {valid_ranges[i]}')
                else:
                    valid_ranges[i] = fallback_value  # Use a fallback value if no valid neighbors exist

        # Define relevant regions for decision-making
        front_range = np.concatenate((valid_ranges[0:30], valid_ranges[170:200]))
        left_range = valid_ranges[20:80]
        back_range = np.concatenate((valid_ranges[70:100], valid_ranges[100:130]))
        right_range = valid_ranges[120:180]

        # Calculate the closest obstacle in each region
        self.front_range_mean = np.mean(front_range)
        self.left_range_mean = np.mean(left_range)
        self.back_range_mean = np.mean(back_range)
        self.right_range_mean = np.mean(right_range)

        self.front_range_min = np.min(front_range)
        self.left_range_min = np.min(left_range)
        self.back_range_min = np.min(back_range)
        self.right_range_min = np.min(right_range)

    def odom_callback(self, msg):
        if msg is None:
            self.get_logger().error("Odometry data missing.")
            return

        # Ensure that odometry contains valid position data
        if msg.pose.pose.position is None:
            self.get_logger().error("Odometry data does not contain valid position information.")
            return
        self.current_pose = (msg.pose.pose.position.x, msg.pose.pose.position.y)

        # Extract orientation (quaternion)
        orientation_q = msg.pose.pose.orientation
        quaternion = [orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w]

        # Convert quaternion to Euler angles (roll, pitch, yaw)
        _, _, yaw = euler_from_quaternion(quaternion)

        # Store the current yaw (z-rotation)
        self.current_yaw = yaw
 
    def check_stuck(self):
        # Skip movement if recovery is in progress
        if self.recovery_in_progress:
            self.get_logger().info('Recovery in progress, skipping check_stuck command.')
            return

        moved_distance = None
        if self.current_pose is not None:
            self.get_logger().info(f"Current pose - position.x: {self.current_pose[0]} and position.y min: {self.current_pose[1]}")
        if self.last_pose is not None:
            self.get_logger().info(f"Last pose - position.x: {self.last_pose[0]} and position.y min: {self.last_pose[1]}")
            self.get_logger().info(f"Distance in positions x: {self.last_pose[0] - self.current_pose[0]}")
            self.get_logger().info(f"Distance in positions y: {self.last_pose[1] - self.current_pose[1]}")
            moved_distance = self.get_distance(self.last_pose, self.current_pose)
            self.get_logger().info(f"Distance in positions: {moved_distance}")

        if self.last_yaw is not None and self.current_yaw is not None:
            # Calculate the yaw change
            yaw_change = abs(self.last_yaw - self.current_yaw)
            self.get_logger().info(f"Yaw change: {yaw_change}")

        if moved_distance is not None and moved_distance > 0.01:
            self.back_recovery_flag = False
            self.right_recovery_flag = False
            self.front_recovery_flag = False
            self.left_recovery_flag = False
            self.get_logger().info(f"All recovery flags set to False.")

        if moved_distance is not None and moved_distance < self.stuck_distance_threshold:
            if yaw_change is not None and yaw_change < self.stuck_yaw_threshold:
                # Check if the robot has been stuck for the specified duration
                if not self.is_stuck:
                    # First time the robot is detected as stuck
                    self.stuck_start_time = time.time()
                    self.is_stuck = True
                elif time.time() - self.stuck_start_time >= self.stuck_duration_threshold:
                    self.get_logger().info('Robot is stuck!')
                    self.perform_recovery()
        else:
            self.is_stuck = False
            self.stuck_start_time = None

        self.last_pose = self.current_pose
        self.last_yaw = self.current_yaw

    def perform_recovery(self):
        """Initiate a non-blocking recovery sequence."""
        self.recovery_in_progress = True
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        
        # Get the ranges of the four regions
        front_clearance = self.front_range_mean
        left_clearance = self.left_range_mean
        right_clearance = self.right_range_mean
        back_clearance = self.back_range_mean

        # Find the direction with the highest clearance (largest mean distance)
        max_clearance = max(front_clearance, left_clearance, right_clearance, back_clearance)
        self.get_logger().info(f"Clearances (mean ranges) - Front: {front_clearance:.2f}, Left: {left_clearance:.2f}, Right: {right_clearance:.2f}, Back: {back_clearance:.2f}")

        # Decision: Rotate toward the clearest direction
        if self.front_recovery_flag and self.back_recovery_flag and self.left_recovery_flag and self.right_recovery_flag:
            self.get_logger().info('All recovery flags are True.')
            twist.linear.x = 0.0
            twist.angular.z = random.uniform(self.rotate_in_place_velocity_range[0], self.rotate_in_place_velocity_range[1])
        elif max_clearance == front_clearance and not self.front_recovery_flag:
            # In case the front is the clearest, rotate to avoid obstacles but stay in the same general direction
            self.get_logger().info('Front is the clearest, rotating randomly to adjust.')
            twist.angular.z = random.uniform(self.rotate_in_place_velocity_range[0], self.rotate_in_place_velocity_range[1])  # Randomly rotate in place
            twist.linear.x = random.uniform(self.forward_velocity_range[0], self.forward_velocity_range[1])
            self.front_recovery_flag = True

        elif max_clearance == left_clearance and not self.left_recovery_flag:
            self.get_logger().info('Turning left toward the clearest direction.')
            twist.angular.z = random.uniform(self.left_turn_velocity_range[0], self.left_turn_velocity_range[1])
            self.left_recovery_flag = True

        elif max_clearance == right_clearance and not self.right_recovery_flag:
            self.get_logger().info('Turning right toward the clearest direction.')
            twist.angular.z = random.uniform(self.right_turn_velocity_range[0], self.right_turn_velocity_range[1])
            self.right_recovery_flag = True

        elif max_clearance == back_clearance and not self.back_recovery_flag:
            self.get_logger().info('Back is the clearest, moving backward.')
            twist.linear.x = random.uniform(self.backward_velocity_range[0], self.backward_velocity_range[1])
            twist.angular.z = random.uniform(self.rotate_in_place_velocity_range[0], self.rotate_in_place_velocity_range[1])
            self.back_recovery_flag = True
        else:
            # Fallback recovery in case no direction has enough clearance or flags are blocking
            self.get_logger().info('Fallback recovery: Rotating in place.')
            twist.angular.z = random.uniform(self.rotate_in_place_velocity_range[0], self.rotate_in_place_velocity_range[1])
            twist.linear.x = 0.0  # Stop forward motion, just rotate


        # Dynamic recovery timing based on proximity to obstacles
        recovery_duration = 1.0
        if max_clearance == front_clearance:
            recovery_duration = 1.5  # Quicker adjustment for front clearance
        elif max_clearance == left_clearance or max_clearance == right_clearance:
            recovery_duration = 2.0  # Longer time for lateral moves
        elif max_clearance == back_clearance:
            recovery_duration = 2.0  # Slow down backward motion for safety

        # Publish the recovery movement
        self.velocity_publisher.publish(twist)

        # Set a timer to stop recovery after 'recovery_duration'
        self.recovery_timer = self.create_timer(recovery_duration, self.end_recovery)

    def end_recovery(self):
        """End the recovery sequence by stopping the robot's movement."""
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.velocity_publisher.publish(twist)
        self.get_logger().info('Recovery complete.')
        self.recovery_in_progress = False

        if self.recovery_timer:
            self.recovery_timer.cancel()


    def get_distance(self, pose1, pose2):
        return ((pose1[0] - pose2[0]) ** 2 + (pose1[1] - pose2[1]) ** 2) ** 0.5

    def move_robot(self):
        if self.recovery_in_progress:
            self.get_logger().info('Recovery in progress, skipping move command.')
            return  # Skip any movement if recovery is in progress

        twist = Twist()
        current_time = time.time()

        # Reset turn direction after the cooldown and dynamically adjust the turn duration
        if abs(self.vel_angular_z) > 1.0:  # Sharper turn (larger angular velocity)
            self.turn_duration_threshold = 1.5  # Longer persistence for sharper turns
        else:
            self.turn_duration_threshold = 0.5  # Shorter persistence for gentle turns

        # If a turn direction is active, persist in that direction for turn_duration
        if self.turn_direction is not None and current_time - self.turn_start_time < self.turn_duration_threshold:
            twist.linear.x = 0.0  # Stop forward motion during turn
            twist.angular.z =  self.vel_angular_z
            self.velocity_publisher.publish(twist)
            return

        self.turn_direction = None  # Reset turn direction after completing the cooldown

            
        # Obstacle detection logic
        if (self.front_range_mean < self.safety_front_threshold and self.front_range_min < self.safety_front_threshold):
            self.get_logger().info(f"Obstacle detected ahead mean: {self.front_range_mean} and with min: {self.front_range_min} meters! Threshold is {self.safety_front_threshold} meters.")
            # No obstacle, move forward with some random angular movement
            self.get_logger().info(f"No obstacles detected. Moving backward.\nFront mean range: {self.front_range_mean} min range: {self.front_range_min} meters\nLeft mean range: {self.left_range_mean} min range: {self.left_range_min}\nRight mean range: {self.right_range_mean} min range: {self.right_range_min}")
            self.vel_linear_x= random.uniform(self.backward_velocity_range[0], self.backward_velocity_range[1])
            self.vel_angular_z = random.uniform(self.rotate_in_place_velocity_range[0], self.rotate_in_place_velocity_range[1])

            # Start the cooldown for the turn
            self.turn_start_time = current_time
            self.turn_direction = 'backward_turn'

        elif (self.left_range_mean < self.safety_side_threshold and self.left_range_min < self.safety_side_threshold):
            self.get_logger().info(f"Side obstacle detected on the left with mean: {self.left_range_mean} and min: {self.left_range_min} meters! Threshold is {self.safety_side_threshold} meters.")
            self.vel_linear_x = 0.0  # Stop moving forward
            self.vel_angular_z = random.uniform(self.right_turn_velocity_range[0], self.right_turn_velocity_range[1])  # Turn right
            # Start the cooldown for the turn
            self.turn_start_time = current_time
            self.turn_direction = 'right_turn'

        elif (self.right_range_mean < self.safety_side_threshold and self.right_range_min < self.safety_side_threshold):
            self.get_logger().info(f"Side obstacle detected on the right with mean: {self.right_range_mean} and min: {self.right_range_min} meters! Threshold is {self.safety_side_threshold} meters.")
            self.vel_linear_x = 0.0  # Stop moving forward
            self.vel_angular_z = random.uniform(self.left_turn_velocity_range[0], self.left_turn_velocity_range[1])
            # Start the cooldown for the turn
            self.turn_start_time = current_time
            self.turn_direction = 'left_turn'

        elif (self.back_range_mean < self.safety_back_threshold and self.back_range_min < self.safety_back_threshold):
            self.get_logger().info(f"Obstacle detected behind. Mean: {self.back_range_mean}, Min: {self.back_range_min}. Initiating recovery.")
            self.vel_linear_x = random.uniform(self.forward_velocity_range[0], self.forward_velocity_range[1])
            self.vel_angular_z = random.uniform(self.rotate_in_place_velocity_range[0], self.rotate_in_place_velocity_range[1])
            # Start the cooldown for the turn
            self.turn_start_time = current_time
            self.turn_direction = 'forward_turn'

        elif (self.front_range_mean > self.safety_front_threshold and self.front_range_min > self.safety_front_threshold):
            # No obstacle, move forward with some random angular movement
            self.get_logger().info(f"No obstacles detected. Moving forward.\nFront mean range: {self.front_range_mean} min range: {self.front_range_min} meters\nLeft mean range: {self.left_range_mean} min range: {self.left_range_min}\nRight mean range: {self.right_range_mean} min range: {self.right_range_min}")
            self.vel_linear_x = random.uniform(self.forward_velocity_range[0], self.forward_velocity_range[1])
            self.vel_angular_z = random.uniform(self.rotate_in_place_velocity_range[0], self.rotate_in_place_velocity_range[1])

        else:
            self.get_logger().info(f"Rotate randomly (mean ranges) - Front: {self.front_range_mean:.2f}, Left: {self.left_range_mean:.2f}, Right: {self.right_range_mean:.2f}, Back: {self.back_range_mean:.2f}")
            self.get_logger().info(f"Rotate randomly (min ranges) - Front: {self.front_range_min:.2f}, Left: {self.left_range_min:.2f}, Right: {self.right_range_min:.2f}, Back: {self.back_range_min:.2f}")
            random_rotate_angular = random.uniform(self.rotate_in_place_velocity_range[0], self.rotate_in_place_velocity_range[1])
            self.vel_linear_x = 0.0  # Stop moving forward
            self.vel_angular_z = random_rotate_angular
            if random_rotate_angular > 0:
                self.turn_direction = 'left_turn'  # Persist in left turn
                self.turn_start_time = current_time
            elif random_rotate_angular < 0:
                self.turn_direction = 'right_turn'  # Persist in left turn
                self.turn_start_time = current_time
                
        twist.linear.x = self.vel_linear_x
        twist.angular.z = self.vel_angular_z
        self.velocity_publisher.publish(twist)

def main(args=None):
    rclpy.init(args=args)
    node = RecoveryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
         # Avoid logging after shutdown
        pass
    finally:
        # Always called to ensure proper shutdown
        if rclpy.ok():  # Check if rclpy context is valid before shutting down
            node.destroy_node()  # Ensure resources are freed properly
            rclpy.shutdown()  # Only call shutdown if context is valid

if __name__ == '__main__':
    main()
