import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
import numpy as np
from collections import deque

class LidarRangeChecker(Node):
    def __init__(self):
        super().__init__('lidar_range_checker')
        
        # Subscription to LiDAR data
        self.lidar_sub = self.create_subscription(LaserScan, '/tbot4/laser/out', self.lidar_callback, 10)

        # Deques to store previous range values for smoothing
        self.front_ranges = deque(maxlen=10)  # Store the last 10 front readings
        self.back_ranges = deque(maxlen=10)   # Store the last 10 back readings
        self.left_ranges = deque(maxlen=10)   # Store the last 10 left readings
        self.right_ranges = deque(maxlen=10)  # Store the last 10 right readings

    def lidar_callback(self, msg):
        # Process LiDAR data to determine ranges
        ranges = np.array(msg.ranges)
        
        # Replace inf values with 0 for easier processing
        ranges[ranges == float('inf')] = 0
        
        # Dynamic range calculation
        # when the robot is new, we might not know which indices in the ranges array
        # correpsonds to front, left, back, right. By writing a program like this we can
        # find the correct indices out.
        front_range = np.mean(np.concatenate((ranges[0:30], ranges[170:200])))
        left_range = np.mean(ranges[20:80])
        back_range = np.mean(np.concatenate((ranges[70:100], ranges[100:130])))
        right_range = np.mean(ranges[120:180])

        self.get_logger().info("********** Dynamic ranges **********")
        self.log_ranges(front_range, left_range, back_range, right_range)

        # Store the ranges in the deques for smoothing
        self.front_ranges.append(front_range)
        self.left_ranges.append(left_range)
        self.back_ranges.append(back_range)
        self.right_ranges.append(right_range)

        # Calculate smoothed ranges
        smoothed_front = np.mean(self.front_ranges)
        smoothed_left = np.mean(self.left_ranges)
        smoothed_back = np.mean(self.back_ranges)
        smoothed_right = np.mean(self.right_ranges)

        self.get_logger().info("********** Smoothed ranges **********")
        self.log_ranges(smoothed_front, smoothed_left, smoothed_back, smoothed_right)


    def log_ranges(self, front_range, left_range, back_range, right_range):
        self.get_logger().info(f'Front Range: {front_range:.2f}, Left Range: {left_range:.2f}, Back Range: {back_range:.2f}, Right Range: {right_range:.2f}')


def main(args=None):
    rclpy.init(args=args)
    node = LidarRangeChecker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
         # Avoid logging after shutdown
        pass
    finally:
        # Always called to ensure proper shutdown
        if rclpy.ok():  # Check if rclpy context is valid before shutting down
            node.stop()  # Ensure resources are freed properly
            rclpy.shutdown()  # Only call shutdown if context is valid

if __name__ == '__main__':
    main()