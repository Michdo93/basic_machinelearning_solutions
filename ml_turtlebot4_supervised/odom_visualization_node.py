#!/usr/bin/env python3

import os
import rclpy
from rclpy.node import Node
import pandas as pd
import matplotlib.pyplot as plt

class OdometryVisualizationNode(Node):
    def __init__(self):
        super().__init__('odometry_visualization_node')
        self.get_logger().info("Odometry Visualization Node started.")

        # File path for the data
        package_name = 'ml_turtlebot4_supervised'
        sensor_data_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', package_name, 'data', 'sensor_data.csv')
        
        # Load the data
        data = pd.read_csv(sensor_data_path, on_bad_lines='skip')
        odom_x = data['odom_x']
        odom_y = data['odom_y']
        odom_orientation_z = data['odom_orientation_z']
        
        # Plot trajectory
        plt.figure(figsize=(8, 8))
        plt.scatter(odom_x, odom_y, c='b', s=1)
        plt.title("Robot's Trajectory (x, y)")
        plt.xlabel('X Position (m)')
        plt.ylabel('Y Position (m)')
        plt.grid(True)
        plt.show()

        # Plot orientation over time
        plt.figure(figsize=(10, 6))
        plt.plot(odom_orientation_z)
        plt.title("Robot's Orientation Over Time (Yaw)")
        plt.xlabel('Time (index)')
        plt.ylabel('Yaw (radians)')
        plt.grid(True)
        plt.show()

def main(args=None):
    rclpy.init(args=args)
    node = OdometryVisualizationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        # Avoid logging after shutdown
        pass
    finally:
        if rclpy.ok():  # Check if rclpy context is valid before shutting down
            node.stop()  # Ensure resources are freed properly
            rclpy.shutdown()  # Only call shutdown if context is valid

if __name__ == '__main__':
    main()
