#!/usr/bin/env python3

import os
import rclpy
from rclpy.node import Node
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import cos, sin, atan2

class LidarVisualizationNode(Node):
    def __init__(self):
        super().__init__('lidar_visualization_node')
        self.get_logger().info("LiDAR Visualization Node started.")

        # File path for the data
        package_name = 'ml_turtlebot4_supervised'
        sensor_data_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', package_name, 'data', 'sensor_data.csv')
        
        # Load the data
        data = pd.read_csv(sensor_data_path, on_bad_lines='skip')
        lidar_columns = data.filter(like='range_')
        odom_x = data['odom_x']
        odom_y = data['odom_y']
        odom_orientation_z = data['odom_orientation_z']
        odom_orientation_w = data['odom_orientation_w']

        # Run the visualization
        self.simulate_lidar_map_visualization(lidar_columns, odom_x, odom_y, odom_orientation_z, odom_orientation_w)

    def get_yaw(self, orientation_z, orientation_w):
        return 2 * atan2(orientation_z, orientation_w)

    def simulate_lidar_map_visualization(self, lidar_data, odom_x, odom_y, orientation_z, orientation_w, interval=0.5):
        plt.ion()
        fig, ax = plt.subplots(figsize=(8, 8))
        trajectory_x, trajectory_y = [], []

        for i in range(len(lidar_data)):
            current_lidar_row = lidar_data.iloc[i].values
            current_x, current_y = odom_x.iloc[i], odom_y.iloc[i]
            yaw = self.get_yaw(orientation_z.iloc[i], orientation_w.iloc[i])
            trajectory_x.append(current_x)
            trajectory_y.append(current_y)
            
            angles = np.linspace(-np.pi, np.pi, len(current_lidar_row))
            valid_ranges, valid_angles = [], []

            for j, r in enumerate(current_lidar_row):
                if r != -1:
                    valid_ranges.append(r)
                    valid_angles.append(angles[j])

            valid_ranges = np.array(valid_ranges)
            valid_angles = np.array(valid_angles)

            x_valid_local = valid_ranges * -np.cos(valid_angles)
            y_valid_local = valid_ranges * -np.sin(valid_angles)

            x_valid_global = current_x + (x_valid_local * cos(yaw) - y_valid_local * sin(yaw))
            y_valid_global = current_y + (x_valid_local * sin(yaw) + y_valid_local * cos(yaw))

            ax.clear()
            ax.scatter(x_valid_global, y_valid_global, color='blue', alpha=0.5, label='LiDAR Readings')
            ax.scatter(current_x, current_y, color='red', marker='x', label='Robot Position')
            ax.plot(trajectory_x, trajectory_y, color='orange', label='Trajectory')
            ax.set_xlim([-6, 6])
            ax.set_ylim([-6, 6])
            ax.grid()
            ax.legend()
            ax.set_title("2D LiDAR Map Visualization")
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            
            plt.pause(interval)
        
        plt.show(block=True)

def main(args=None):
    rclpy.init(args=args)
    node = LidarVisualizationNode()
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
