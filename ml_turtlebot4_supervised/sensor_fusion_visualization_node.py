#!/usr/bin/env python3

import os
import rclpy
from rclpy.node import Node
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import atan2, cos, sin

class SensorFusionVisualizationNode(Node):
    def __init__(self):
        super().__init__('sensor_fusion_visualization_node')
        self.get_logger().info("Sensor Fusion Visualization Node started.")

        # File path for the data
        package_name = 'ml_turtlebot4_supervised'
        sensor_data_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', package_name, 'data', 'sensor_data.csv')
        
        # Load the data
        data = pd.read_csv(sensor_data_path, on_bad_lines='skip')
        lidar_columns = data.filter(like='range_')
        odom_x = data['odom_x']
        odom_y = data['odom_y']
        odom_orientation_x = data['odom_orientation_x']
        odom_orientation_y = data['odom_orientation_y']
        odom_orientation_z = data['odom_orientation_z']
        odom_orientation_w = data['odom_orientation_w']

        # Run the visualization
        self.sensor_fusion_visualization(lidar_columns, odom_x, odom_y, odom_orientation_x, odom_orientation_y, odom_orientation_z, odom_orientation_w)

    # Function to convert quaternion to yaw (assuming no roll and pitch for 2D robot navigation)
    def quaternion_to_yaw(self, orientation_x, orientation_y, orientation_z, orientation_w):
        # Yaw calculation based on quaternion -> Euler conversion
        siny_cosp = 2 * (orientation_w * orientation_z + orientation_x * orientation_y)
        cosy_cosp = 1 - 2 * (orientation_y * orientation_y + orientation_z * orientation_z)
        yaw = atan2(siny_cosp, cosy_cosp)
        return yaw

    def sensor_fusion_visualization(self, lidar_data, odom_x, odom_y, odom_orientation_x, odom_orientation_y, odom_orientation_z, odom_orientation_w, interval=0.5):
        plt.ion()  # Turn on interactive mode for updates

        # Create a figure for the sensor fusion visualization
        fig_fusion, ax_fusion = plt.subplots(figsize=(10, 10))

        # Accumulate the robot trajectory points for plotting
        trajectory_x = []
        trajectory_y = []

        # Loop through each row of the LiDAR data to simulate real-time readings
        for i in range(len(lidar_data)):
            # Get the current row of LiDAR and odometry data
            current_lidar_row = lidar_data.iloc[i].values
            current_x = odom_x.iloc[i]
            current_y = odom_y.iloc[i]

            # Calculate the yaw (rotation) of the robot from the quaternion
            yaw = self.quaternion_to_yaw(
                odom_orientation_x.iloc[i],
                odom_orientation_y.iloc[i],
                odom_orientation_z.iloc[i],
                odom_orientation_w.iloc[i]
            )

            # Accumulate robot's trajectory
            trajectory_x.append(current_x)
            trajectory_y.append(current_y)

            # Create an array of angles for all readings (assumed to be from -π to π)
            angles = np.linspace(-np.pi, np.pi, len(current_lidar_row))

            # Create arrays for valid ranges and angles
            valid_ranges = []
            valid_angles = []

            for j, r in enumerate(current_lidar_row):
                if r != -1:  # Valid range
                    valid_ranges.append(r)
                    valid_angles.append(angles[j])

            # Convert lists to numpy arrays for calculations
            valid_ranges = np.array(valid_ranges)
            valid_angles = np.array(valid_angles)

            # Convert polar coordinates to cartesian coordinates in the local robot frame
            x_valid_local = valid_ranges * np.cos(valid_angles)
            y_valid_local = valid_ranges * np.sin(valid_angles)

            # Transform these points to the global frame using the robot's position and yaw
            x_valid_global = current_x + (x_valid_local * -cos(yaw) - y_valid_local * -sin(yaw))
            y_valid_global = current_y + (x_valid_local * -sin(yaw) + y_valid_local * -cos(yaw))
            
            ax_fusion.clear()
            # Plot valid ranges (LiDAR readings) in the global frame
            ax_fusion.scatter(x_valid_global, y_valid_global, color='blue', label='LiDAR Readings', alpha=0.5)

            # Plot the robot's current position in the map
            ax_fusion.scatter(current_x, current_y, color='red', marker='x', label='Current Robot Position', s=100)

            # Plot the robot's trajectory
            ax_fusion.plot(trajectory_x, trajectory_y, color='orange', label='Robot Trajectory', linewidth=2)

            # Add an arrow showing the direction of the robot (based on yaw)
            arrow_length = 0.5  # Adjust the length of the arrow
            ax_fusion.arrow(current_x, current_y, arrow_length * cos(yaw), arrow_length * sin(yaw),
                            head_width=0.2, head_length=0.2, fc='green', ec='green')

            # Set map titles and labels
            ax_fusion.set_title("Sensor Fusion: LiDAR and Odometry (Step {})".format(i+1))
            ax_fusion.set_xlabel("X (m)")
            ax_fusion.set_ylabel("Y (m)")
            ax_fusion.set_xlim([-7, 7])  # Adjust based on environment
            ax_fusion.set_ylim([-7, 7])
            ax_fusion.grid()
            ax_fusion.legend()
            
            # Display the plot
            plt.pause(interval)
        
        # Keep the plot windows open at the end of the loop
        plt.show(block=True)



def main(args=None):
    rclpy.init(args=args)
    node = SensorFusionVisualizationNode()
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
