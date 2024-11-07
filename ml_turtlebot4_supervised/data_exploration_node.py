#!/usr/bin/env python3

import os
import rclpy
from rclpy.node import Node
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class DataExplorationNode(Node):
    def __init__(self):
        super().__init__('data_exploration_node')
        self.get_logger().info("Data Exploration Node has started.")

        # Define file path
        package_name = 'ml_turtlebot4_supervised'
        #sensor_data_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', package_name, 'data', 'sensor_data.csv')
        sensor_data_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', package_name, 'data', 'unit3_augmented_sensor_data.csv')

        # Load and inspect data
        self.load_data(sensor_data_path)
        self.inspect_data()
        self.display_selected_distributions()

    def load_data(self, file_path):
        # Load the CSV file
        self.data = pd.read_csv(file_path, on_bad_lines='skip')
        self.get_logger().info("Data loaded successfully.")

    def inspect_data(self):
        # Display the first few rows of the dataset to understand the structure
        print("First few rows of the dataset:")
        print(self.data.head())

        # Display the transposed view for easier viewing
        print("\nTransposed view of the first few rows:")
        print(self.data.head().T)

        # Display the data types of each column
        print("\nData types of each column:")
        data_types = self.data.dtypes
        print(data_types)

    def display_selected_distributions(self):
        # Plot histogram of LiDAR distances
        print("\nDisplaying Distribution of LiDAR Distance Readings")
        self.data.filter(like='range_').stack().hist(bins=50, color='green', edgecolor='black')
        plt.title("Distribution of LiDAR Distance Readings")
        plt.xlabel("Distance (meters)")
        plt.ylabel("Frequency")
        plt.show()

        # Plot histogram for odom_linear_x
        if 'odom_linear_x' in self.data.columns:
            print("\nDisplaying Distribution of odom_linear_x")
            self.data['odom_linear_x'].hist(bins=50, color='blue', edgecolor='black')
            plt.title("Distribution of odom_linear_x")
            plt.xlabel("Linear Velocity (m/s)")
            plt.ylabel("Frequency")
            plt.show()
        else:
            self.get_logger().warning("Column 'odom_linear_x' not found in data.")

        # Plot histogram for odom_angular_z
        if 'odom_angular_z' in self.data.columns:
            print("\nDisplaying Distribution of odom_angular_z")
            self.data['odom_angular_z'].hist(bins=50, color='purple', edgecolor='black')
            plt.title("Distribution of odom_angular_z")
            plt.xlabel("Angular Velocity (rad/s)")
            plt.ylabel("Frequency")
            plt.show()
        else:
            self.get_logger().warning("Column 'odom_angular_z' not found in data.")

def main(args=None):
    rclpy.init(args=args)
    node = DataExplorationNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
