#!/usr/bin/env python3

import os
import rclpy
from rclpy.node import Node
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class DataFeatureProcessingNode(Node):
    def __init__(self):
        super().__init__('data_feature_processing_node')

        # Define file paths
        self.input_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'data', 'sensor_data.csv')
        self.output_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'data', 'unit3_feature_engineered_dataframe.csv')

        # Start feature processing
        self.create_obstacle_features()

    def create_obstacle_features(self):
        try:
            # Load original sensor data
            data = pd.read_csv(self.input_path, on_bad_lines='skip')
            self.get_logger().info(f"Original sensor data loaded from {self.input_path}")

            # Process LiDAR data for minimum, mean, and variance in each region
            lidar_data = data.filter(like='range_')
            obstacle_features = self.generate_obstacle_features(lidar_data)

            # Add odometry data and obstacle features to final DataFrame
            feature_data = pd.concat([data[['odom_linear_x', 'odom_angular_z']], obstacle_features], axis=1)
            feature_data.to_csv(self.output_path, index=False)
            self.get_logger().info(f"Feature engineered data saved to '{self.output_path}'")

            # Plot the distributions
            self.plot_distributions(feature_data)

        except Exception as e:
            self.get_logger().error(f"Error during feature engineering: {e}")

        # Check if both data have been printed to shut down
        self.check_shutdown()

    def plot_distributions(self, df):
        """Plot the distributions of odom_linear_x, odom_angular_z, and obstacle features in the dataset."""
        plt.figure(figsize=(15, 10))

        # Plot odom_linear_x distribution
        plt.subplot(3, 2, 1)
        plt.hist(df['odom_linear_x'], bins=50, color='blue', edgecolor='black')
        plt.xlabel('Linear Velocity (m/s)')
        plt.ylabel('Frequency')
        plt.title('Distribution of odom_linear_x')

        # Plot odom_angular_z distribution
        plt.subplot(3, 2, 2)
        plt.hist(df['odom_angular_z'], bins=50, color='purple', edgecolor='black')
        plt.xlabel('Angular Velocity (rad/s)')
        plt.ylabel('Frequency')
        plt.title('Distribution of odom_angular_z')

        # Plot min, mean, and variance for each region
        for i, region in enumerate(['front', 'left', 'back', 'right'], start=3):
            plt.subplot(3, 2, i)
            plt.hist(df[f'{region}_mean'], bins=50, color='orange', edgecolor='black', alpha=0.5, label=f'{region} Mean')
            plt.hist(df[f'{region}_min'], bins=50, color='green', edgecolor='black', alpha=0.5, label=f'{region} Min')
            plt.hist(df[f'{region}_var'], bins=50, color='red', edgecolor='black', alpha=0.5, label=f'{region} Var')
            plt.xlabel('Distance (m)')
            plt.ylabel('Frequency')
            plt.title(f'{region.capitalize()} Region Features')
            plt.legend()

        # Display the plots
        plt.tight_layout()
        plt.show()

    def check_shutdown(self):
        self.get_logger().info("Press Ctrl + C to return to terminal.")

    def generate_obstacle_features(self, lidar_data):
        """Generate min, mean, and variance features for each defined region."""
        obstacle_features = pd.DataFrame()

        # Replace -1 (out-of-range) with NaN for valid calculations
        valid_ranges = lidar_data.replace(-1, np.nan).values

        # Define regions based on LiDAR ranges
        regions = {
            'front': np.concatenate((valid_ranges[:, 0:30], valid_ranges[:, 170:200]), axis=1),
            'left': valid_ranges[:, 20:80],
            'back': np.concatenate((valid_ranges[:, 70:100], valid_ranges[:, 100:130]), axis=1),
            'right': valid_ranges[:, 120:180]
        }

        # Calculate statistics for each region
        for region_name, region_data in regions.items():
            min_val, mean_val, var_val = self.calculate_statistics_per_row(region_data, region_name)
            obstacle_features[f'{region_name}_min'] = min_val
            obstacle_features[f'{region_name}_mean'] = mean_val
            obstacle_features[f'{region_name}_var'] = var_val

        # Replace any remaining NaNs with -1 for compatibility with downstream processing
        obstacle_features.fillna(-1, inplace=True)

        return obstacle_features

    def calculate_statistics_per_row(self, region, region_name):
        """Calculate min, mean, and variance for each row in a region, with fallback for all-NaN rows."""
        min_val, mean_val, var_val = [], [], []

        for i, row in enumerate(region):
            if np.all(np.isnan(row)):
                # Log a warning if the entire row in the region is NaN
                self.get_logger().warn(f"All values are NaN in row {i} of the {region_name} region.")
                min_val.append(-1)
                mean_val.append(-1)
                var_val.append(-1)
            else:
                min_val.append(np.nanmin(row))
                mean_val.append(np.nanmean(row))
                var_val.append(np.nanvar(row))

        return min_val, mean_val, var_val

def main(args=None):
    rclpy.init(args=args)
    node = DataFeatureProcessingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()

if __name__ == '__main__':
    main()
