#!/usr/bin/env python3

import os
import rclpy
from rclpy.node import Node
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class DataAugmentationFeatureProcessingNode(Node):
    def __init__(self):
        super().__init__('data_augmentation_feature_processing_node')

        # Define file paths
        self.input_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'data', 'sensor_data.csv')
        self.output_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'data', 'unit3_augmented_featured_sensor_data.csv')

        # Start data augmentation and feature processing
        self.augment_data()
        self.create_obstacle_features()

    def augment_data(self):
        try:
            # Load the original data
            data = pd.read_csv(self.input_path, on_bad_lines='skip')
            self.get_logger().info(f"Original data loaded from {self.input_path}")

            # Separate features and target variables
            features = data.filter(regex='range_')
            odom_linear_x = data['odom_linear_x']
            odom_angular_z = data['odom_angular_z']

            # Augment `odom_linear_x`: Mirror positive samples to create more negative samples
            mirrored_linear_x = -odom_linear_x[odom_linear_x > 0]
            augmented_linear_x = np.concatenate([odom_linear_x, mirrored_linear_x])

            # Augment `odom_angular_z`: Mirror samples with values > 0.4
            mirrored_angular_z = -odom_angular_z[odom_angular_z > 0.4]
            augmented_angular_z = np.concatenate([odom_angular_z, mirrored_angular_z])

            # Ensure both augmented targets are the same length
            min_length = min(len(augmented_linear_x), len(augmented_angular_z))
            augmented_linear_x = augmented_linear_x[:min_length]
            augmented_angular_z = augmented_angular_z[:min_length]

            # Replicate `features` to match the length of augmented target arrays
            replication_factor = (len(augmented_linear_x) // len(features)) + 1
            augmented_features = pd.concat([features] * replication_factor, ignore_index=True).iloc[:min_length]

            # Combine augmented features with the augmented target variables
            augmented_data = pd.DataFrame({
                'odom_linear_x': augmented_linear_x,
                'odom_angular_z': augmented_angular_z
            })
            self.augmented_df = pd.concat([augmented_features.reset_index(drop=True), augmented_data.reset_index(drop=True)], axis=1)

            # Plot the distributions
            self.plot_distributions(self.augmented_df)

        except Exception as e:
            self.get_logger().error(f"Error during data augmentation: {e}")

    def create_obstacle_features(self):
        try:
            # Process LiDAR data for minimum, mean, and variance in each region
            lidar_data = self.augmented_df.filter(like='range_')
            obstacle_features = self.generate_obstacle_features(lidar_data)

            # Add odometry data and obstacle features to final DataFrame
            feature_data = pd.concat([self.augmented_df[['odom_linear_x', 'odom_angular_z']], obstacle_features], axis=1)
            feature_data.to_csv(self.output_path, index=False)
            self.get_logger().info(f"Augmented and feature-engineered data saved to {self.output_path}")

        except Exception as e:
            self.get_logger().error(f"Error during feature engineering: {e}")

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

    def plot_distributions(self, df):
        """Plot the distributions of `odom_linear_x` and `odom_angular_z` in the augmented dataset."""
        plt.figure(figsize=(12, 5))

        # Plot `odom_linear_x` distribution
        plt.subplot(1, 2, 1)
        plt.hist(df['odom_linear_x'], bins=50, color='blue', edgecolor='black')
        plt.xlabel('Linear Velocity (m/s)')
        plt.ylabel('Frequency')
        plt.title('Distribution of odom_linear_x')

        # Plot `odom_angular_z` distribution
        plt.subplot(1, 2, 2)
        plt.hist(df['odom_angular_z'], bins=50, color='purple', edgecolor='black')
        plt.xlabel('Angular Velocity (rad/s)')
        plt.ylabel('Frequency')
        plt.title('Distribution of odom_angular_z')

        # Display the plots
        plt.tight_layout()
        plt.show()

    def check_shutdown(self):
        self.get_logger().info("Press Ctrl + C to return to terminal.")

def main(args=None):
    rclpy.init(args=args)
    node = DataAugmentationFeatureProcessingNode()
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
