#!/usr/bin/env python3

import os
import rclpy
from rclpy.node import Node
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt  # Import matplotlib for plotting

class DataPreprocessingNode(Node):
    def __init__(self):
        super().__init__('data_preprocessing_node')
        
        # Define file paths
        self.file_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'data', 'sensor_data.csv')
        self.output_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'data', 'unit3_preprocessed_dataframe.csv')
        self.lidar_scaler_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'data', 'scalers', 'minmax', 'lidar_minmax_scaler.pkl')
        self.odom_scaler_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'data', 'scalers', 'minmax', 'odom_minmax_scaler.pkl')

        # Ensure output directories exist
        os.makedirs(os.path.dirname(self.lidar_scaler_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.odom_scaler_path), exist_ok=True)

        # Start preprocessing
        self.preprocess_data()

    def preprocess_data(self):
        try:
            # Step 1: Load the data and handle reading issues
            data = pd.read_csv(self.file_path, on_bad_lines='skip')
            self.get_logger().info(f"Data successfully loaded from {self.file_path}")

            # Step 2: Drop unnecessary columns
            columns_to_drop = [
                'timestamp', 'odom_x', 'odom_y', 'odom_z', 'odom_orientation_x',
                'odom_orientation_y', 'odom_orientation_z', 'odom_orientation_w',
                'odom_linear_y', 'odom_linear_z', 'odom_angular_x', 'odom_angular_y'
            ]
            data = data.drop(columns=columns_to_drop, errors='ignore')

            # Step 3: Process LiDAR data - Replace -1 with NaN and scale with MinMaxScaler
            lidar_data = data.filter(like='range_').copy()
            lidar_data.replace(-1, np.nan, inplace=True)

            # Initialize and fit the MinMaxScaler for LiDAR data
            scaler_lidar = MinMaxScaler(feature_range=(0, 1))
            lidar_data_scaled = pd.DataFrame(scaler_lidar.fit_transform(lidar_data), columns=lidar_data.columns)
            # Restore the invalid reading flag (-1) after scaling
            lidar_data_scaled.fillna(-1, inplace=True)

            # Save the LiDAR scaler for later use
            joblib.dump(scaler_lidar, self.lidar_scaler_path)
            self.get_logger().info("LiDAR scaler saved successfully.")

            # Step 4: Process Odometry data - Scale with MinMaxScaler with range (-1, 1)
            odom_data = data[['odom_linear_x', 'odom_angular_z']].copy()
            scaler_odom = MinMaxScaler(feature_range=(-1, 1))
            odom_data_scaled = pd.DataFrame(scaler_odom.fit_transform(odom_data), columns=odom_data.columns)

            # Save the odometry scaler for later use
            joblib.dump(scaler_odom, self.odom_scaler_path)
            self.get_logger().info("Odometry scaler saved successfully.")

            # Step 5: Combine the scaled LiDAR and Odometry data
            combined_scaled_odom_lidar = pd.concat([lidar_data_scaled, odom_data_scaled], axis=1)

            # Save the final processed DataFrame
            combined_scaled_odom_lidar.to_csv(self.output_path, index=False)
            self.get_logger().info(f"Processed DataFrame saved to '{self.output_path}'")

            # Step 6: Visualize the data distributions
            self.visualize_data(lidar_data_scaled, odom_data_scaled)

        except Exception as e:
            self.get_logger().error(f"Error during data preprocessing: {e}")

        # Check if both data have been printed to shut down
        self.check_shutdown()

    def visualize_data(self, lidar_data_scaled, odom_data_scaled):
        """
        Visualizes the distributions of the LiDAR readings and the odometry data.
        """
        # Create a figure with three subplots arranged vertically
        fig, axs = plt.subplots(3, 1, figsize=(10, 12))
        
        # LiDAR data: Combine all LiDAR columns into a single series, filtering out invalid values (-1)
        lidar_values = lidar_data_scaled[lidar_data_scaled != -1].stack().values
        axs[0].hist(lidar_values, bins=50, color='blue', alpha=0.7)
        axs[0].set_title("Distribution of Scaled LiDAR Readings")
        axs[0].set_xlabel("Scaled Range Value")
        axs[0].set_ylabel("Frequency")
        
        # Odometry data: Histogram for odom_linear_x
        axs[1].hist(odom_data_scaled['odom_linear_x'], bins=50, color='green', alpha=0.7)
        axs[1].set_title("Distribution of Scaled odom_linear_x")
        axs[1].set_xlabel("Scaled odom_linear_x Value")
        axs[1].set_ylabel("Frequency")
        
        # Odometry data: Histogram for odom_angular_z
        axs[2].hist(odom_data_scaled['odom_angular_z'], bins=50, color='red', alpha=0.7)
        axs[2].set_title("Distribution of Scaled odom_angular_z")
        axs[2].set_xlabel("Scaled odom_angular_z Value")
        axs[2].set_ylabel("Frequency")
        
        # Adjust vertical spacing between subplots
        plt.subplots_adjust(hspace=0.5)
        plt.tight_layout()
        plt.show()  # Display the plots

    def check_shutdown(self):
        self.get_logger().info("Press Ctrl + C to return to terminal.")

def main(args=None):
    rclpy.init(args=args)
    node = DataPreprocessingNode()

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
