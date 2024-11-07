#!/usr/bin/env python3

import os
import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
import pandas as pd
import joblib

class RidgeRegressionFeaturePredictionNode(Node):
    def __init__(self):
        super().__init__('ridge_regression_feature_prediction')

        # Paths to the model
        self.package_name = 'ml_turtlebot4_supervised'
        #self.model_load_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', self.package_name, 'models', 'ridge_regression_augmented', 'ridge_augmented_best_model.joblib')
        self.model_load_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', self.package_name, 'models', 'ridge_regression_feature', 'ridge_best_feature_model.joblib')
        
        # Load the pre-trained Ridge Regression model
        self.ridge_model = joblib.load(self.model_load_path)
        self.get_logger().info("Loaded Ridge feature-engineered model successfully.")

        # Subscribe to the LiDAR data
        self.lidar_sub = self.create_subscription(LaserScan, '/tbot4/laser/out', self.lidar_callback, 10)

        # Publisher to control the TurtleBot4's velocity
        self.cmd_vel_pub = self.create_publisher(Twist, '/tbot4/cmd_vel', 10)

        # Placeholder for LiDAR data
        self.lidar_ranges = None

        # Timer to make predictions every 0.1 seconds
        self.timer = self.create_timer(0.1, self.make_prediction)

    def lidar_callback(self, msg):
        # Extract and process LiDAR data
        ranges = np.array(msg.ranges)
        
        # Replace inf values with NaN to avoid using out-of-range data
        ranges[ranges == float('inf')] = np.nan
        
        # Store processed ranges
        self.lidar_ranges = ranges

    def make_prediction(self):
        if self.lidar_ranges is not None:
            try:
                # Step 1: Process LiDAR data into feature-engineered format (min, mean, variance for regions)
                lidar_input = pd.DataFrame(self.lidar_ranges.reshape(1, -1))

                # Generate feature-engineered data
                features = self.generate_feature_engineered_data(lidar_input)
                print("Feature-engineered input:\n", features)

                # Step 2: Make predictions for `odom_linear_x` and `odom_angular_z`
                y_pred = self.ridge_model.predict(features)[0]
                odom_linear_x, odom_angular_z = y_pred
                print("Predicted velocities - odom_linear_x:", odom_linear_x, "odom_angular_z:", odom_angular_z)

                # Step 3: Apply scaling factors to the velocities
                linear_scale = 0.5  # Adjust as needed : use on no augmented, just featured dataset
                angular_scale = 12.0  # Adjust as needed : use on no augmented, just featured dataset
                #linear_scale = 2.0  # Adjust as needed: use on  augmented, and featured dataset
                #angular_scale = 15.0  # Adjust as needed: use on augmented, and featured dataset
                scaled_linear_x = odom_linear_x * linear_scale
                scaled_angular_z = odom_angular_z * angular_scale
                print("Scaled velocities - linear x:", scaled_linear_x, "angular z:", scaled_angular_z)

                # Step 4: Cap the velocities to the range [-1.5, 1.5]
                capped_linear_x = np.clip(scaled_linear_x, -1.5, 1.5)
                capped_angular_z = np.clip(scaled_angular_z, -1.5, 1.5)
                print("Capped velocities - linear x:", capped_linear_x, "angular z:", capped_angular_z)

                # Log the capped predictions
                self.get_logger().info(f"Capped Predictions - velocity linear x = {capped_linear_x}, velocity angular z = {capped_angular_z}")

                # Step 5: Publish the capped velocities to control the TurtleBot4
                twist = Twist()
                twist.linear.x = capped_linear_x
                twist.angular.z = capped_angular_z
                self.cmd_vel_pub.publish(twist)

            except Exception as e:
                self.get_logger().error(f"Error in make_prediction: {e}")

    def generate_feature_engineered_data(self, lidar_data):
        """Generate feature-engineered data with min, mean, and variance for each defined region."""
        # Replace -1 (out-of-range) with NaN for valid calculations
        valid_ranges = lidar_data.replace(-1, np.nan).values

        # Define regions based on LiDAR ranges
        front_range = np.concatenate((valid_ranges[:, 0:30], valid_ranges[:, 170:200]), axis=1)
        left_range = valid_ranges[:, 20:80]
        back_range = np.concatenate((valid_ranges[:, 70:100], valid_ranges[:, 100:130]), axis=1)
        right_range = valid_ranges[:, 120:180]

        # Calculate min, mean, and variance for each region and add as features
        features = pd.DataFrame({
            'front_min': [np.nanmin(front_range)],
            'front_mean': [np.nanmean(front_range)],
            'front_var': [np.nanvar(front_range)],
            'left_min': [np.nanmin(left_range)],
            'left_mean': [np.nanmean(left_range)],
            'left_var': [np.nanvar(left_range)],
            'back_min': [np.nanmin(back_range)],
            'back_mean': [np.nanmean(back_range)],
            'back_var': [np.nanvar(back_range)],
            'right_min': [np.nanmin(right_range)],
            'right_mean': [np.nanmean(right_range)],
            'right_var': [np.nanvar(right_range)],
        })

        # Replace NaNs with -1 to avoid issues with the model expecting numeric input
        features.fillna(-1, inplace=True)

        return features

def main(args=None):
    rclpy.init(args=args)
    node = RidgeRegressionFeaturePredictionNode()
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
