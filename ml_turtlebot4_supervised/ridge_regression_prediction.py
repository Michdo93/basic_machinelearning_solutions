#!/usr/bin/env python3

import os
import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
import pandas as pd
import joblib

class RidgeRegressionNode(Node):
    def __init__(self):
        super().__init__('ridge_regression_prediction')

        self.package_name = 'ml_turtlebot4_supervised'
        
        # Paths to the model and scalers
        self.model_load_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', self.package_name, 'models', 'ridge_regression', 'ridge_best_model.joblib')
        self.scaler_X_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', self.package_name, 'data', 'scalers', 'minmax', 'lidar_minmax_scaler.pkl')
        self.scaler_y_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', self.package_name, 'data', 'scalers', 'minmax', 'odom_minmax_scaler.pkl')
        
        # Load the pre-trained Ridge Regression model and scalers
        self.ridge_model = joblib.load(self.model_load_path)
        self.scaler_X = joblib.load(self.scaler_X_path)
        self.scaler_y = joblib.load(self.scaler_y_path)
        self.get_logger().info(f"Loaded Ridge model and scalers successfully.")

        # Subscribe to the LiDAR data
        self.lidar_sub = self.create_subscription(LaserScan, '/tbot4/laser/out', self.lidar_callback, 10)

        # Publisher to control the TurtleBot4's velocity
        self.cmd_vel_pub = self.create_publisher(Twist, '/tbot4/cmd_vel', 10)

        # Placeholder for LiDAR data
        self.lidar_ranges = None

        # Create a timer that calls `make_prediction` every 0.1 seconds
        self.timer = self.create_timer(0.1, self.make_prediction)

    def lidar_callback(self, msg):
        # Extract and process LiDAR data
        ranges = np.array(msg.ranges)
        
        # Replace inf values with NaN to prepare for scaling
        ranges[ranges == float('inf')] = np.nan
        
        # Store processed ranges
        self.lidar_ranges = ranges

    def make_prediction(self):
        if self.lidar_ranges is not None:
            # Step 1: Reshape and prepare LiDAR data for scaling
            lidar_input = pd.DataFrame(self.lidar_ranges.reshape(1, -1), columns=self.scaler_X.feature_names_in_)
            print("Original LiDAR input (with NaNs for inf values):\n", lidar_input)

            # Step 2: Scale the LiDAR data
            lidar_input_scaled = pd.DataFrame(self.scaler_X.transform(lidar_input), columns=lidar_input.columns)
            print("Scaled LiDAR input:\n", lidar_input_scaled)

            # Step 3: Replace NaNs back to -1 after scaling
            lidar_input_scaled.fillna(-1, inplace=True)
            lidar_input_scaled = lidar_input_scaled.values  # Convert back to array
            print("LiDAR input after replacing NaNs with -1:\n", lidar_input_scaled)

            # Step 4: Make predictions for `odom_linear_x` and `odom_angular_z`
            y_pred_scaled = self.ridge_model.predict(lidar_input_scaled)
            print("Scaled prediction (y_pred_scaled):\n", y_pred_scaled)

            # Step 5: Inverse-scale the predictions to get actual velocities
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled)
            odom_linear_x, odom_angular_z = y_pred[0]
            print("Inverse-scaled predictions - odom_linear_x:", odom_linear_x, "odom_angular_z:", odom_angular_z)

            # Step 6: Apply scaling factors to the velocities
            linear_scale = 0.05  # Adjust as needed
            angular_scale = 0.5  # Adjust as needed
            scaled_linear_x = odom_linear_x * linear_scale
            scaled_angular_z = odom_angular_z * angular_scale
            print("Scaled velocities - linear x:", scaled_linear_x, "angular z:", scaled_angular_z)

            # Step 7: Cap the velocities to the range [-1.5, 1.5]
            capped_linear_x = np.clip(scaled_linear_x, -1.5, 1.5)
            capped_angular_z = np.clip(scaled_angular_z, -1.5, 1.5)
            print("Capped velocities - linear x:", capped_linear_x, "angular z:", capped_angular_z)

            # Log the capped predictions
            self.get_logger().info(f"Capped Predictions - velocity linear x = {capped_linear_x}, velocity angular z = {capped_angular_z}")

            # Step 8: Publish the capped velocities to control the TurtleBot4
            twist = Twist()
            twist.linear.x = capped_linear_x
            twist.angular.z = capped_angular_z
            self.cmd_vel_pub.publish(twist)


def main(args=None):
    rclpy.init(args=args)
    node = RidgeRegressionNode()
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
