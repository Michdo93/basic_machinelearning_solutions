#!/usr/bin/env python3

import os
import rclpy
from rclpy.node import Node
import numpy as np
import pandas as pd
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
from tensorflow.keras.models import load_model
import joblib

class TFNeuralNetNode(Node):
    def __init__(self):
        super().__init__('tf_neural_net_prediction')

        # Define paths for model and scalers
        self.package_name = 'ml_turtlebot4_supervised'
        self.model_save_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', self.package_name, 'models', 'tensorflow_nn')
        self.model_filename = 'tf_neural_net_model.keras'

        # Paths to the saved scalers
        self.lidar_scaler_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', self.package_name, 'data', 'scalers', 'minmax', 'lidar_minmax_scaler.pkl')
        self.odom_scaler_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', self.package_name, 'data', 'scalers', 'minmax', 'odom_minmax_scaler.pkl')
        
        # Load model and scalers with error handling
        self.load_model_and_scalers()

        # Subscribe to the LiDAR data topic
        self.lidar_sub = self.create_subscription(LaserScan, '/tbot4/laser/out', self.lidar_callback, 10)

        # Publisher to control the TurtleBot4's velocity
        self.cmd_vel_pub = self.create_publisher(Twist, '/tbot4/cmd_vel', 10)

        # Placeholder for LiDAR data
        self.lidar_ranges = None

        # Timer to make predictions every 0.1 seconds
        self.timer = self.create_timer(0.1, self.make_prediction)

    def load_model_and_scalers(self):
        """Load the trained neural network model and scalers."""
        try:
            # Load the pre-trained TensorFlow model
            self.tf_model = load_model(os.path.join(self.model_save_path, self.model_filename))
            self.get_logger().info("TensorFlow model loaded successfully.")
            
            # Load scalers
            self.scaler_X = joblib.load(self.lidar_scaler_path)
            self.scaler_y = joblib.load(self.odom_scaler_path)
            self.get_logger().info("Scalers loaded successfully.")
        except Exception as e:
            self.get_logger().error(f"Error loading model or scalers: {e}")

    def lidar_callback(self, msg):
        """Process LiDAR data and replace inf values with NaN."""
        # Convert the LiDAR ranges to a NumPy array
        ranges = np.array(msg.ranges)

        # Replace infinite values with NaN for compatibility with the scaler
        ranges[ranges == float('inf')] = np.nan
        self.lidar_ranges = ranges

    def make_prediction(self):
        """Make predictions based on the latest LiDAR data and publish commands."""
        if self.lidar_ranges is not None:
            try:
                # Step 1: Reshape and prepare LiDAR data for scaling
                lidar_input = pd.DataFrame(self.lidar_ranges.reshape(1, -1), columns=self.scaler_X.feature_names_in_)
                self.get_logger().info(f"Original LiDAR input (with NaNs for inf values):\n{lidar_input}")

                # Step 2: Scale the LiDAR data
                lidar_input_scaled = pd.DataFrame(self.scaler_X.transform(lidar_input), columns=lidar_input.columns)
                self.get_logger().info(f"Scaled LiDAR input:\n{lidar_input_scaled}")

                # Step 3: Replace NaNs back to -1 after scaling
                lidar_input_scaled.fillna(-1, inplace=True)
                lidar_input_scaled = lidar_input_scaled.values  # Convert back to array
                self.get_logger().info(f"LiDAR input after replacing NaNs with -1:\n{lidar_input_scaled}")

                # Step 4: Make predictions for `odom_linear_x` and `odom_angular_z`
                y_pred_scaled = self.tf_model.predict(lidar_input_scaled)
                self.get_logger().info(f"Scaled prediction (y_pred_scaled):\n{y_pred_scaled}")

                # Step 5: Inverse-scale the predictions to get actual velocities
                y_pred = self.scaler_y.inverse_transform(y_pred_scaled)
                odom_linear_x, odom_angular_z = y_pred[0]
                self.get_logger().info(f"Inverse-scaled predictions - odom_linear_x: {odom_linear_x}, odom_angular_z: {odom_angular_z}")

                # Step 6: Apply scaling factors to the velocities
                capped_linear_x, capped_angular_z = self.apply_velocity_scaling_and_capping(odom_linear_x, odom_angular_z)

                # Step 7: Publish the capped velocities as Twist message
                twist = Twist()
                twist.linear.x = capped_linear_x
                twist.angular.z = capped_angular_z
                self.cmd_vel_pub.publish(twist)

            except Exception as e:
                self.get_logger().error(f"Error in make_prediction: {e}")

    def apply_velocity_scaling_and_capping(self, linear_x, angular_z, linear_scale=1.0, angular_scale=100.0):
        """Scale and cap linear and angular velocities."""
        # Scale velocities
        scaled_linear_x = linear_x * linear_scale
        scaled_angular_z = angular_z * angular_scale

        # Cap velocities to the range [-1.5, 1.5]
        capped_linear_x = np.clip(scaled_linear_x, -0.5, 0.5)
        capped_angular_z = np.clip(scaled_angular_z, -1.0, 1.0)

        # Log capped predictions
        self.get_logger().info(f"Capped Predictions - velocity linear x = {capped_linear_x}, velocity angular z = {capped_angular_z}")

        return capped_linear_x, capped_angular_z

def main(args=None):
    rclpy.init(args=args)
    node = TFNeuralNetNode()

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
