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

class TFNeuralNetAugmentedPredictionNode(Node):
    def __init__(self):
        super().__init__('tf_neural_net_augmented_prediction')

        # Define paths for model and scalers
        self.package_name = 'ml_turtlebot4_supervised'
        self.model_save_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', self.package_name, 'models', 'tensorflow_nn_augmented')
        self.model_filename = 'tf_neural_net_augmented_model.keras'
        #self.model_save_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'models', 'tensorflow_nn_augmented')
        #self.model_filename = 'tf_neural_net_augmented_model.keras'
        
        # Load model and scaler
        self.load_model()

        # Subscribe to the LiDAR data topic
        self.lidar_sub = self.create_subscription(LaserScan, '/tbot4/laser/out', self.lidar_callback, 10)

        # Publisher to control the TurtleBot4's velocity
        self.cmd_vel_pub = self.create_publisher(Twist, '/tbot4/cmd_vel', 10)

        # Placeholder for LiDAR data
        self.lidar_ranges = None

        # Timer to make predictions every 0.1 seconds
        self.timer = self.create_timer(0.1, self.make_prediction)

    def load_model(self):
        """Load the trained neural network model and scaler for target variables."""
        try:
            # Load the pre-trained TensorFlow model
            self.tf_model = load_model(os.path.join(self.model_save_path, self.model_filename))
            self.get_logger().info("TensorFlow model loaded successfully.")
            
                
        except Exception as e:
            self.get_logger().error(f"Error loading model or scaler: {e}")

    def lidar_callback(self, msg):
        """Process LiDAR data and replace inf values with NaN."""
        # Convert the LiDAR ranges to a NumPy array
        ranges = np.array(msg.ranges)

        # Replace infinite values with NaN
        ranges[ranges == float('inf')] = np.nan
        self.lidar_ranges = ranges

    def make_prediction(self):
        """Make predictions based on the latest LiDAR data and publish commands."""
        if self.lidar_ranges is not None:
            try:
                lidar_input = pd.DataFrame(self.lidar_ranges.reshape(1, -1))
                # Step 1: Feature engineering based on LiDAR ranges
                features = self.extract_features(lidar_input)

                # Step 2: Predict `odom_linear_x` and `odom_angular_z`
                y_pred = self.tf_model.predict(features)

                odom_linear_x, odom_angular_z = float(y_pred[0][0]), float(y_pred[0][1])
                self.get_logger().info(f"Predictions - odom_linear_x: {odom_linear_x}, odom_angular_z: {odom_angular_z}")

                # Step 4: Apply scaling factors and cap the velocities
                #capped_linear_x, capped_angular_z = round(float(odom_linear_x), 3), round(float(odom_angular_z), 3)

                # Step 5: Publish the capped velocities as Twist message
                twist = Twist()
                twist.linear.x,  twist.angular.z= self.apply_velocity_scaling_and_capping(odom_linear_x, odom_angular_z)
                #twist.angular.z = odom_angular_z
                self.cmd_vel_pub.publish(twist)

            except Exception as e:
                self.get_logger().error(f"Error in make_prediction: {e}")

    def extract_features(self, lidar_ranges):
        """Extract feature-engineered values from LiDAR ranges for prediction."""
        valid_ranges = lidar_ranges.replace(-1, np.nan).values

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

    #def apply_velocity_scaling_and_capping(self, linear_x, angular_z, linear_scale=3.0, angular_scale=3.0): # feature engineered no augmentation
    def apply_velocity_scaling_and_capping(self, linear_x, angular_z, linear_scale=3.0, angular_scale=10.0): # feature engineered and with augmentation
        """Scale and cap linear and angular velocities."""
        # Scale velocities
        scaled_linear_x = linear_x * linear_scale
        scaled_angular_z = angular_z * angular_scale

        # Cap velocities to the range [-1.5, 1.5]
        capped_linear_x = np.clip(scaled_linear_x, -0.5, 0.5)
        capped_angular_z = np.clip(scaled_angular_z, -1.5, 1.5)

        # Log capped predictions
        self.get_logger().info(f"Capped Predictions - velocity linear x = {capped_linear_x}, velocity angular z = {capped_angular_z}")

        return capped_linear_x, capped_angular_z

def main(args=None):
    rclpy.init(args=args)
    node = TFNeuralNetAugmentedPredictionNode()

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
