#!/usr/bin/env python3

import os
import rclpy
from rclpy.node import Node
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
import joblib

class TensorFlowAugmentedModelTrainingNode(Node):
    def __init__(self):
        super().__init__('tensorflow_augmented_model_training')

        # Paths to data and model
        self.csv_file_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'data', 'unit3_augmented_featured_sensor_data.csv')
        self.model_save_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'models', 'tensorflow_nn_augmented')
        self.model_filename = 'tf_neural_net_augmented_model.keras'
        
        # Start the training process
        self.train_model()

    def train_model(self):
        try:
            # Load the feature-engineered CSV data
            feature_df = pd.read_csv(self.csv_file_path)
            self.get_logger().info(f"Feature-engineered data successfully loaded from {self.csv_file_path}")

            # Separate features and target variables
            X = feature_df.drop(columns=['odom_linear_x', 'odom_angular_z'])  # Feature-engineered columns
            y = feature_df[['odom_linear_x', 'odom_angular_z']].values  # Target variables (odometry)

            # Split the data into training and testing sets
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            self.get_logger().info(f"Training set shapes (X_train, y_train): {X_train.shape}, {y_train.shape}")
            self.get_logger().info(f"Testing set shapes (X_test, y_test): {X_test.shape}, {y_test.shape}")

            # Define the improved neural network model
            model = Sequential([
                Input(shape=(X_train.shape[1],)),  # Input layer based on feature-engineered columns
                
                Dense(256, activation='relu', kernel_regularizer=l2(0.001)),
                BatchNormalization(),
                Dropout(0.3),

                Dense(128, activation='relu', kernel_regularizer=l2(0.001)),
                BatchNormalization(),
                Dropout(0.3),

                Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
                BatchNormalization(),
                Dropout(0.3),

                Dense(32, activation='relu', kernel_regularizer=l2(0.001)),
                BatchNormalization(),
                
                Dense(2)  # Output layer for odom_linear_x and odom_angular_z
            ])

            # Compile the model
            model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mse'])

            # Define callbacks
            early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
            checkpoint_path = os.path.join(self.model_save_path, 'augmented_best_model.keras')
            model_checkpoint = ModelCheckpoint(filepath=checkpoint_path, monitor='val_loss', save_best_only=True, verbose=1)
            lr_reduction = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)

            # Train the model with callbacks
            history = model.fit(
                X_train, y_train,
                epochs=100,
                batch_size=32,
                validation_data=(X_test, y_test),
                callbacks=[early_stopping, model_checkpoint, lr_reduction]
            )

            # Evaluate the model
            y_pred = model.predict(X_test)

            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            self.get_logger().info(f"Improved TensorFlow Feature Model MSE: {mse}")
            self.get_logger().info(f"Improved TensorFlow Feature Model R-squared: {r2}")

            # Ensure model folder exists and save the model
            os.makedirs(self.model_save_path, exist_ok=True)
            model.save(os.path.join(self.model_save_path, self.model_filename))
            self.get_logger().info(f"Model saved to {os.path.join(self.model_save_path, self.model_filename)}")

        except Exception as e:
            self.get_logger().error(f"Error during model training: {e}")

        # Check if both data have been printed to shut down
        self.check_shutdown()

    def check_shutdown(self):
        self.get_logger().info("Press Ctrl + C to return to terminal.")

def main(args=None):
    rclpy.init(args=args)
    node = TensorFlowAugmentedModelTrainingNode()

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