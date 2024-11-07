#!/usr/bin/env python3

import os
import rclpy
from rclpy.node import Node
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import joblib

class RidgeRegressionFeatureModelTrainingNode(Node):
    def __init__(self):
        super().__init__('ridge_regression_feature_model_training')

        # Paths to data and model
        #self.csv_file_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'data', 'unit3_feature_engineered_dataframe.csv')
        #self.model_save_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'models', 'ridge_regression_feature')
        self.csv_file_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'data', 'unit3_augmented_featured_sensor_data.csv')
        self.model_save_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'ml_turtlebot4_supervised', 'models', 'ridge_regression_augmented')
        # self.model_filename = 'ridge_best_model.joblib'
        self.model_filename = 'ridge_augmented_best_model.joblib'
        #self.model_filename = 'ridge_best_feature_model.joblib'

        # Start the training process
        self.train_model()

    def train_model(self):
        try:
            # Load the feature-engineered CSV file
            feature_df = pd.read_csv(self.csv_file_path)
            self.get_logger().info(f"Data successfully loaded from {self.csv_file_path}")

            # Define X (features) and y (target variables)
            X = feature_df.drop(columns=['odom_linear_x', 'odom_angular_z'])  # Use only feature-engineered columns
            y = feature_df[['odom_linear_x', 'odom_angular_z']]  # Target variables

            # Log feature and target variable info
            self.get_logger().info("Features (X):")
            self.get_logger().info(str(X.head()))
            self.get_logger().info("\nTarget Variables (y):")
            self.get_logger().info(str(y.head()))

            # Split the data into training and testing sets
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            self.get_logger().info(f"Training set shapes (X_train, y_train): {X_train.shape}, {y_train.shape}")
            self.get_logger().info(f"Testing set shapes (X_test, y_test): {X_test.shape}, {y_test.shape}")

            # Define the parameter grid for Ridge's alpha (regularization strength)
            param_grid = {'alpha': [0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]}

            # Set up GridSearchCV with Ridge and MSE as the scoring metric
            ridge_cv = GridSearchCV(Ridge(), param_grid, scoring='neg_mean_squared_error', cv=10)

            # Fit the GridSearchCV to find the best alpha and train the Ridge model
            self.get_logger().info("Starting hyperparameter tuning with GridSearchCV...")
            ridge_cv.fit(X_train, y_train)

            # Get the best alpha value
            best_alpha = ridge_cv.best_params_['alpha']
            self.get_logger().info(f"Best alpha found: {best_alpha}")

            # Train Ridge with the best alpha found
            ridge_best_model = Ridge(alpha=best_alpha)
            ridge_best_model.fit(X_train, y_train)

            # Predict on the test set
            y_pred = ridge_best_model.predict(X_test)

            # Evaluate the model with Mean Squared Error and R-squared
            mse_best = mean_squared_error(y_test, y_pred)
            r2_best = r2_score(y_test, y_pred)

            self.get_logger().info(f"Tuned Ridge Model MSE: {mse_best}")
            self.get_logger().info(f"Tuned Ridge Model R-squared: {r2_best}")

            # Ensure model folder exists
            if not os.path.exists(self.model_save_path):
                os.makedirs(self.model_save_path)

            # Save the trained Ridge model to the file
            joblib.dump(ridge_best_model, os.path.join(self.model_save_path, self.model_filename))
            self.get_logger().info(f"Model saved to {os.path.join(self.model_save_path, self.model_filename)}")

        except Exception as e:
            self.get_logger().error(f"Error during model training: {e}")

        # Check if both data have been printed to shut down
        self.check_shutdown()

    def check_shutdown(self):
        self.get_logger().info("Press Ctrl + C to return to terminal.")

def main(args=None):
    rclpy.init(args=args)
    node = RidgeRegressionFeatureModelTrainingNode()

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
