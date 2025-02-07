from setuptools import find_packages, setup

package_name = 'ml_turtlebot4_supervised'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='MarkBilginer',
    maintainer_email='markbilginer@gmail.com',
    description='A ROS2 package for applying supervised learning techniques to enhance TurtleBot4 performance. This package includes implementations of regression and classification models using sensor data (LiDAR, Odometry and RGB camera) for tasks such as obstacle detection, distance and velocity prediction, and object recognition in a simulated office environment.',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'sensor_data_printer = ml_turtlebot4_supervised.scripts.sensor_data_printer:main',
            'lidar_range_checker = ml_turtlebot4_supervised.scripts.lidar_range_checker:main',
            'data_collector_node = ml_turtlebot4_supervised.data_collector_node:main',
            'recovery_node = ml_turtlebot4_supervised.recovery_node:main',
            'data_exploration_node = ml_turtlebot4_supervised.data_exploration_node:main',
            'lidar_visualization_node = ml_turtlebot4_supervised.lidar_visualization_node:main',
            'odom_visualization_node = ml_turtlebot4_supervised.odom_visualization_node:main',
            'sensor_fusion_odom_visualization_node = ml_turtlebot4_supervised.sensor_fusion_odom_visualization_node:main',
            'data_preprocessing_node = ml_turtlebot4_supervised.data_preprocessing_node:main',
            'data_feature_processing_node = ml_turtlebot4_supervised.data_feature_processing_node:main',
            'data_augmentation_node = ml_turtlebot4_supervised.data_augmentation_node:main',
            'ridge_regression_model_training = ml_turtlebot4_supervised.scripts.ridge_regression_model_training:main',
            'ridge_regression_prediction = ml_turtlebot4_supervised.ridge_regression_prediction:main',
            'ridge_regression_feature_model_training = ml_turtlebot4_supervised.scripts.ridge_regression_feature_model_training:main',
            'ridge_regression_feature_prediction = ml_turtlebot4_supervised.ridge_regression_feature_prediction:main',
            'tensorflow_neural_network_model_training = ml_turtlebot4_supervised.scripts.tensorflow_neural_network_model_training:main',
            'tensorflow_neural_network_prediction = ml_turtlebot4_supervised.tensorflow_neural_network_prediction:main',
            'tensorflow_neural_network_augmented_model_training = ml_turtlebot4_supervised.scripts.tensorflow_neural_network_augmented_model_training:main',
            'tensorflow_neural_network_augmented_prediction = ml_turtlebot4_supervised.tensorflow_neural_network_augmented_prediction:main',
            'object_detection_node = ml_turtlebot4_supervised.object_detection_node:main',
            'object_tracking_node = ml_turtlebot4_supervised.object_tracking_node:main',
            ],
    },
)