import rclpy
from rclpy.node import Node
import numpy as np
from datetime import datetime
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from message_filters import ApproximateTimeSynchronizer, Subscriber
import csv
import os
import time

class DataCollectorNode(Node):
    def __init__(self, record_interval=0.1, delay_start=7.0):  # record_interval is the time interval for recording in seconds
        super().__init__('data_collector_node')

        self.package_name = 'ml_turtlebot4_supervised'

        # Create subscribers for LiDAR and odometry data
        self.lidar_sub = Subscriber(self, LaserScan, '/tbot4/laser/out')
        self.odom_sub = Subscriber(self, Odometry, '/tbot4/odom')

        # ApproximateTimeSynchronizer ensures messages are synchronized with a time tolerance
        self.sync = ApproximateTimeSynchronizer([self.lidar_sub, self.odom_sub], queue_size=10, slop=0.1)
        self.sync.registerCallback(self.synchronized_callback)

        # Create directory for saving CSV
        self.data_save_path = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', self.package_name, 'data', 'sensor_data.csv')
        os.makedirs(os.path.dirname(self.data_save_path), exist_ok=True)

        # Open CSV file to write synchronized data
        try:
            self.data_csv = open(self.data_save_path, 'a', newline='')
            self.csv_writer = csv.writer(self.data_csv)

            # Check if the file is empty or doesn't exist
            if os.path.getsize(self.data_save_path) == 0:
                # Write header for LiDAR and odometry data
                self.csv_writer.writerow(['timestamp'] + [f'range_{i}' for i in range(200)] + [
                    'odom_x', 'odom_y', 'odom_z',
                    'odom_orientation_x', 'odom_orientation_y', 'odom_orientation_z', 'odom_orientation_w',
                    'odom_linear_x', 'odom_linear_y', 'odom_linear_z',
                    'odom_angular_x', 'odom_angular_y', 'odom_angular_z'
                ])

        except Exception as e:
            self.get_logger().error(f"Failed to open sensor data file: {e}")

        # Initialize variables
        self.remaining_delay = delay_start
        self.recording_started = False
        self.record_interval = record_interval  # Record interval duration

        # Timer for countdown before data recording
        self.countdown_timer = self.create_timer(1.0, self.countdown)

        # Timer to control data recording interval (to be started after the countdown)
        self.record_timer = None  # Will be initialized after countdown completes

        # Variables to store the latest synchronized data
        self.latest_lidar_data = None
        self.latest_odom_data = None
        self.data_buffer = []  # Add a data buffer

    def countdown(self):
        """Countdown before starting the actual recording."""
        if self.remaining_delay > 0:
            self.get_logger().info(f"Recording will start in {self.remaining_delay} seconds...")
            self.remaining_delay -= 1
        else:
            self.countdown_timer.cancel()  # Stop the countdown timer
            self.start_recording()  # Start recording after countdown

    def start_recording(self):
        """Starts the actual data recording after the delay."""
        self.get_logger().info(f"Starting data recording after delay.")
        self.recording_started = True
        # Start the timer for recording data at regular intervals
        self.record_timer = self.create_timer(self.record_interval, self.record_data)

    def synchronized_callback(self, lidar_msg, odom_msg):
        # Store the latest synchronized messages in class variables
        self.latest_lidar_data = lidar_msg
        self.latest_odom_data = odom_msg

    def record_data(self):
        if not self.recording_started:
            return  # Exit if recording hasn't started yet

        if self.latest_lidar_data is None or self.latest_odom_data is None:
            self.get_logger().info("No data received yet, skipping this recording.")
            return

        # Process LiDAR data
        lidar_ranges = [r if (r != float('inf') and self.latest_lidar_data.range_min <= r <= self.latest_lidar_data.range_max) else -1 for r in self.latest_lidar_data.ranges]
        lidar_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Process odometry data
        odom_data = [
            self.latest_odom_data.pose.pose.position.x,
            self.latest_odom_data.pose.pose.position.y,
            self.latest_odom_data.pose.pose.position.z,
            self.latest_odom_data.pose.pose.orientation.x,
            self.latest_odom_data.pose.pose.orientation.y,
            self.latest_odom_data.pose.pose.orientation.z,
            self.latest_odom_data.pose.pose.orientation.w,
            self.latest_odom_data.twist.twist.linear.x,
            self.latest_odom_data.twist.twist.linear.y,
            self.latest_odom_data.twist.twist.linear.z,
            self.latest_odom_data.twist.twist.angular.x,
            self.latest_odom_data.twist.twist.angular.y,
            self.latest_odom_data.twist.twist.angular.z,
        ]

        # Save synchronized LiDAR and odom data
        row = [lidar_timestamp] + lidar_ranges + odom_data
        self.data_buffer.append(row)
        # Flush the buffer to CSV every X records
        if len(self.data_buffer) >= 100:
            self.csv_writer.writerows(self.data_buffer)
            self.data_buffer = []  # Clear buffer
            self.get_logger().info("Flushed data buffer to disk.")

    def stop(self):
        if hasattr(self, 'data_csv') and self.data_csv:
            self.data_csv.close()
            self.get_logger().info("CSV file closed.")

def main(args=None):
    rclpy.init(args=args)

    # Set the recording interval to 0.1 seconds (or change as needed)
    record_interval = 0.1
    delay_start = 7.0  # Delay start for 7 seconds
    node = DataCollectorNode(record_interval=record_interval, delay_start=delay_start)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
         # Avoid logging after shutdown
        pass
    finally:
        if rclpy.ok():
            node.stop()
            rclpy.shutdown()

if __name__ == '__main__':
    main()
