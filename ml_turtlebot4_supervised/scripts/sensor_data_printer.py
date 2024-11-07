#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, Image
from cv_bridge import CvBridge

class SensorDataPrinter(Node):
    def __init__(self):
        super().__init__('sensor_data_printer')
        
        # Create subscriptions for both LiDAR and camera image
        self.lidar_sub = self.create_subscription(LaserScan, '/tbot4/laser/out', self.lidar_callback, 10)
        self.image_sub = self.create_subscription(Image, '/tbot4/tbot4_camera/image_raw', self.image_callback, 10)

        # Initialize CV Bridge
        self.bridge = CvBridge()

        # Flags to check if data has been printed
        self.lidar_data_printed = False
        self.image_data_printed = False
    
    def lidar_callback(self, msg):
        if not self.lidar_data_printed:
            # Print LiDAR data values
            print(f"Lidar Data:")
            print(f"  Angle Min: {msg.angle_min}")
            print(f"  Angle Max: {msg.angle_max}")
            print(f"  Angle Increment: {msg.angle_increment}")
            print(f"  Time Increment: {msg.time_increment}")
            print(f"  Scan Time: {msg.scan_time}")
            print(f"  Range Min: {msg.range_min}")
            print(f"  Range Max: {msg.range_max}")
            print(f"  Ranges Length: {len(msg.ranges)}")  # Print length of ranges
            print(f"  Intensities Length: {len(msg.intensities)}")  # Print length of intensities

            # Set the flag and unsubscribe
            self.lidar_data_printed = True
            self.destroy_subscription(self.lidar_sub)  # Unsubscribe from LiDAR topic
            
            # Check if both data have been printed to shut down
            self.check_shutdown()
            
    def image_callback(self, msg):
        if not self.image_data_printed:
            # Print Image data values
            print(f"Image Data:")
            print(f"  Height: {msg.height}")
            print(f"  Width: {msg.width}")
            print(f"  Encoding: {msg.encoding}")
            print(f"  Is Big Endian: {msg.is_bigendian}")
            print(f"  Step: {msg.step}")
            print(f"  Data Length: {len(msg.data)}")  # Print length of data array
            
            # Set the flag and unsubscribe
            self.image_data_printed = True
            self.destroy_subscription(self.image_sub)  # Unsubscribe from Image topic
            
            # Check if both data have been printed to shut down
            self.check_shutdown()

    def check_shutdown(self):
        if self.lidar_data_printed and self.image_data_printed:
            self.get_logger().info("All data printed. Shutting down the node.\nPress Ctrl + C to return to terminal.")
            rclpy.shutdown()  # Shutdown the ROS node


def main(args=None):
    rclpy.init(args=args)
    sensor_data_printer = SensorDataPrinter()

    try:
        rclpy.spin(sensor_data_printer)
    except KeyboardInterrupt:
        # Avoid logging after shutdown
        pass
    finally:
        if rclpy.ok():  # Check if rclpy context is valid before shutting down
            sensor_data_printer.stop()  # Ensure resources are freed properly
            rclpy.shutdown()  # Only call shutdown if context is valid

if __name__ == '__main__':
    main()
