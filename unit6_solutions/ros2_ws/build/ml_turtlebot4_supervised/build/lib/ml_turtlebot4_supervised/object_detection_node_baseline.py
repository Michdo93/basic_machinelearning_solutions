import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import torch
from torchvision import transforms

class ObjectDetectionNode(Node):
    def __init__(self):
        super().__init__('object_detection_node')
        self.bridge = CvBridge()

        # Subscriber to the camera feed
        self.image_sub = self.create_subscription(
            Image,
            '/tbot4/tbot4_camera/image_raw',
            self.image_callback,
            10
        )

        # Publisher for the processed image
        self.image_pub = self.create_publisher(
            Image,
            '/tbot4/tbot4_camera/detected_objects',
            10
        )

        # Load pre-trained model (e.g., YOLOv5 or MobileNet SSD)
        self.model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True).cpu()
        self.model.eval()

        self.get_logger().info('Object Detection Node Initialized')
        # Print all the classes that YOLO can detect
        class_names = self.model.names  # Get the class names from the model
        for class_id, class_name in class_names.items():
            print(f"Class ID: {class_id}, Class Name: {class_name}")


    def image_callback(self, msg):
        # Convert ROS Image to OpenCV format
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        # Display the original image (full view) for debugging
        cv2.imshow("Original Image", cv_image)

        # Preprocess the image (crop the bottom 15%)
        height, width, _ = cv_image.shape
        crop_height = int(height * 0.85)  # Retain only the top 85% of the image
        cropped_image = cv_image[:crop_height, :]

        # Resize the cropped image to double its size
        new_height = crop_height * 2
        new_width = width * 2
        resized_image = cv2.resize(cropped_image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

        # Display the resized image
        cv2.imshow("Resized Image (Double Size)", resized_image)

        # Preprocess the resized image for the model
        results = self.model(resized_image)

        # Annotate the resized image with bounding boxes
        annotated_image = resized_image.copy()
        for result in results.xyxy[0]:  # Results for the first image in the batch
            x1, y1, x2, y2, conf, cls = result
            label = f"{self.model.names[int(cls)]} {conf:.2f}"
            cv2.rectangle(annotated_image, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
            cv2.putText(annotated_image, label, (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # Display the annotated resized image
        cv2.imshow("Annotated Resized Image (Double Size)", annotated_image)
        cv2.waitKey(1)

        # Publish the annotated resized image
        annotated_msg = self.bridge.cv2_to_imgmsg(annotated_image, encoding='bgr8')
        self.image_pub.publish(annotated_msg)

def main(args=None):
    rclpy.init(args=args)
    node = ObjectDetectionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()