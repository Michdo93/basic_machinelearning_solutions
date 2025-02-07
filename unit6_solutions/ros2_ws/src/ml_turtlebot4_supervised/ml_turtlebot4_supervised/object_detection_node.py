import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import torch
from datetime import datetime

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

        # Load pre-trained YOLOv5 model
        self.model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True).cpu()
        self.model.eval()

        # Define the object classes and colors
        self.allowed_classes = {
            "person", "cat", "dog", "chair", "couch", "bed",
            "dining table", "potted plant", "tv", "laptop",
            "mouse", "keyboard", "cell phone", "clock", "book"
        }
        self.living_beings = {"person", "cat", "dog"}  # Living beings
        self.class_colors = {
            "person": (0, 0, 255),  # Red
            "cat": (0, 0, 255),     # Red
            "dog": (0, 0, 255)      # Red
        }
        self.default_color = (255, 0, 0)  # Blue for other allowed classes

        self.confidence_threshold = 0.3  # Confidence threshold
        self.log_threshold = 0.85
        self.get_logger().info('Object Detection Node Initialized')

    def image_callback(self, msg):
        # Convert ROS Image to OpenCV format
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        # Display the original image (full view)
        cv2.imshow("Original Image", cv_image)

        # Convert to grayscale and back to pseudo-RGB
        #gray_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        #gray_image_rgb = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)
        #cv_image = gray_image_rgb

        # Preprocess the image (crop the bottom 15%)
        height, width, _ = cv_image.shape
        crop_height = int(height * 0.85)  # Retain only the top 85% of the image
        cropped_image = cv_image[:crop_height, :]

        # Resize the cropped image to double its size
        new_height = crop_height * 2
        new_width = width * 2
        resized_image = cv2.resize(cropped_image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

        # Perform object detection
        results = self.model(resized_image)

        # Initialize counters
        living_being_count = 0

        # Annotate the resized image with bounding boxes
        annotated_image = resized_image.copy()
        for result in results.xyxy[0]:  # Results for the first image in the batch
            x1, y1, x2, y2, conf, cls = result.tolist()
            class_name = self.model.names[int(cls)]

            # Filter detections by class and confidence threshold
            if class_name in self.allowed_classes and conf >= self.confidence_threshold:
                color = self.class_colors.get(class_name, self.default_color)
                label = f"{class_name} {conf:.2f}"
                cv2.rectangle(annotated_image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(annotated_image, label, (int(x1), int(y1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # Count living beings
                if class_name in self.living_beings:
                    living_being_count += 1

                # Log high-confidence detections
                if conf >= self.log_threshold:
                    self.get_logger().info(f"Detected: {class_name}, Confidence: {conf:.2f}")

        # Add timestamp, object count, and living beings count
        timestamp = f"Timestamp: {datetime.now().strftime('%H:%M:%S')}"
        object_count = f"Objects Detected: {len(results.xyxy[0])}"
        living_beings_text = f"Living Beings Detected: {living_being_count}"
        cv2.putText(annotated_image, timestamp, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated_image, object_count, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated_image, living_beings_text, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Display the annotated resized image
        cv2.imshow("Annotated Resized Image", annotated_image)
        cv2.waitKey(1)

        # Publish the annotated resized image
        annotated_msg = self.bridge.cv2_to_imgmsg(annotated_image, encoding='bgr8')
        self.image_pub.publish(annotated_msg)

def main(args=None):
    rclpy.init(args=args)
    node = ObjectDetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()  # Close all OpenCV windows
        node.destroy_node()

if __name__ == '__main__':
    main()