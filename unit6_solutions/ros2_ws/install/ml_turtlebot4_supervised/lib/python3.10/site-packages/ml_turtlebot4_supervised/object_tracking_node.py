import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import torch
from datetime import datetime
from sort import Sort
import numpy as np
import time


class ObjectTrackingNode(Node):
    def __init__(self):
        super().__init__('object_tracking_node')

        # Parameters
        self.CROP_FACTOR = 0.85
        self.RESIZE_FACTOR = 2.0
        self.CONFIDENCE_THRESHOLD = 0.5
        self.LOG_THRESHOLD = 0.90

        # Initialize components
        self.bridge = CvBridge()
        self.tracker = Sort(max_age=500, min_hits=5, iou_threshold=0.2)
        self.model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True).cpu()
        if torch.cuda.is_available():
            self.model.cuda()
        self.model.eval()

        # ROS subscriptions and publications
        self.image_sub = self.create_subscription(
            Image, '/tbot4/tbot4_camera/image_raw', self.image_callback, 10
        )
        self.annotated_image_pub = self.create_publisher(
            Image, '/tbot4/tbot4_camera/tracked_objects', 10
        )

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

        # Track frame times for average FPS
        self.frame_times = []

        self.get_logger().info("Object Tracking Node Initialized")

    def _iou(self, box1, box2):
        """
        Calculate Intersection-over-Union (IoU) between two bounding boxes.
        """
        x1, y1, x2, y2 = box1
        xx1, yy1, xx2, yy2 = box2

        inter_width = max(0, min(x2, xx2) - max(x1, xx1))
        inter_height = max(0, min(y2, yy2) - max(y1, yy1))
        inter_area = inter_width * inter_height

        box1_area = (x2 - x1) * (y2 - y1)
        box2_area = (xx2 - xx1) * (yy2 - yy1)

        iou = inter_area / float(box1_area + box2_area - inter_area)
        return iou

    def update_tracking(self, detections):
        """
        Update SORT tracker or predict object positions if no detections are available.
        """
        if detections.shape[0] == 0:
            return self.tracker.update(np.empty((0, 5)))
        else:
            return self.tracker.update(detections)

    def annotate_image(self, image, tracked_objects, class_map):
        """
        Annotate the image with bounding boxes, SORT IDs, and class names.
        """
        for obj in tracked_objects:
            x1, y1, x2, y2, obj_id = map(int, obj)

            # Match tracked objects to detected classes using IoU
            class_name = "Unknown"
            for bbox, cls_name in class_map.items():
                if self._iou([x1, y1, x2, y2], bbox) > 0.5:  # IoU threshold
                    class_name = cls_name
                    break

            color = self.class_colors.get(class_name, self.default_color)
            label = f"{class_name} ID: {obj_id}"

            # Draw bounding box and label
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return image

    def log_high_confidence_detections(self, annotated_image, detections, class_map):
        """
        Log high-confidence detections and annotate them on the image.
        """
        log_y = 190  # Y-coordinate for logging text
        for detection in detections:
            x1, y1, x2, y2, conf = detection
            class_name = "Unknown"
            for bbox, cls_name in class_map.items():
                if self._iou([x1, y1, x2, y2], bbox) > 0.5:  # IoU threshold
                    class_name = cls_name
                    break

            if conf >= self.LOG_THRESHOLD:
                log_text = f"High Confidence: {class_name}, Conf: {conf:.2f}"
                self.get_logger().info(log_text)
                cv2.putText(annotated_image, log_text, (10, log_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                log_y += 20
        return annotated_image

    def add_metadata_to_image(self, image, tracked_objects, living_being_count, start_time):
        """
        Add metadata such as timestamp, object count, and FPS to the image.
        """
        end_time = time.time()
        frame_time = end_time - start_time
        fps = 1.0 / frame_time

        # Update frame times for average FPS
        self.frame_times.append(fps)
        if len(self.frame_times) > 100:  # Keep only the last 100 frame times
            self.frame_times.pop(0)
        avg_fps = sum(self.frame_times) / len(self.frame_times) if self.frame_times else 0

        timestamp = f"Timestamp: {datetime.now().strftime('%H:%M:%S')}"
        object_count = f"Objects Tracked: {len(tracked_objects)}"
        living_beings_text = f"Living Beings Detected: {living_being_count}"
        frame_time_text = f"Frame Time: {frame_time:.2f}s"
        fps_text = f"FPS: {fps:.2f}"
        avg_fps_text = f"Avg FPS (100): {avg_fps:.2f}"

        cv2.putText(image, timestamp, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(image, object_count, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(image, living_beings_text, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(image, frame_time_text, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(image, fps_text, (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(image, avg_fps_text, (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def image_callback(self, msg):
        start_time = time.time()

        # Convert ROS Image to OpenCV format
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        # Preprocess the image
        height, width, _ = cv_image.shape
        crop_height = int(height * self.CROP_FACTOR)
        cropped_image = cv_image[:crop_height, :]
        resized_image = cv2.resize(cropped_image, (int(width * self.RESIZE_FACTOR), int(crop_height * self.RESIZE_FACTOR)), interpolation=cv2.INTER_LINEAR)

        # Perform YOLO detection
        results = self.model(resized_image)
        detections = []
        class_map = {}
        living_being_count = 0

        for result in results.xyxy[0]:
            x1, y1, x2, y2, conf, cls = result.tolist()
            class_name = self.model.names[int(cls)]
            if class_name in self.allowed_classes and conf >= self.CONFIDENCE_THRESHOLD:
                detections.append([x1, y1, x2, y2, conf])
                class_map[(x1, y1, x2, y2)] = class_name
                if class_name in self.living_beings:
                    living_being_count += 1

        detections = np.array(detections)

        # Update SORT tracker
        tracked_objects = self.update_tracking(detections)

        # Annotate the image
        annotated_image = self.annotate_image(resized_image, tracked_objects, class_map)
        annotated_image = self.log_high_confidence_detections(annotated_image, detections, class_map)
        self.add_metadata_to_image(annotated_image, tracked_objects, living_being_count, start_time)

        # Display and publish the annotated image
        cv2.imshow("Tracked Objects", annotated_image)
        cv2.waitKey(1)

        annotated_msg = self.bridge.cv2_to_imgmsg(annotated_image, encoding='bgr8')
        self.annotated_image_pub.publish(annotated_msg)


def main(args=None):
    rclpy.init(args=args)
    node = ObjectTrackingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()