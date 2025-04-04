import os
import cv2
import csv
import time
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from ultralytics import YOLO
import pyrealsense2 as rs

class FishDetector(Node):
    def __init__(self):
        super().__init__('fish_detector')
        self.publisher_ = self.create_publisher(Float32MultiArray, 'fish_array_topic', 10)

        print("Code started")

        # Load YOLO model (consider using yolov8n.pt for better performance on Khadas)
        self.model = YOLO("/home/khadas/computer-vision/src/cv_algorithm/nanoBestYolo.pt")

        # Save paths
        self.save_path_csv = "/home/khadas/computer-vision/src/cv_algorithm/fish_data.csv"
        self.save_path = "/home/khadas/computer-vision/src/cv_algorithm/images"
        self.save_dir = "/home/khadas/computer-vision/src/cv_algorithm/results"
        os.makedirs(self.save_path, exist_ok=True)
        os.makedirs(self.save_dir, exist_ok=True)

        # Initialize RealSense pipeline
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        self.pipe.start(cfg)

        # Manual exposure settings
        sensor = self.pipe.get_active_profile().get_device().query_sensors()[1]
        sensor.set_option(rs.option.enable_auto_exposure, 0)
        sensor.set_option(rs.option.exposure, 100) #150

        # Initialize camera
        self.cap = cv2.VideoCapture(4)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if not self.cap.isOpened():
            raise Exception("Error: Could not open webcam")

        self.prev_gray = None
        self.last_saved_file = None
        self.motion_detected = False

        self.detect_loop()

    def detect_loop(self):
        try:
            while rclpy.ok():
                # Get depth frame
                frames = self.pipe.wait_for_frames()
                depth_frame = frames.get_depth_frame()
                depth_image = np.asanyarray(depth_frame.get_data())

                # Read RGB frame
                ret, curr_frame = self.cap.read()
                if not ret:
                    print("Error: Can't receive frame.")
                    continue

                curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

                # Skip motion detection on first loop
                if self.prev_gray is None:
                    self.prev_gray = curr_gray
                    continue

                # Frame difference for motion detection
                frame_diff = cv2.absdiff(self.prev_gray, curr_gray)
                _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
                change_ratio = (np.count_nonzero(thresh) / thresh.size) * 100

                # Detect motion
                if change_ratio > 3:
                    print("Motion Detected! Capturing image.")
                    timestamp = round(time.time())
                    self.last_saved_file = os.path.join(self.save_path, f"motion_capture_{timestamp}.jpg")
                    cv2.imwrite(self.last_saved_file, curr_frame)
                    print(f"Image saved at: {self.last_saved_file}")
                    self.motion_detected = True
                    #time.sleep(2)  # Delay after detection

                # YOLO only if motion was detected
                if self.motion_detected and self.last_saved_file:
                    print("Running YOLO on captured image.")
                    results = self.model.predict([self.last_saved_file], conf=0.5)

                    for result in results:
                        boxes = result.boxes if result.boxes is not None else []
                        object_count = len(boxes)
                        print(f"Total objects detected: {object_count}")

                        detect_save_path = os.path.join(self.save_dir, os.path.basename(result.path))
                        detected_image = cv2.imread(self.last_saved_file)

                        fish_array = [] #start with an empty list for this image

                        for box in boxes:
                            x_min, y_min, x_max, y_max = box.xyxy[0].tolist()
                            x_center = int((x_min + x_max) / 2)
                            y_center = int((y_min + y_max) / 2)
                            box_width = x_max - x_min
                            box_height = y_max - y_min

                            x_center = np.clip(x_center, 0, depth_image.shape[1] - 1)
                            y_center = np.clip(y_center, 0, depth_image.shape[0] - 1)

                            depth_value = depth_image[y_center, x_center] / 10  # mm to cm

                            if depth_value == 0:
                                print(f" Skipping object at ({x_center}, {y_center}) due to invalid depth.")
                                continue

                            # Intrinsics (not used, but available)
                            intrinsics = depth_frame.profile.as_video_stream_profile().get_intrinsics()

                            # Kato formula for dimensions
                            fishwidth = (2 * depth_value / np.tan(np.radians((180 - 69) / 2))) * (box_width / 1280)
                            fishheight = (2 * depth_value / np.tan(np.radians((180 - 42) / 2))) * (box_height / 720)

                            print(f" Object at ({x_center}, {y_center}) | Depth: {depth_value:.2f} cm")
                            print("width is ", round(fishwidth, 2))
                            print("height is ", round(fishheight, 2))

                            # Draw results
                            #cv2.circle(detected_image, (x_center, y_center), 5, (0, 0, 255), -1)
                            #cv2.rectangle(detected_image, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 0), 2)

                            # find fish data
                            confidence = round(box.conf[0].item(), 2) if box.conf is not None else 0.0
                            center = f"({x_center}, {y_center})"

                            # create an array for each fish
                            #fish_array = ["time, count, confidence, centre of box, depth, width, height"]
                            fish_array = [timestamp, object_count, confidence, center, depth_value, round(fishwidth, 2), round(fishheight, 2)]
                            # add the array to csv file
                            print("saving object in csv")
                            with open(self.save_path_csv, mode='a', newline='') as file:
                                writer = csv.writer(file)
                                writer.writerow(fish_array)

                            # array to send with modems
                            array = [float(timestamp % 100000), float(object_count), round(fishwidth, 2)]

                            msg = Float32MultiArray()
                            msg.data = array
                            self.publisher_.publish(msg)
                            self.get_logger().info(f"Published: {array}")

                        # Save detection result
                        #cv2.imwrite(detect_save_path, detected_image)
                        print("YOLO processing completed.")

                    # Reset motion detection state
                    self.motion_detected = False
                    self.last_saved_file = None
                    time.sleep(10)
                    print("finished waiting 10seconds")

                self.prev_gray = curr_gray

        except KeyboardInterrupt:
            print("Keyboard interrupt received. Exiting...")
        finally:
            print("Releasing resources...")
            self.cap.release()
            self.pipe.stop()


def main(args=None):
    rclpy.init(args=args)
    node = FishDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
