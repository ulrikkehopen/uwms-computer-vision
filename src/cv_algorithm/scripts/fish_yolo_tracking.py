
import cv2
import os   
import csv
import time
import numpy as np
from ultralytics import YOLO
import pyrealsense2 as rs
from cv_algorithm.tools.restore_ROI import restore_ROI

# Load YOLO model
model = YOLO("/home/khadas/computer-vision/yolo_output/nanoBestYolo.pt")

# Save paths
save_path_csv = "/home/khadas/computer-vision/yolo_output/fish_data.csv"
save_path_modem_csv = "/home/khadas/computer-vision/yolo_output/send_data.csv"
save_path = "/home/khadas/computer-vision/yolo_output/images"
save_dir = "/home/khadas/computer-vision/yolo_output/results"
os.makedirs(save_path, exist_ok=True)
os.makedirs(save_dir, exist_ok=True)

# Initialize RealSense pipeline
pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
rs_started = False
try:
    pipe.start(cfg)
    rs_started = True
    time.sleep(0.3)  # warm-up
except Exception as e:
    print(f"Failed to start RealSense: {e}")


# Exposure settings
sensor = pipe.get_active_profile().get_device().query_sensors()[1]
sensor.set_option(rs.option.enable_auto_exposure, 1)

# Initialize camera
cap = cv2.VideoCapture(4)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened(): #check if camera is connected
    raise Exception("Error: Could not open webcam")

prev_gray = None
last_saved_file = None
motion_detected = False

try:
    while True:
        frames = pipe.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        depth_image = np.asanyarray(depth_frame.get_data())

        ret, curr_frame = cap.read()
        if not ret:
            print("Error: Can't receive frame")
            continue

        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is None:
            prev_gray = curr_gray
            continue

        frame_diff = cv2.absdiff(prev_gray, curr_gray)
        _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
        change_ratio = (np.count_nonzero(thresh) / thresh.size) * 100
        if change_ratio > 3.5:
            print("Motion Detected! Capturing image.")
            timestamp = round(time.time())
            last_saved_file = os.path.join(save_path, f"motion_capture_{timestamp}.jpg")
            cv2.imwrite(last_saved_file, curr_frame)
        if motion_detected and last_saved_file:
            print("Running YOLO on captured image")
            results = model.track