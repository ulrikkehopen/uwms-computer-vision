import os
import cv2
import csv
import time
import numpy as np
from ultralytics import YOLO
import pyrealsense2 as rs
from collections import defaultdict

""""Script for data collection on khadas using RealSense and a webcam, 
saving images when motion is detected, then waiting 15 seconds before next detection."""


# ----------------- config -----------------
MODEL_PATH = "/home/khadas/computer-vision/yolo_output/nanoBestYolo.pt"
SAVE_DIR   = "/home/khadas/computer-vision/yolo_output/data_collection"
FLAG_PATH  = "/home/khadas/computer-vision/yolo_output/publishing.flag"
MODEL_PATH = r"C:\Users\ulrikkbh\OneDrive - NTNU\Documents\code\CV\Computer-Vision\yolo_output\nanoBestYolo.pt"
SAVE_DIR = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Khadas\Tracking\Tracking results\data_collection"


os.makedirs(SAVE_DIR, exist_ok=True)

SAVE_PATH_CSV = "/home/khadas/computer-vision/yolo_output/fish_data.csv"
SAVE_PATH_MODEM_CSV = "/home/khadas/computer-vision/yolo_output/send_data.csv"
SAVE_CSV = False

COLLECT_MODE = True  # Set to True to enable data collection mode

CAM_INDEX = 1
FRAME_W, FRAME_H = 1280, 720

MOTION_THR = 3.5          # % of changed pixels to consider "motion"
NO_MOTION_LIMIT = 30      # stop tracking after this many consecutive no-motion frames
SHOW = False              # set True if you have a display
FRAME_CAPTURE = 3


# Initialize RealSense pipeline
pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
#cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30) # will create issues combined with separate webcam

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

cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened(): #check if camera is connected
    raise Exception("Error: Could not open webcam")

prev_gray = None
frame_idx = 0

last_saved_file = None
motion_detected = False
no_motion_count = 0
track_history = defaultdict(list)
last_frame_for_saving = None
try:
    while True:
        frames = pipe.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        if not depth_frame:
            print("No frames received from RealSense")
            continue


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

        if change_ratio > MOTION_THR and not motion_detected:
            print("Motion Detected! Capturing stream.")
            motion_detected = True
            no_motion_count = 0
            starttime = round(time.time())
            starttime = time.strftime("%Y%m%d_%H%M%S", time.localtime())
            timestamp_dir = os.path.join(SAVE_DIR, f"track_{starttime}")
            os.makedirs(timestamp_dir, exist_ok=True)
        if motion_detected:
            frame_idx += 1
            if frame_idx % FRAME_CAPTURE == 0 and frame_idx < 450:
                img_save_path = os.path.join(timestamp_dir, f"motion_capture_{frame_idx:05d}.jpg")
                cv2.imwrite(img_save_path, curr_frame)
                #print("Image saved at: ", img_save_path)
                prev_gray = curr_gray
            elif frame_idx >= 450:
                print("Done saving data stream.")
                motion_detected = False
                frame_idx = 0
                time.sleep(15)  # wait before next detection




except KeyboardInterrupt:
    print("Keyboard interrupt received. Exiting...")

finally:
    print("Releasing resources...")
    cap.release()
    pipe.stop()
    time.sleep(0.5)
    
