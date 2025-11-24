import os
import cv2
import csv
import time
import numpy as np
from ultralytics import YOLO
import pyrealsense2 as rs
from collections import defaultdict
from src.cv_algorithm.tools.yolo_tracker import Tracker


"""Test tracking using a camera feed from RealSense. 
Saves annotated frames and tracking data when motion is detected.
SAVE_TIMING option to record tracking time per frame.
If too many frames per second, adjust FRAME_CAPTURE to save every nth frame.
Settings:
- SAVE_IMG (bool):   True -> saves annotated images during tracking.
                     False -> stores images in buffer and saves after tracking ends.
- IMGSZ (int):       Size to which frames are resized before tracking.
- FRAME_CAPTURE (int): Capture every Nth frame when motion is detected.
- FRAME_W, FRAME_H (int): Resolution for RealSense depth stream.

"""

# ----------------- config -----------------
MODEL_PATH = "/home/khadas/computer-vision/yolo_output/nanoBestYolo.pt"
SAVE_DIR   = "/home/khadas/computer-vision/yolo_output/data_collection/tracking"
#FLAG_PATH  = "/home/khadas/computer-vision/yolo_output/publishing.flag"
#MODEL_PATH = r"C:\Users\ulrikkbh\OneDrive - NTNU\Documents\code\CV\Computer-Vision\yolo_output\nanoBestYolo.pt"
#SAVE_DIR = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Khadas\Tracking\Tracking results\data_collection"

# Save paths

SAVE_PATH_CSV = "/home/khadas/computer-vision/yolo_output/fish_data.csv"
SAVE_PATH_MODEM_CSV = "/home/khadas/computer-vision/yolo_output/send_data.csv"
SAVE_CSV = False

COLLECT_MODE = True  # Set to True to enable data collection mode

CAM_INDEX = 4
FRAME_W, FRAME_H = 1280, 720

MOTION_THR = 3.5          # % of changed pixels to consider "motion"
NO_MOTION_LIMIT = 450      # stop tracking after this many consecutive no-motion frames
SHOW = False              # set True if you have a display
FRAME_CAPTURE = 10
SAVE_TIMING = True
SAVE_IMG = False
PROCESS_DURING = True
IMGSZ = 640

def save_frames_batch(frames_buffer, annotated_buffer, timestamp_dir):
        """Save frames in batch to reduce I/O overhead."""
        for frame_data in frames_buffer:
            cv2.imwrite(frame_data['path'], frame_data['frame'])
        
        for frame_data in annotated_buffer:
            cv2.imwrite(frame_data['path'], frame_data['frame'])
        
        frames_buffer.clear()
        annotated_buffer.clear()

def timing_avg(track_time):
        times = list(track_time)
        if len(times) == 0:
            return 0.0
        return sum(times) / len(times)





os.makedirs(SAVE_DIR, exist_ok=True)

# Load YOLO model
model = YOLO(MODEL_PATH)
track_history = defaultdict(lambda: [])



# Initialize RealSense pipeline
pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.depth, FRAME_W, FRAME_H, rs.format.z16, 30)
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

cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened(): #check if camera is connected
    raise Exception("Error: Could not open webcam")

tracker = Tracker(model_path=MODEL_PATH, timing=SAVE_TIMING, save_img=SAVE_IMG, process_during=PROCESS_DURING, imgsz=IMGSZ)

prev_gray = None
frame_idx = 0

last_saved_file = None
motion_detected = False
no_motion_count = 0
track_history = defaultdict(list)
last_frame_for_saving = None
full_pipeline_time = defaultdict(lambda: [])


frames_to_save = []
annotated_frames_to_save = []

def save_frames_batch(frames_buffer, annotated_buffer, timestamp_dir):
    """Save frames in batch to reduce I/O overhead."""
    for frame_data in frames_buffer:
        cv2.imwrite(frame_data['path'], frame_data['frame'])
    
    for frame_data in annotated_buffer:
        cv2.imwrite(frame_data['path'], frame_data['frame'])
    
    frames_buffer.clear()
    annotated_buffer.clear()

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
            timestamp = round(time.time())
            timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
            timestamp_dir = os.path.join(SAVE_DIR, f"track_{timestamp}")
            os.makedirs(timestamp_dir, exist_ok=True)
        else:
            no_motion_count += 1
        if motion_detected:
            frame_idx += 1
            if frame_idx % FRAME_CAPTURE == 0 and frame_idx < 450:
                start_time = time.perf_counter()
                img_save_path = os.path.join(timestamp_dir, f"motion_capture_{frame_idx:05d}.jpg")
                annotated_frame = tracker.track_frame(curr_frame,frame_idx=frame_idx) #tracker not using depth for now, could be added later
                annotated_save_path = os.path.join(timestamp_dir, f"annotated_{frame_idx:05d}.jpg")
                if SAVE_IMG:
                    cv2.imwrite(img_save_path, curr_frame)
                    cv2.imwrite(annotated_save_path, annotated_frame)
                else:
                    frames_to_save.append({'path': img_save_path, 'frame': curr_frame})
                    annotated_frames_to_save.append({'path': annotated_save_path, 'frame': annotated_frame})
                prev_gray = curr_gray
                end_time = time.perf_counter()
                full_pipeline_time[frame_idx] = end_time - start_time
            elif frame_idx >= 450 or no_motion_count >= NO_MOTION_LIMIT:
                if SAVE_IMG == False:
                    save_frames_batch(frames_to_save, annotated_frames_to_save, timestamp_dir)
                full_pipeline_avg = timing_avg(full_pipeline_time.values())
                yolo_avg = timing_avg(tracker.track_time.values())
                tracker.write_tracks(timestamp_dir, timing_avg_value=full_pipeline_avg, yolo_avg=yolo_avg)
                motion_detected = False
                frame_idx = 0
                no_motion_count = 0
                print("Done saving data stream.")
                time.sleep(15)  # wait before next detection




except KeyboardInterrupt:
    print("Keyboard interrupt received. Exiting...")

finally:
    print("Releasing resources...")
    cap.release()
    pipe.stop()
    time.sleep(0.5)
    
