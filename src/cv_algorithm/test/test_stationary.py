import os
import cv2
import csv
import time
import numpy as np
from ultralytics import YOLO
import pyrealsense2 as rs
from collections import defaultdict
from src.cv_algorithm.tools.yolo_tracker import Tracker
from src.cv_algorithm.tools.restore_ROI import restore_ROI


def test_tracking_from_frames(model_path, frame_dir, save_dir):
    """Test tracking on a sequence of frames stored in a directory."""
    tracker = Tracker(model_path=model_path)
    tracker.run_frames(frame_dir)
    tracker.write_tracks(save_dir)
    tracker.release()

def test_dehaze_on_frames(frame_dir, save_dir, show=False, save=True):
    """Test dehazing on a sequence of frames stored in a directory. Dehazing whole images"""
    for filename in os.listdir(frame_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            input_path = os.path.join(frame_dir, filename)
            img = cv2.imread(input_path)
            if img is None:
                print(f"Failed to load image: {input_path}")
                continue

            start = time.time()
            enhanced = restore_ROI(img)
            end = time.time()
            print(f"Processed {filename} in {end - start:.5f} seconds.")
            if show:            
                cv2.imshow("Enhanced image", enhanced)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            if save:
                name, ext = os.path.splitext(filename)
                enhanced_filename = f"{name}_enhanced_roi_test{ext}"
                cv2.imwrite(os.path.join(save_dir, enhanced_filename), enhanced)
                print(f"Saved enhanced image: {enhanced_filename}")

def test_tracking_from_camera():
    """Test tracking using a camera feed from RealSense."""
    


    # ----------------- config -----------------
    MODEL_PATH = r"C:\Users\ulrikkbh\OneDrive - NTNU\Documents\code\CV\Computer-Vision\yolo_output\nanoBestYolo.pt"
    SAVE_DIR = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Khadas\Tracking\Tracking results\data_collection"

    # Save paths

    SAVE_PATH_CSV = "/home/khadas/computer-vision/yolo_output/track_data.csv"
    SAVE_PATH_MODEM_CSV = "/home/khadas/computer-vision/yolo_output/send_data.csv"
    SAVE_CSV = False

    COLLECT_MODE = True  # Set to True to enable data collection mode

    CAM_INDEX = 1
    FRAME_W, FRAME_H = 1280, 720
    FRAME_W, FRAME_H = 640, 480



    MOTION_THR = 3.5          # % of changed pixels to consider "motion"
    NO_MOTION_LIMIT = 450      # stop tracking after this many consecutive no-motion frames
    SHOW = False              # set True if you have a display
    FRAME_CAPTURE = 3        # capture every Nth frame when motion detected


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

    cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened(): #check if camera is connected
        raise Exception("Error: Could not open webcam")

    tracker = Tracker(model_path=MODEL_PATH, timing=True)

    prev_gray = None
    frame_idx = 0

    last_saved_file = None
    motion_detected = False
    no_motion_count = 0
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
                    img_save_path = os.path.join(timestamp_dir, f"motion_capture_{frame_idx:05d}.jpg")
                    cv2.imwrite(img_save_path, curr_frame)
                    annotated_frame = tracker.track_frame(curr_frame,frame_idx=frame_idx) #tracker not using depth for now, could be added later
                    img_save_path = os.path.join(timestamp_dir, f"annotated_{frame_idx:05d}.jpg")
                    cv2.imwrite(img_save_path, annotated_frame)
                    #print("Image saved at: ", img_save_path)
                    prev_gray = curr_gray
                elif frame_idx >= 450 or no_motion_count >= NO_MOTION_LIMIT:
                    print("Done saving data stream.")
                    tracker.write_tracks(timestamp_dir)
                    motion_detected = False
                    frame_idx = 0
                    no_motion_count = 0
                    time.sleep(15)  # wait before next detection




    except KeyboardInterrupt:
        print("Keyboard interrupt received. Exiting...")

    finally:
        print("Releasing resources...")
        cap.release()
        pipe.stop()
        time.sleep(0.5)
    


def main():
    MODEL_PATH = r"C:\Users\ulrikkbh\OneDrive - NTNU\Documents\code\CV\Computer-Vision\yolo_output\nanoBestYolo.pt"
    FRAME_DIR = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Khadas\Tracking\Tracking results\data_collection\track_20251112_163709"
    SAVE_DIR = os.path.join(FRAME_DIR, "tracking_results_stationary")
    #test_tracking_from_frames(MODEL_PATH, FRAME_DIR, SAVE_DIR)
    test_tracking_from_camera()

    

if __name__ == "__main__":
    main()