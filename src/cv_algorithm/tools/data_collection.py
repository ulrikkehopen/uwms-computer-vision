import os
import cv2
import csv
import time
import numpy as np
from ultralytics import YOLO
import pyrealsense2 as rs
from collections import defaultdict

def average(list):
    list = sorted(list)
    if len(list)<1:
        list.append(0)
    result = []
    group = [list[0]]
    num_array = []
    num = 1
    for fish in list[1:]:
        if (abs(fish-group[-1])<=0.5):
            group.append(fish)
            num += 1
        else:
            result.append(sum(group)/len(group))
            num_array.append(num)
            num = 1
            group = [fish]
            
    result.append(sum(group)/len(group))
    num_array.append(num)
    return result, num_array

def track_frame(model, frame, track_history, frame_idx):
    # Run YOLOv8 tracking on the frame, persisting tracks between frames
            result = model.track(frame, persist=True)[0]

            # Get the boxes and track IDs
            if result.boxes and result.boxes.is_track:
                boxes = result.boxes.xywh.cpu()
                track_ids = result.boxes.id.int().cpu().tolist()

                # Visualize the result on the frame
                frame = result.plot()

                # Plot the tracks
                for box, track_id in zip(boxes, track_ids):
                    x, y, w, h = box
                    if track_id is None:
                        continue
                    track = track_history[track_id]
                    track.append((float(x), float(y), frame_idx))  # x, y center point
                    if len(track) > 30:  # retain 30 tracks for 30 frames
                        track.pop(0)

                    # Draw the tracking lines
                    # points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                    # cv2.polylines(frame, [points], isClosed=False, color=(230, 230, 230), thickness=10)

            # Display the annotated frame
            cv2.imshow("YOLOv8n Tracking", frame)

            # Break the loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return 

def track_and_visualize(model, frame, track_history, frame_idx):
    """Run YOLOv8 tracking on the frame and update track history"""
    result = model.track(frame, persist=True)[0]

    # Get the boxes and track IDs
    if result.boxes and result.boxes.is_track:
        boxes = result.boxes.xywh.cpu()
        track_ids = result.boxes.id.int().cpu().tolist()

        # Visualize the result on the frame
        annotated_frame = result.plot()

        # Update track history
        for box, track_id in zip(boxes, track_ids):
            x, y, w, h = box
            if track_id is None:
                continue
            track = track_history[track_id]
            track.append((float(x), float(y), frame_idx))
            if len(track) > 30:  # retain 30 tracks for 30 frames
                track.pop(0)

        return annotated_frame, True
    
    return frame, False

def save_tracks_images(frame, track_history, save_dir, timestamp):
    """Saves one annotated image per track, drawing the (cx, cy) history."""
    for track_id, pts in track_history.items():
        if not pts:
            continue
        img = frame.copy()
        for (cx, cy, _frame_idx) in pts:
            cv2.circle(img, (int(cx), int(cy)), 3, (0, 255, 0), -1)
        path = os.path.join(save_dir, f"track_{timestamp}_id{track_id}.jpg")
        cv2.imwrite(path, img)
    print(f"Saved {len(track_history)} track images")


# ----------------- config -----------------
#MODEL_PATH = "/home/khadas/computer-vision/yolo_output/nanoBestYolo.pt"
#SAVE_DIR   = "/home/khadas/computer-vision/yolo_output/results"
#FLAG_PATH  = "/home/khadas/computer-vision/yolo_output/publishing.flag"
MODEL_PATH = r"C:\Users\ulrikkbh\OneDrive - NTNU\Documents\code\CV\Computer-Vision\yolo_output\nanoBestYolo.pt"
save_dir = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Khadas\Tracking\Tracking results\testing"

COLLECT_MODE = True  # Set to True to enable data collection mode

CAM_INDEX = 4
FRAME_W, FRAME_H = 1280, 720

MOTION_THR = 3.5          # % of changed pixels to consider "motion"
NO_MOTION_LIMIT = 30      # stop tracking after this many consecutive no-motion frames
SHOW = False              # set True if you have a display

# Save paths
save_path_csv = "/home/khadas/computer-vision/yolo_output/fish_data.csv"
save_path_modem_csv = "/home/khadas/computer-vision/yolo_output/send_data.csv"

save_dir_detections = os.path.join(save_dir, "/detections")
save_dir_tracks =  os.path.join(save_dir, "/tracks")

os.makedirs(save_dir_detections, exist_ok=True)
os.makedirs(save_dir_tracks, exist_ok=True)

#os.makedirs(SAVE_DIR, exist_ok=True)

# Load YOLO model
model = YOLO(MODEL_PATH)
track_history = defaultdict(lambda: [])



# Initialize RealSense pipeline
pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
#cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
rs_started = False
try:
    pipe.start(cfg)
    rs_started = True
    time.sleep(0.3)  # warm-up
except Exception as e:
    print(f"Failed to start RealSense: {e}")


# Exposure settings
#sensor = pipe.get_active_profile().get_device().query_sensors()[1]
#sensor.set_option(rs.option.enable_auto_exposure, 1)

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
state = "IDLE"  # or "TRACKING"
no_motion_count = 0
track_history = defaultdict(list)
burst_start_ts = None
last_frame_for_saving = None
try:
    while True:
        frames = pipe.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        depth_image = np.asanyarray(depth_frame.get_data())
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

        if state == "IDLE":
                if change_ratio > 3.5:
                    print("Motion Detected! Starting capture.")
                    state = "TRACKING"
                    no_motion_count = 0
                    track_history.clear()
                    burst_start_ts = int(time.time())
                    frame_idx = 0
                    print(f"[TRACK] start burst at {burst_start_ts}")
        
        elif state == "TRACKING":
            if not COLLECT_MODE:
                print("Running YOLO tracking on captured image")
                annotated_frame, detected = track_and_visualize(model, curr_frame, track_history, frame_idx)
            frame_idx += 1
            burst_frame_count += 1

            if change_ratio > 3.5:
                    no_motion_count = 0
                    status_text
            else:
                    no_motion_count += 1
                    status_text = f"No motion count: {no_motion_count}/{NO_MOTION_LIMIT}"
            if SHOW and not COLLECT_MODE:
                cv2.putText(annotated_frame, f"State: TRACKING | {status_text}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(annotated_frame, f"Tracks: {len(track_history)} | Frame: {burst_frame_count}", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow("Fish Detection", annotated_frame)

            if no_motion_count >= NO_MOTION_LIMIT:
                print(f"No motion for {NO_MOTION_LIMIT} frames. Ending tracking.")
                print(f"Tracked {len(track_history)} fish over {burst_frame_count} frames")
                
                # Save results
                if track_history and not COLLECT_MODE:
                    # Save final annotated frame
                    final_save_path = os.path.join(save_dir_detections, 
                                                   f"detection_{burst_start_ts}.jpg")
                    cv2.imwrite(final_save_path, annotated_frame)
                    print(f"Saved detection image: {final_save_path}")
                    
                    # Save individual tracks
                    save_tracks_images(curr_frame, track_history, save_dir_tracks, burst_start_ts)
                if COLLECT_MODE:
                    # Save raw images for data collection
                    for i in range(burst_frame_count):
                        img_save_path = os.path.join(save_dir_detections, 
                                                     f"burst_{burst_start_ts}_frame_{i}.jpg")
                        cv2.imwrite(img_save_path, curr_frame)
                    print(f"Saved {burst_frame_count} images for data collection starting at burst {burst_start_ts}")
                
                # Reset to IDLE
                state = "IDLE"
                no_motion_count = 0
                track_history.clear()
                burst_start_ts = None
                burst_frame_count = 0

                prev_gray = curr_gray
                # Check for quit command
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quit command received")
            break


except KeyboardInterrupt:
    print("Keyboard interrupt received. Exiting...")

finally:
    print("Releasing resources...")
    cap.release()
    pipe.stop()
    time.sleep(0.5)
    cv2.destroyAllWindows()
    
