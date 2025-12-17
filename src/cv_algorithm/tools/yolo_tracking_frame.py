from collections import defaultdict
import os
import cv2
import csv
import time
import numpy as np
from ultralytics import YOLO
import time
from PIL import Image, ImageOps

#import pyrealsense2 as rs

def get_video_frame_size(path):
    """
    Open the video at `path`, read the first frame and return (width, height).
    Raises IOError if the video cannot be opened or the first frame cannot be read.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise IOError(f"Cannot read first frame from: {path}")
    h, w = frame.shape[:2]
    return w, h

def normalize_box(x1, y1, x2, y2, frame_w, frame_h):
    """
    Normalize box coordinates to [0,1] using frame width/height.
    Returns (nx1, ny1, nx2, ny2).
    """
    return x1 / frame_w, y1 / frame_h, x2 / frame_w, y2 / frame_h


def write_to_csv(results, out_dir):
    """
     Write tracking results to a CSV file in `out_dir`.
    """
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    if not os.path.exists(out_dir):
        out_csv = os.path.join(os.getcwd(), f"tracking_results_{timestamp}.csv")
    else:
        out_csv = os.path.join(out_dir, f"tracking_results_{timestamp}.csv")

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "cx", "cy", "conf", "class", "track_id"])

        frame_idx = 0
        for res in results:
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                frame_idx += 1
                continue

            boxes = getattr(res, "boxes", None)
            if boxes is None or boxes.xyxy is None:
                continue

            # Extract arrays
            xywh = boxes.xywhn.cpu().numpy()                                
            conf = boxes.conf.cpu().numpy() if boxes.conf is not None else np.zeros(len(xywh))
            clss = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else np.full(len(xywh), -1, dtype=int)
            tids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.full(len(xywh), -1, dtype=int)

            # Write rows
            for (cx, cy, w, h), c, k, tid in zip(xywh, conf, clss, tids):
                if frame_idx == 0:
                    print(f"Frame {frame_idx}: Object class {k} with ID {tid} at ({cx}, {cy}), conf {c}")
                writer.writerow([
                    frame_idx,
                    round(float(cx), 3), round(float(cy), 3),
                    round(float(cx + w), 3), round(float(cy + h), 3),
                    round(float(c), 4),
                    int(k),
                    int(tid)
                ])

            frame_idx += 1

    print(f"Saved tracking results to: {out_csv}")

def track_video(model_path, video_path, out_dir):
    model = YOLO(model_path)
    # Perform tracking with the model
    results = model.track(video_path, verbose=False,  stream=True, ) #save_conf=True, save_txt=True, # Tracking with default tracker

    write_to_csv(results, out_dir)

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

def track_by_frame(model_path, video_path, out_dir, is_video=True):
    model = YOLO(model_path)
    
    cap = cv2.VideoCapture(video_path)

    # Store the track history
    track_history = defaultdict(lambda: [])

    # Loop through the video frames
    while cap.isOpened():
        # Read a frame from the video
        success, frame = cap.read()

        if success:
            # Run YOLO11 tracking on the frame, persisting tracks between frames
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
                    track = track_history[track_id]
                    track.append((float(x), float(y)))  # x, y center point
                    if len(track) > 30:  # retain 30 tracks for 30 frames
                        track.pop(0)

                    # Draw the tracking lines
                    # points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                    # cv2.polylines(frame, [points], isClosed=False, color=(230, 230, 230), thickness=10)

            # Display the annotated frame
            cv2.imshow("YOLOv8n Tracking", frame)

            # Break the loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            # Break the loop if the end of the video is reached
            break

    # Release the video capture object and close the display window
    cap.release()
    cv2.destroyAllWindows()

def load_image_exif_bgr(path):
    """Read image honoring EXIF orientation; return BGR numpy array."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # rotates/flip per EXIF
    img = ImageOps.contain(img, (640, 640))  # resize to fit in 640x640 box
    img = np.array(img)
    return img

class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.track_history = defaultdict(lambda: [])
    def track_frame(self, frame):

        result = self.model.track(frame, persist=True)[0]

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
                track = self.track_history[track_id]
                track.append((float(x), float(y)))  # x, y center point
                if len(track) > 30:  # retain 30 tracks for 30 frames
                    track.pop(0)

                # Draw the tracking lines
                # points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                # cv2.polylines(frame, [points], isClosed=False, color=(230, 230, 230), thickness=10)
        return frame
    def run_frames(self, frame_path):
        for i, filename in enumerate(os.listdir(frame_path)):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                frame_path = os.path.join(frame_path, filename)
                frame = load_image_exif_bgr(frame_path)

                frame = self.track_frame(frame)
                cv2.imshow("YOLOv8n Tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    

def main():

    model_path = r"C:\Users\ulrikkbh\OneDrive - NTNU\Documents\code\CV\Computer-Vision\yolo_output\nanoBestYolo.pt"
    video_path = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Khadas\Videos\pellets01_left_stereo_flipped_GP019763.avi"
    frames_path_CS = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Data\CS_train\CS_train\images"
    frames_path = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Khadas\Tracking\Tracks_damiano"
    out_dir = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Khadas\Tracking\Tracking results"
    model = YOLO(model_path)

    #track_by_frame(model_path, video_path, out_dir)
    track_history = defaultdict(lambda: [])
    for frame_idx, filename in enumerate(os.listdir(frames_path)):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            frame_path = os.path.join(frames_path, filename)
            #frame = load_image_exif_bgr(frame_path)
            frame = cv2.imread(frame_path)
            #frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            #frame = cv2.resize(frame, (640, 640))
            frame = np.array(frame)

            track_frame(model, frame,track_history,frame_idx)

    # Save the tracking results
    for track_id, track in track_history.items():
        track = np.array(track)
        np.savetxt(os.path.join(out_dir, f"track_{track_id}.txt"), track, delimiter=",", fmt="%.2f")

if __name__ == "__main__":
    main()