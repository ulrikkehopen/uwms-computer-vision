import os
import cv2
import csv
import time
import numpy as np
from ultralytics import YOLO
import time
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


def main():

    model_path = r"C:\Users\ulrikkbh\OneDrive - NTNU\Documents\code\CV\Computer-Vision\yolo_output\nanoBestYolo.pt"
    video_path = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Khadas\Videos\pellets01_left_stereo_flipped_GP019763.avi"
    out_dir = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Khadas\Tracking\Tracking results"


    model = YOLO(model_path)
    # Perform tracking with the model
    results = model.track(video_path, verbose=False,  stream=True, ) #save_conf=True, save_txt=True, # Tracking with default tracker

    write_to_csv(results, out_dir)

if __name__ == "__main__":
    main()