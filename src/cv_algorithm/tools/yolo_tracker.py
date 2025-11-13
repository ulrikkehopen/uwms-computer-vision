from collections import defaultdict
import os
import time
import cv2
import numpy as np
from ultralytics import YOLO

class Tracker:
    def __init__(self, model_path, timing=False):
        self.model = YOLO(model_path)
        self.track_history = defaultdict(lambda: [])
        self.track_time = defaultdict(lambda: [])
        self.timing = timing
    def track_frame(self, frame,frame_idx=0):
        if self.timing:
            t_start = time.perf_counter()


        result = self.model.track(frame, persist=True, verbose=False)[0]

        # Get the boxes and track IDs
        if result.boxes and result.boxes.is_track:
            boxes = result.boxes
            track_ids = result.boxes.id.int().cpu().tolist()

            # Visualize the result on the frame
            frame = result.plot()

            # Plot the tracks
            for box, track_id in zip(boxes, track_ids):
                x, y, w, h = box.xywh[0].tolist()
                conf = box.conf[0].item() if box.conf is not None else 0.0
                cls = int(box.cls[0].item()) if box.cls is not None else -1
                if track_id is None:
                    continue
                track = self.track_history[track_id]
                track.append((float(x), float(y), conf, cls, frame_idx))  # x, y center point
                if len(track) > 300:  # retain 30 tracks for 30 frames
                    track.pop(0)

                # Draw the tracking lines
                # points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                # cv2.polylines(frame, [points], isClosed=False, color=(230, 230, 230), thickness=10)
            if self.timing:
                t_end = time.perf_counter()
                self.track_time[frame_idx] = t_end - t_start
        return frame
    def run_frames(self, frame_dir):
        for i, filename in enumerate(os.listdir(frame_dir)):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                frame_path = os.path.join(frame_dir, filename)
                frame = cv2.imread(frame_path)
                frame = np.array(frame)
                frame = self.track_frame(frame)
                cv2.imshow("YOLOv8n Tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    def release(self):
        cv2.destroyAllWindows()

    def write_tracks_separate(self, save_dir, filename_prefix="tracks"):
        os.makedirs(save_dir, exist_ok=True)
        for track_id, track in self.track_history.items():
            track_file = os.path.join(save_dir, f"track_{track_id}.txt")

            with open(track_file, 'w') as f:
                f.write("x_center,y_center,confidence,class_id,frame_idx\n")
                for item in track:
                    f.write(f"{item[0]},{item[1]},{item[2]},{item[3]},{item[4]}\n")
    
    def write_tracks(self, save_dir, filename="track_data"):
        os.makedirs(save_dir, exist_ok=True)
        track_file = os.path.join(save_dir, f"{filename}.csv")
        with open(track_file, 'w') as f:
            f.write("track_id,x_center,y_center,confidence,class_id,frame_idx\n")
            for track_id, track in self.track_history.items():
                for item in track:
                    f.write(f"{track_id},{item[0]},{item[1]},{item[2]},{item[3]},{item[4]}\n")
            if self.timing:
                f.write("\n# Tracking Time per Frame (seconds)\n")
                f.write("frame_idx,tracking_time\n")
                for frame_idx, tracking_time in self.track_time.items():
                    f.write(f"{frame_idx},{tracking_time}\n")

    
def main():
    MODEL_PATH = r"C:\Users\ulrikkbh\OneDrive - NTNU\Documents\code\CV\Computer-Vision\yolo_output\nanoBestYolo.pt"
    FRAME_DIR = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Khadas\Tracking\Tracking results\data_collection\track_20251112_163709"
    SAVE_DIR = os.path.join(FRAME_DIR, "tracking_results")
    tracker = Tracker(model_path=MODEL_PATH)
    tracker.run_frames(FRAME_DIR)
    tracker.write_tracks(SAVE_DIR)
    tracker.release()

if __name__ == "__main__":
    main()