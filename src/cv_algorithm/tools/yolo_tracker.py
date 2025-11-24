from collections import defaultdict
import os
import time
import cv2
import numpy as np
from ultralytics import YOLO

class Tracker:
    def __init__(self, model_path, timing=False, imgsz=640, save_img = False, tracker="bytetrack.yaml", process_during=False):
        self.model = YOLO(model_path)
        self.track_history = defaultdict(lambda: [])
        self.track_time = defaultdict(lambda: [])
        self.timing = timing
        self.imgsz = imgsz
        self.save_img = save_img
        self.tracker = tracker
        self.process_during = process_during
    def track_frame(self, frame,frame_idx=0, draw = True, imgsz=None, conf=0.35):
        if imgsz is None:
            imgsz = self.imgsz
        if self.timing:
            t_start = time.perf_counter()

        print("==================")
        #start_time = time.time()
        #result = self.model.track(frame, persist=True, verbose=False, stream=False, tracker=tracker)[0]
        #print("frame time --- %2.5f ms ---" % ((time.time() - start_time) * 1000))
        #print("BoT-SORT Tracking Results:")

        #print(result.speed)
       

        print(f"{self.tracker} Tracking Results:") 
        result = self.model.track(frame, persist=True, verbose=False, stream=False, tracker=self.tracker, imgsz=imgsz, conf=conf)[0]
        #print("frame time --- %2.5f ms ---" % ((time.time() - start_time) * 1000))
        print(result.speed)

        # Get the boxes and track IDs
        if result.boxes and result.boxes.is_track:
            boxes = result.boxes
            track_ids = result.boxes.id.int().cpu().tolist()

            # Visualize the result on the frame
            if draw:
                frame = result.plot()

            # Plot the tracks
            for box, track_id in zip(boxes, track_ids):
                x, y, w, h = box.xywh[0].tolist()
                conf = box.conf[0].item() if box.conf is not None else 0.0
                cls = int(box.cls[0].item()) if box.cls is not None else -1
                if track_id is None:
                    continue
                track = self.track_history[track_id]
                track.append((float(x), float(y), float(w), float(h), conf, cls, frame_idx))  # x, y center point
                if len(track) > 450:
                    track.pop(0)

                # Draw the tracking lines
                # points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                # cv2.polylines(frame, [points], isClosed=False, color=(230, 230, 230), thickness=10)
        if self.timing:
            t_end = time.perf_counter()
            self.track_time[frame_idx] = t_end - t_start
            print(f"Tracking time for frame without saving {frame_idx}: {t_end - t_start:.5f} seconds")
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
    def mode_name(self):
        name = ""
        if self.process_during:
            name += "during_"
        if self.save_img:
            name += "saveimg_"
        return name

    def write_tracks(self, save_dir, filename="track_data", timing_avg_value=None, yolo_avg=None):
        os.makedirs(save_dir, exist_ok=True)
        mode_name = self.mode_name()
        filename = f"{mode_name}{filename}"
        track_file = os.path.join(save_dir, f"{filename}.csv")
        with open(track_file, 'w') as f:
            f.write("# Track Settings\n")
            f.write(f"# Img Size: {self.imgsz}\n")
            f.write(f"# Save Images during tracking: {self.save_img}\n")
            f.write(f"# Process During Tracking: {self.process_during}\n")
            f.write("Tracker: YOLOv8 with {tracker}\n\n")

            if timing_avg_value is not None:
                f.write(f"# Average Tracking Time per Frame (seconds): {timing_avg_value:.5f}\n\n")
            if yolo_avg is not None:
                f.write(f"# Average YOLO Tracking Time per Frame (seconds): {yolo_avg:.5f}\n\n")

            f.write("track_id,x_center,y_center,width,height,confidence,class_id,frame_idx\n")
            for track_id, track in self.track_history.items():
                for item in track:
                    f.write(f"{track_id},{item[0]},{item[1]},{item[2]},{item[3]},{item[4]},{item[5]},{item[6]}\n")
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