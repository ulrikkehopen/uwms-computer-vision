import os
import cv2
import csv
import time
import numpy as np
from ultralytics import YOLO
import pyrealsense2 as rs
from cv_algorithm.tools.restore_ROI import restore_ROI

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
            print("Image saved at: ", last_saved_file)
            motion_detected = True

        if motion_detected and last_saved_file:
            print("Running YOLO on captured image")
            results = model.predict([last_saved_file], conf=0.4) # adjust confidence here

            for result in results:
                boxes = result.boxes if result.boxes is not None else []
                object_count = len(boxes)
                print("Total objects detected: ", object_count)

                detected_image = cv2.imread(last_saved_file)
                detected_image_enh = detected_image.copy()

                fish_lengths = [] # saving the length of each fish to an array

                for box in boxes:
                    x_min, y_min, x_max, y_max = box.xyxy[0].tolist()
                    x_center = int((x_min + x_max) / 2)
                    y_center = int((y_min + y_max) / 2)
                    box_width = x_max - x_min
                    box_height = y_max - y_min

                    x_center = np.clip(x_center, 0, depth_image.shape[1] - 1)
                    y_center = np.clip(y_center, 0, depth_image.shape[0] - 1)

                    depth_value = depth_image[y_center, x_center] / 10  # mm to cm convert

                    if depth_value == 0:
                        print("Skipping object at ", x_center," ", y_center, "due to invalid depth")
                        continue

                    alpha = abs((x_center - 1280/2) / (1280/2))
                    gamma = abs((y_center - 720/2) / (720/2))
                    
                    fish_length = (2 * (box_width/1280) * np.tan(np.radians(69/2)) * depth_value) / (np.sqrt(1 + np.tan(np.radians(69/2))**2 * alpha**2))
                    fish_height = ( 2 * (box_height/720) * np.tan(np.radians(42/2)) * depth_value) / (np.sqrt(1 + np.tan(np.radians(42/2))**2 * gamma**2))
                    fish_lengths.append(fish_length) # add all the fish lengths to the array

                    print("Object at", x_center, y_center, "has depth", round(depth_value, 2), "cm")
                    print("fish lenght is ", round(fish_length, 2))     

                    confidence = round(box.conf[0].item(), 2) if box.conf is not None else 0.0
                    class_id = int(box.cls[0].item()) if box.cls is not None else -1
                    center = f"({x_center}, {y_center})"

                    # find fish data
                    fish_array = [timestamp, class_id, object_count, confidence, center, depth_value, round(fish_length, 2), round(fish_height, 2)]

                    print("saving object in csv")
                    with open(save_path_csv, mode='a', newline='') as file:
                        writer = csv.writer(file)
                        writer.writerow(fish_array)

                    time.sleep(0.2)
                    
                    # Draw results on the image
                    cv2.circle(detected_image, (x_center, y_center), 5, (0, 0, 255), -1)
                    cv2.rectangle(detected_image, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 0), 2)
                    t1 = time.perf_counter()
                    # Added part: enhance detected fish region
                    # Assuming these coordinates give roi of image
                    detected_image_enh = restore_ROI(detected_image_enh[int(y_min):int(y_max), int(x_min):int(x_max)])
                    t2 = time.perf_counter()
                    print(f"Enhancement took {t2 - t1:.5f} seconds")

                fish_groups, fish_numbers = average(fish_lengths)
                for i in range(0, len(fish_groups)):

                    send_array = [float(timestamp % 100000), float(fish_numbers[i]), round(fish_groups[i], 2)]
                    with open(save_path_modem_csv, mode='a', newline='') as file:
                        writer = csv.writer(file)
                        writer.writerow(send_array)

                detect_save_path = os.path.join(save_dir, f"detection_{timestamp}.jpg")
                cv2.imwrite(detect_save_path, detected_image)
                # Save enhanced image too
                enhanced_save_path = os.path.join(save_dir, f"detection_{timestamp}_enh.jpg")
                cv2.imwrite(enhanced_save_path, detected_image_enh)  

            # Create flag to trigger ROS 2 publisher
            open("/home/khadas/computer-vision/yolo_output/publishing.flag", 'w').close()
            print("Flag file created to trigger publisher.")

            motion_detected = False
            last_saved_file = None
            print("finished processing image, start waiting 15 seconds")
            time.sleep(15)

        prev_gray = curr_gray

except KeyboardInterrupt:
    print("Keyboard interrupt received. Exiting...")

finally:
    print("Releasing resources...")
    cap.release()
    pipe.stop()
    
