import os
import cv2

class VideoProcessor:
    def extract_frames(self, video_path, output_dir, step=25):
        os.makedirs(output_dir, exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            if frame_count % step == 0:
                cv2.imwrite(os.path.join(output_dir, f"{frame_count:05d}.jpg"), frame)
            frame_count += 1
        cap.release()
