import os
import cv2
import numpy as np

vid = cv2.VideoCapture("vehicles.mp4")
total_frames = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))

# Pick 6 evenly spaced frame numbers (starting at frame 100 so MOG2 has warmed up)
sample_frames = set(np.linspace(100, total_frames - 10, 6, dtype=int))

os.makedirs("mask_samples", exist_ok=True)

bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)
open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (18, 18))

frame_idx = 0
max_target = max(sample_frames)

while vid.isOpened():
    ret, frame = vid.read()
    if not ret:
        break

    frame_idx += 1
    fg_mask = bg_subtractor.apply(frame)

    if frame_idx in sample_frames:
        _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, open_kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel, iterations=1)

        cv2.imwrite(f"mask_samples/f{frame_idx}_0_orig.jpg", frame)
        cv2.imwrite(f"mask_samples/f{frame_idx}_1_thresh.jpg", thresh)
        cv2.imwrite(f"mask_samples/f{frame_idx}_2_open.jpg", opened)
        cv2.imwrite(f"mask_samples/f{frame_idx}_3_close.jpg", closed)
        print(f"Saved masks for frame {frame_idx}")

    if frame_idx >= max_target:
        break

vid.release()
print("Done! Open the 'mask_samples' folder to inspect the images.")