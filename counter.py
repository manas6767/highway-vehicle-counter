import cv2
import numpy as np

vid = cv2.VideoCapture('vehicles.mp4')
width = vid.get(cv2.CAP_PROP_FRAME_WIDTH)
height = vid.get(cv2.CAP_PROP_FRAME_HEIGHT)
fps = vid.get(cv2.CAP_PROP_FPS)

bg_subtractor = cv2.createBackgroundSubtractorMOG2(history = 500, varThreshold = 25, detectShadows = True) # in simple words motion detector
# history - It sees past 500(max) frames to understand what an empty highway looks like
# when a new frame arrives, it chekcs how much the color varies from the empty highway it remmeber rs, this is whee variance threshols come sinto play
# varThreshold stands for Variance Threshold—it is the strictness cutff MOG2 uses to decide whether a pixel 
# has changed enough to count as a moving car instead of normal background road.

def clean_mask(fg_mask): # to clean each frame when we call it
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (18,18))

    # Everything in 200 to 255 range becomes white, everythign else black
    _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

    mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, open_kernel) # This clears out the tiny white spots
    # open is ran first beacause since we use larger kernel for close it may collect a grp of pixel noise and make it a vehicle 
    # so we use it after clearing the noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations = 1) # This fills the tiny black spots

    return mask

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output.mp4", fourcc, fps, (int(width), int(height)))


roi_top = int(height*0.55) # roi - region of interest, since we have minimum error in that particular region
line_y = int(height*0.72)
roi_bottom = int(height*0.95)

tracked_vehicles = {}
next_id = 0
counted_ids = set()
left_count = 0
right_count = 0
mid_x = int(width*0.47) # mid to separate left and right

while vid.isOpened():

    ret, frame = vid.read() # ret is a bool which is True if a frame is grabbed

    if ret == False: # This means video has ended
        break

    fg_mask = bg_subtractor.apply(frame)
    cleaned_mask = clean_mask(fg_mask)

    contours, _  = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 2500: # noise
            continue

        x,y,w,h = cv2.boundingRect(cnt)

        if h < 60 or w < 60:
            continue
        boxes.append((x,y,w,h))

    current_centres = []
    for i in range(len(boxes)):
        x, y, w, h = boxes[i]
        cx, cy = x + w//2, y + h//2
        is_nested = False

        for j in range(len(boxes)):
            if j != i:
                if (
                    (boxes[j][0] < cx < boxes[j][0] + boxes[j][2]) and
                    (boxes[j][1] < cy < boxes[j][1] + boxes[j][3]) and
                    (w * h < boxes[j][2] * boxes[j][3])
                ):
                    is_nested = True
                    break

        if is_nested == False:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255,0,0), 3) # rectangle around the vehicles
            cv2.circle(frame, (cx, cy), 4, (0,255,0), -1) # Point at the center
            if roi_top < cy < roi_bottom:
                current_centres.append((cx,cy))
    new_tracked = {}
    used_ids = set()
    
    for (cx,cy) in current_centres:
        best_id = None # Assumes that it has no match from the previous frame
        min_dist = 75 # max pixels moved by a car in 1 frame

        for vid_id, (prev_x,prev_y) in tracked_vehicles.items():
            if vid_id in used_ids:
                continue

            dist = np.hypot(cx - prev_x, cy - prev_y)
            if dist < min_dist:
                min_dist = dist
                best_id = vid_id



        if best_id is not None:
                new_tracked[best_id] = (cx,cy)
                used_ids.add(best_id)
                prev_y = tracked_vehicles[best_id][1]

                if prev_y < line_y and cy >= line_y and cx < mid_x:
                    left_count += 1
                elif prev_y > line_y and cy <= line_y and cx >= mid_x:
                    right_count += 1
                    counted_ids.add(best_id)
        else:
                new_tracked[next_id] = (cx,cy)
                next_id += 1
    
    tracked_vehicles = new_tracked

    cv2.line(frame, (0, line_y), (int(width), line_y), (0, 0, 255), 3)

    for vid_id, (cx, cy) in tracked_vehicles.items():
        cv2.putText(frame, f"ID {vid_id}", (cx + 10, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    (left_w, left_h), _ = cv2.getTextSize(f"Left: {left_count}", cv2.FONT_HERSHEY_SIMPLEX, 5, 3)
    (right_w, right_h), _ = cv2.getTextSize(f"Right: {right_count}", cv2.FONT_HERSHEY_SIMPLEX, 5, 3)
    cv2.putText(frame, f"Left: {left_count}", (30, left_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 255, 0), 3)
    cv2.putText(frame, f"Right: {right_count}", (int(width) - right_w - 30, right_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 255, 0), 3)

    out.write(frame)

vid.release()
out.release()

