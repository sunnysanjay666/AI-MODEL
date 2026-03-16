import cv2
import numpy as np

# Paths to YOLO files
cfg_path = r"C:\AI-MODEL\yolo-cfg\yolov4-tiny.cfg"
weights_path = r"C:\AI-MODEL\yolo-cfg\yolov4-tiny.weights"
names_path = r"C:\AI-MODEL\yolo-cfg\coco.names"

# Load YOLO
net = cv2.dnn.readNet(weights_path, cfg_path)
with open(names_path, 'r') as f:
    classes = [line.strip() for line in f.readlines()]

layer_names = net.getLayerNames()
output_layers = [layer_names[i-1] for i in net.getUnconnectedOutLayers()]

# Vehicle classes we care about
vehicle_classes = ['car', 'bus', 'truck', 'motorbike', 'bicycle']

# Start webcam (or replace 0 with video path)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width, channels = frame.shape

    # Prepare input for YOLO
    blob = cv2.dnn.blobFromImage(frame, 1/255, (416,416), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    # Extract bounding boxes
    class_ids, confidences, boxes = [], [], []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:
                label = classes[class_id]
                if label in vehicle_classes:  # Only vehicles
                    center_x = int(detection[0]*width)
                    center_y = int(detection[1]*height)
                    w = int(detection[2]*width)
                    h = int(detection[3]*height)
                    x = int(center_x - w/2)
                    y = int(center_y - h/2)
                    boxes.append([x,y,w,h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

    # Non-max suppression to remove duplicates
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    vehicle_count = 0
    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            label = classes[class_ids[i]]
            conf = confidences[i]
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, f"{label} {int(conf*100)}%", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
            vehicle_count += 1

    # Display vehicle count
    cv2.putText(frame, f"Vehicles: {vehicle_count}", (10,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.imshow("Vehicle Detection AI", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()