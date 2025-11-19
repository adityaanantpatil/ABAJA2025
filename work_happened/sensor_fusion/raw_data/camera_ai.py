from ultralytics import YOLO

# Load a pre-trained YOLOv10n model
model = YOLO("yolov10n.pt")

# Perform object detection on an image
results = model(0)

# Filter class
for result in results:
    person_boxes = result.boxes[result.boxes.cls == 0]

    result.boxes = person_boxes
    # Display the results
    result.show()
