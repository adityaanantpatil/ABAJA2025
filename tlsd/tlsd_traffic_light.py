# tsld_abaja_2025.py - Traffic Sign/Light Detection for aBAJA SAEINDIA 2025

import os
import re
import time
import traceback  # For detailed error logging

import cv2
import easyocr  # Make sure to install: pip install easyocr
import numpy as np
from ultralytics import YOLO

# Import CAN communication module
from can_communication import enqueue_cmd

# --- CONFIGURATION ---
MODEL_PATH = "best.pt"
VIDEO_SOURCE = (
    0  # Use 0 for the first webcam, or provide a path to a video file for testing
)
CONFIDENCE_THRESHOLD = 0.5  # Adjust as needed

# Video logging settings based on aBAJA rules
VIDEO_OUTPUT_PATH = "tsld_run_log.mp4"
RESOLUTION = (640, 480)
FPS = 20.0  # Rulebook requires minimum 10fps

# Debug settings
DEBUG_DIR = "debug_images"
SAVE_DEBUG_IMAGES = True
print(f"Current working directory: {os.getcwd()}")
try:
    os.makedirs(DEBUG_DIR, exist_ok=True)
    print(f"Debug directory created/exists at: {os.path.abspath(DEBUG_DIR)}")
    # Test if we can write to the directory
    test_file = os.path.join(DEBUG_DIR, "test_write.txt")
    with open(test_file, "w") as f:
        f.write("Test")
    os.remove(test_file)
    print("Directory is writable")
except Exception as e:
    print(f"Error with debug directory: {e}")
    traceback.print_exc()
    SAVE_DEBUG_IMAGES = False
    print("Disabled debug image saving due to errors")

# EasyOCR settings
try:
    print("Initializing EasyOCR - this may take a moment...")
    OCR_READER = easyocr.Reader(["en"], gpu=True)  # Use GPU if available
    print("EasyOCR initialized successfully")
except Exception as e:
    print(f"EasyOCR initialization failed: {e}")
    traceback.print_exc()
    OCR_READER = None

# OCR confidence threshold
OCR_CONFIDENCE_THRESHOLD = 0.5

# Patterns to extract speed values
SPEED_SIGN_PATTERNS = [
    r"(\d+)",
    r"limit\s*(\d+)",
    r"speed\s*limit\s*(\d+)",
    r"(\d+)\s*km",
    r"(\d+)\s*km/h",
]

# Common speed limits to detect according to aBAJA requirements
COMMON_SPEED_LIMITS = [5, 10, 15, 20, 30, 60]

# CAN message configuration (IDs for different sign types)
CAN_ID_MAP = {
    "Speed Limit 5": 5,
    "Speed Limit 10": 10,
    "Speed Limit 15": 15,
    "Speed Limit 20": 20,
    "Speed Limit 30": 30,
    "Speed Limit 60": 60,
    "Red Light": 1,
    "Green Light": 2,
    "Yellow Light": 3,
}

# Headless mode settings
MAX_FRAMES = 10000  # Maximum frames to process before auto-quitting
AUTO_START_RECORDING = True  # Auto-start recording without waiting for 's' key

# --- END CONFIGURATION ---


def preprocess_image_for_ocr(image):
    """Enhanced preprocessing for better OCR results"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Apply bilateral filter to remove noise while preserving edges
    denoised = cv2.bilateralFilter(gray, 5, 75, 75)

    # Apply contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Try adaptive thresholding
    adaptive_thresh = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )

    # Also try Otsu's thresholding
    _, otsu_thresh = cv2.threshold(
        enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Combine both thresholded images
    combined = cv2.bitwise_or(adaptive_thresh, otsu_thresh)

    # Remove small noise with morphological operations
    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)

    return cleaned


def extract_speed_from_text(text):
    """
    Extract speed value from text using regex patterns with improved validation.

    Args:
        text (str): Text detected by OCR

    Returns:
        int or None: Extracted speed value if found, None otherwise
    """
    # Clean the text first - remove special characters and normalize
    text_clean = re.sub(r"[^\w\s]", "", text.lower().strip())
    print(f"OCR text to process: '{text_clean}'")

    for pattern in SPEED_SIGN_PATTERNS:
        match = re.search(pattern, text_clean)
        if match:
            try:
                speed = int(match.group(1))
                print(f"Pattern '{pattern}' matched: {speed}")

                # Validate that it's a reasonable speed limit
                if speed in COMMON_SPEED_LIMITS:
                    print(f"Valid speed limit detected: {speed}")
                    return speed
                else:
                    print(
                        f"Speed value {speed} not in expected speed limits: {COMMON_SPEED_LIMITS}"
                    )
            except (ValueError, IndexError):
                continue
    return None


def detect_traffic_light_color(cropped_img):
    """
    Detect the color of a traffic light in the cropped image using HSV color filtering.

    Args:
        cropped_img: The cropped region containing the traffic light

    Returns:
        str: "Red", "Yellow", "Green", or "Unknown"
    """
    # Convert to HSV color space
    hsv = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2HSV)

    # Define HSV ranges for traffic light colors
    # Red has two ranges in HSV space
    red_lower1 = np.array([0, 100, 100])
    red_upper1 = np.array([10, 255, 255])
    red_lower2 = np.array([160, 100, 100])
    red_upper2 = np.array([179, 255, 255])

    yellow_lower = np.array([15, 100, 100])
    yellow_upper = np.array([35, 255, 255])

    green_lower = np.array([40, 50, 50])
    green_upper = np.array([90, 255, 255])

    # Create masks for each color
    red_mask = cv2.inRange(hsv, red_lower1, red_upper1) | cv2.inRange(
        hsv, red_lower2, red_upper2
    )
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
    green_mask = cv2.inRange(hsv, green_lower, green_upper)

    # Count pixels for each color
    red_pixels = np.sum(red_mask > 0)
    yellow_pixels = np.sum(yellow_mask > 0)
    green_pixels = np.sum(green_mask > 0)

    # Determine predominant color
    max_val = max(red_pixels, yellow_pixels, green_pixels)

    # Debug information
    print(
        f"Traffic light color pixels: Red={red_pixels}, Yellow={yellow_pixels}, Green={green_pixels}"
    )

    # Return the color with the most pixels
    if max_val < 50:  # Threshold to avoid noise
        return "Unknown"
    elif max_val == red_pixels:
        return "Red"
    elif max_val == yellow_pixels:
        return "Yellow"
    elif max_val == green_pixels:
        return "Green"
    else:
        return "Unknown"


def read_speed_sign_with_ocr(image_roi):
    """
    Improved OCR function for speed sign detection with multiple processing attempts.
    """
    if OCR_READER is None:
        return None, 0, "OCR not initialized"

    height, width = image_roi.shape[:2]
    if height < 60 or width < 60:  # Increased minimum size requirement
        return None, 0, "ROI too small"

    try:
        # Always preprocess the image for better OCR results
        processed_roi = preprocess_image_for_ocr(image_roi)

        # Try OCR on both processed and original images
        results = []

        # First try with processed image
        processed_results = OCR_READER.readtext(processed_roi, detail=1)
        print(f"Processed image OCR found {len(processed_results)} text regions")
        results.extend(processed_results)

        # Also try with original image as backup
        if height < 100:
            scale = 100 / height
            resized_roi = cv2.resize(image_roi, (int(width * scale), 100))
            original_results = OCR_READER.readtext(resized_roi, detail=1)
            print(f"Resized image OCR found {len(original_results)} text regions")
            results.extend(original_results)
        else:
            original_results = OCR_READER.readtext(image_roi, detail=1)
            print(f"Original image OCR found {len(original_results)} text regions")
            results.extend(original_results)

        # Sort results by confidence
        results.sort(key=lambda x: x[2], reverse=True)

        # Print all OCR results for debugging
        for i, (bbox, text, confidence) in enumerate(results):
            print(f"OCR result #{i + 1}: '{text}' (confidence: {confidence:.2f})")

        # Process results in order of confidence
        for bbox, text, confidence in results:
            if confidence >= OCR_CONFIDENCE_THRESHOLD:
                speed = extract_speed_from_text(text)
                if speed:
                    return speed, confidence, text

        # If high-confidence results didn't work, try lower confidence as fallback
        for bbox, text, confidence in results:
            if 0.2 <= confidence < OCR_CONFIDENCE_THRESHOLD:
                speed = extract_speed_from_text(text)
                if speed:
                    print(
                        f"Using lower confidence fallback: {speed} ({confidence:.2f})"
                    )
                    return speed, confidence, text

        return None, 0, "No valid speed detected"

    except Exception as e:
        print(f"OCR Error: {str(e)}")
        traceback.print_exc()  # Print detailed error info
        return None, 0, f"Error: {str(e)}"


def send_can_message(class_name, confidence, ocr_speed=None, ocr_confidence=0):
    """
    Sends the detected object information over the CAN bus using enqueue_cmd.
    """
    # If OCR detected a specific speed, use that for the class name lookup
    if ocr_speed is not None:
        # Updated to match model's format
        specific_class = f"Speed Limit {ocr_speed}"
        obj_id = CAN_ID_MAP.get(specific_class, ocr_speed)
    else:
        obj_id = CAN_ID_MAP.get(class_name, 0xFF)

    conf_scaled = int(confidence * 100)
    ocr_speed_byte = ocr_speed if ocr_speed is not None else 0
    ocr_conf_scaled = int(ocr_confidence * 100)

    data_to_send = [
        obj_id,
        conf_scaled,
        ocr_speed_byte,
        ocr_conf_scaled,
        0x00,
        0x00,
        0x00,
        0x00,
    ]

    # Use enqueue_cmd from can_communication module
    try:
        enqueue_cmd(data_to_send)
        print(f"CAN TX: {class_name}, Conf: {conf_scaled}%, OCR: {ocr_speed_byte}km/h")
    except Exception as e:
        print(f"Error sending CAN message: {e}")
        traceback.print_exc()


def save_debug_images(image, processed, timestamp=None, prefix=""):
    """Save debug images to help troubleshoot detection issues"""
    if not SAVE_DEBUG_IMAGES:
        print("Debug image saving is disabled")
        return

    if timestamp is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")

    try:
        # Ensure directory exists (in case it was deleted after program start)
        os.makedirs(DEBUG_DIR, exist_ok=True)

        original_path = os.path.join(DEBUG_DIR, f"{prefix}roi_{timestamp}.jpg")
        processed_path = os.path.join(DEBUG_DIR, f"{prefix}proc_{timestamp}.jpg")

        result1 = cv2.imwrite(original_path, image)
        result2 = cv2.imwrite(processed_path, processed)

        if result1 and result2:
            print(f"Saved debug images: {original_path} and {processed_path}")
            return True
        else:
            print(f"Failed to save images: imwrite returned {result1}, {result2}")
            return False
    except Exception as e:
        print(f"Error saving debug images: {e}")
        traceback.print_exc()
        return False


def start_video_recording(frame_width, frame_height):
    """Start video recording with detections"""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_path = f"tsld_recording_{timestamp}.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        output_path, fourcc, FPS, (frame_width, frame_height)
    )

    print(f"Started video recording: {output_path}")
    return video_writer


def main():
    # Flag to track if at least one object was detected (for pass/fail criteria)
    at_least_one_detection = False

    # Load the trained YOLOv8 model
    print(f"Loading model: {MODEL_PATH}")
    try:
        model = YOLO(MODEL_PATH)
        print("Model loaded successfully")
        # Print available class names for debugging
        print(f"Model has {len(model.names)} classes: {model.names}")
    except Exception as e:
        print(f"Error loading model: {e}")
        traceback.print_exc()
        return

    # Initialize video capture
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"Error: Could not open video source '{VIDEO_SOURCE}'")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUTION[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION[1])

    # Print video source properties
    actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video source initialized: {actual_width}x{actual_height} @ {actual_fps}fps")

    # Initialize video recording
    video_writer = start_video_recording(int(actual_width), int(actual_height))

    # Variables for frame counting and detection statistics
    frame_count = 0
    detection_count = 0
    detection_stats = {
        "Speed Limit": 0,
        "Red Light": 0,
        "Green Light": 0,
        "Yellow Light": 0,
        "Stop": 0,
    }

    # Flags to manage recording state
    is_recording = AUTO_START_RECORDING
    recording_start_time = time.time() if AUTO_START_RECORDING else None

    print(
        "Traffic Sign/Light Detection System Ready - Headless mode (auto-recording enabled)"
    )
    if is_recording:
        print("*** RECORDING STARTED ***")

    while frame_count < MAX_FRAMES:
        # Read a frame from the camera
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from video source")
            break

        frame_count += 1
        if frame_count % 30 == 0:  # Print status every 30 frames
            print(
                f"Processed {frame_count} frames, {detection_count} detections so far"
            )

        # Create a copy for drawing annotations
        annotated_frame = frame.copy()

        # Status display (even though we're not displaying it, keep for recording)
        if is_recording:
            status_text = f"RECORDING - Detections: {detection_count}"
            status_color = (0, 255, 0)  # Green

            # Calculate elapsed time
            elapsed_time = time.time() - recording_start_time
            elapsed_text = f"Time: {elapsed_time:.1f}s"
            cv2.putText(
                annotated_frame,
                elapsed_text,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_color,
                2,
            )
        else:
            status_text = "READY - Headless Mode"
            status_color = (0, 0, 255)  # Red

        # Display status on frame (for recorded video)
        cv2.putText(
            annotated_frame,
            status_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2,
        )

        # Replace key handling with time delay
        time.sleep(0.001)  # Small delay to prevent CPU hogging

        # Only perform detection if recording is active
        if is_recording:
            # Perform inference on the frame
            results = model(frame, verbose=False)

            for r in results:
                boxes = r.boxes
                for box in boxes:
                    conf = box.conf[0].item()
                    if conf >= CONFIDENCE_THRESHOLD:
                        detection_count += 1
                        at_least_one_detection = True

                        # Get class name and coordinates
                        cls = int(box.cls[0].item())
                        class_name = model.names[cls]
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                        print(
                            f"Detection #{detection_count}: {class_name} ({conf:.2f}) at ({x1},{y1})-({x2},{y2})"
                        )

                        # For speed signs, try to read the number with OCR
                        # Initialize variables
                        ocr_speed = None
                        ocr_confidence = 0
                        ocr_text = ""
                        color = (0, 255, 0)  # Default green for all detections

                        if "Speed Limit" in class_name:
                            color = (255, 0, 0)  # Blue for speed signs
                            # Extract the region of interest (speed sign)
                            try:
                                sign_roi = frame[
                                    max(0, y1) : min(frame.shape[0], y2),
                                    max(0, x1) : min(frame.shape[1], x2),
                                ]

                                roi_height, roi_width = sign_roi.shape[:2]
                                print(f"ROI size: {roi_width}x{roi_height} pixels")

                                if sign_roi.size > 100:  # Minimum size threshold
                                    print(
                                        f"Processing speed sign: {class_name} at coordinates ({x1},{y1})-({x2},{y2})"
                                    )

                                    # Process the ROI for better OCR
                                    processed_roi = preprocess_image_for_ocr(sign_roi)

                                    # Save debug images
                                    timestamp = time.strftime("%Y%m%d_%H%M%S_%f")[:-3]
                                    save_debug_images(
                                        sign_roi, processed_roi, timestamp, "speed_"
                                    )

                                    # Attempt OCR detection
                                    ocr_speed, ocr_confidence, ocr_text = (
                                        read_speed_sign_with_ocr(sign_roi)
                                    )

                                    if ocr_speed is not None:
                                        print(
                                            f"OCR SUCCESS: {ocr_speed} km/h (confidence: {ocr_confidence:.2f})"
                                        )
                                        class_name = f"Speed Limit {ocr_speed}"
                                        detection_stats["Speed Limit"] += 1
                                        # Yellow for successful OCR speed detection
                                        color = (0, 255, 255)
                                    else:
                                        print(
                                            f"OCR failed to detect speed. Detected text: '{ocr_text}'"
                                        )
                                else:
                                    print(
                                        f"ROI too small ({sign_roi.size} pixels), skipping OCR"
                                    )
                            except Exception as e:
                                print(f"Error processing speed sign ROI: {e}")
                                traceback.print_exc()
                        # Use default colors based on class name
                        elif "Red" in class_name:
                            color = (0, 0, 255)
                            detection_stats["Red Light"] += 1
                        elif "Green" in class_name:
                            color = (0, 255, 0)
                            detection_stats["Green Light"] += 1
                        elif "Yellow" in class_name or "Amber" in class_name.lower():
                            color = (0, 255, 255)
                            class_name = "Yellow Light"
                            detection_stats["Yellow Light"] += 1
                        elif "Stop" in class_name:
                            color = (0, 0, 255)  # Red for stop signs
                            detection_stats["Stop"] += 1
                        else:
                            # For all other objects
                            color = (0, 255, 0)  # Default color: green

                        # Draw the detection
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                        label = f"{class_name} {conf:.2f}"
                        cv2.putText(
                            annotated_frame,
                            label,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            color,
                            2,
                        )

                        # Send CAN message for the detection
                        send_can_message(class_name, conf, ocr_speed, ocr_confidence)

        # Write the annotated frame to the video file if recording
        if is_recording and video_writer is not None:
            video_writer.write(annotated_frame)

    # Cleanup
    print("\n=== Traffic Sign/Light Detection Summary ===")
    print(f"Processed {frame_count} frames with {detection_count} total detections")
    print("Detection statistics:")
    for category, count in detection_stats.items():
        print(f"  - {category}: {count}")

    if at_least_one_detection:
        print(
            "\nRESULT: PASS - At least one traffic object was detected and classified correctly"
        )
    else:
        print(
            "\nRESULT: DQ (Disqualified) - No traffic object was detected and classified correctly"
        )

    cap.release()
    if video_writer is not None:
        video_writer.release()
    print("Cleanup complete.")


if __name__ == "__main__":
    main()
