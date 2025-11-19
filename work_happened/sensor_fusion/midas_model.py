# Import dependencies
import os

import cv2
import numpy as np
import torch

# Set environment variables to prevent conflicts
os.environ["QT_QPA_PLATFORM"] = "xcb"  # For Linux display issues
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

# Check if CUDA is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

try:
    # Download the MiDaS model
    print("Loading MiDaS model...")
    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
    midas.to(device)
    midas.eval()

    # Download transforms
    print("Loading transforms...")
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    transform = transforms.small_transform

    print("Model loaded successfully!")

except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

# Hook into OpenCV
print("Opening camera...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera")
    exit(1)

# Set camera properties to reduce load
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

print("Starting depth estimation. Press 'q' to quit.")

frame_count = 0
try:
    while cap.isOpened():
        # Read frame from video capture device
        ret, frame = cap.read()

        if not ret:
            print("Failed to read frame")
            break

        frame_count += 1

        # Transform input for MiDaS
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Apply transforms and send to GPU
        image_batch = transform(image).to(device)

        # Make prediction
        with torch.no_grad():
            prediction = midas(image_batch)

            # Resize the output
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=image.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

            # Convert to numpy (move from GPU to CPU first)
            output = prediction.cpu().numpy()

        # Normalize depth map for better visualization
        output_normalized = cv2.normalize(
            output, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )
        depth_colored = cv2.applyColorMap(output_normalized, cv2.COLORMAP_PLASMA)

        # Resize for display
        display_frame = cv2.resize(frame, (640, 480))
        display_depth = cv2.resize(depth_colored, (640, 480))

        # Create side-by-side display using OpenCV only
        combined = np.hstack((display_frame, display_depth))

        # Add text overlay
        cv2.putText(
            combined,
            f"Frame: {frame_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            combined,
            "Original",
            (10, display_frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            combined,
            "Depth Map",
            (650, display_frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        # Display the result
        cv2.imshow("MiDaS Depth Estimation", combined)

        # Break loop on 'q' key press
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):  # Save current frame
            cv2.imwrite(f"depth_frame_{frame_count}.png", combined)
            print(f"Saved frame {frame_count}")

except KeyboardInterrupt:
    print("\nStopped by user")

except Exception as e:
    print(f"Error during processing: {e}")
    import traceback

    traceback.print_exc()

finally:
    # Clean up
    print("Cleaning up...")
    if "cap" in locals():
        cap.release()
    cv2.destroyAllWindows()

    # Clear GPU memory
    if torch.cuda.is_available():
        print(f"GPU Memory used: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
        torch.cuda.empty_cache()
        print("GPU cache cleared")

    print("Cleanup complete")
