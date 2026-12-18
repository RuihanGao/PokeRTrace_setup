import argparse
import pyrealsense2 as rs
import numpy as np
import cv2
import os
import sys

parser = argparse.ArgumentParser(description="Capture checkerboard images from a RealSense camera.")
parser.add_argument("--serial", default="", type=str, help="Serial number of the camera to use (required if more than one device is connected).")
args = parser.parse_args()

# Create a pipeline to configure, start, and stop the camera
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

# Create a context object to manage devices
context = rs.context()

# Get a list of all connected devices
devices = context.query_devices()

if len(devices) == 0:
    print("No RealSense devices found.")
    sys.exit(1)

print("Connected RealSense devices:")
for d in devices:
    print(f"  {d.get_info(rs.camera_info.name)} — serial {d.get_info(rs.camera_info.serial_number)}")

if args.serial:
    matches = [d for d in devices if d.get_info(rs.camera_info.serial_number) == args.serial]
    if not matches:
        print(f"No connected device matches serial '{args.serial}'.")
        sys.exit(1)
    device = matches[0]
elif len(devices) == 1:
    device = devices[0]
else:
    print("Multiple devices connected — pass --serial <serial_number> to pick one.")
    sys.exit(1)

serial_no = device.get_info(rs.camera_info.serial_number)
print(f"Using device: {device.get_info(rs.camera_info.name)} — serial {serial_no}")
print("--------")

config.enable_device(serial_no)

# Start streaming
pipeline.start(config)

# Create a directory to save captured images
output_dir = f"../data/checkerboard_images/{serial_no}"
os.makedirs(output_dir, exist_ok=True)

print("Press 's' to save an image. Press 'q' to quit.")

try:
    image_count = 0
    while True:
        # Wait for a coherent frame
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        # Convert image to numpy array
        color_image = np.asanyarray(color_frame.get_data())

        # Display the image
        cv2.imshow('Checkerboard Capture', color_image)

        # Wait for a key press
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):  # Save the image if 's' is pressed
            image_path = os.path.join(output_dir, f"image_{image_count:03d}.png")
            cv2.imwrite(image_path, color_image)
            print(f"Saved: {image_path}")
            image_count += 1
        elif key == ord('q'):  # Exit the loop if 'q' is pressed
            print("Exiting...")
            break

finally:
    # Stop streaming
    pipeline.stop()
    cv2.destroyAllWindows()
