
import pyrealsense2 as rs

# Create a context object to manage devices
context = rs.context()

# Get a list of all connected devices
devices = context.query_devices()

if len(devices) == 0:
    print("No RealSense devices found.")
else:
    print("Connected RealSense devices:")
    for device in devices:
        print(f"Device Name: {device.get_info(rs.camera_info.name)}")
        print(f"Serial Number: {device.get_info(rs.camera_info.serial_number)}")
        print("--------")
