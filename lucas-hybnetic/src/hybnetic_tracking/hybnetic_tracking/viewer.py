"""
viewer.py — Live camera viewer (Step 1, no ROS2).

Opens the Basler camera and shows a continuous live feed in an OpenCV window.
Press Q to quit.

OpenCV (cv2) is used purely for display here:
  cv2.imshow()  : open a window and draw a frame
  cv2.waitKey() : process window events and read keyboard input
                  must be called regularly or the window freezes
"""

import cv2
from .camera import Camera


def main():
    print("Starting live viewer — press Q in the window to quit.")

    with Camera(frame_rate=30.0) as cam:
        while True:
            frame = cam.grab_frame()

            if frame is None:
                print("[Viewer] No frame received, retrying…")
                continue

            # frame is a 2D numpy array (height x width, uint8)
            # imshow can display it directly — greyscale single-channel is fine
            cv2.imshow("HybNetic Camera", frame)

            # waitKey(1) = wait 1ms for a keypress, then continue
            # This also pumps the OpenCV window event loop (essential)
            # 0xFF mask handles systems where waitKey returns a 32-bit value
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    cv2.destroyAllWindows()
    print("Viewer closed.")


if __name__ == '__main__':
    main()
