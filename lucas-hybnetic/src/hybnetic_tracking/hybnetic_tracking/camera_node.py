#!/usr/bin/env python3
"""
camera_node.py — ROS2 node that publishes Basler camera frames (Step 2).

What a ROS2 node is:
  A node is a single process that participates in the ROS2 graph.
  It can publish topics, subscribe to topics, offer services, and more.
  Nodes are the building blocks of a ROS2 system.

What this node does:
  - Opens the Basler camera using camera.py (unchanged from Step 1)
  - On every timer tick, grabs a frame and publishes it as a ROS2 message
  - Optionally shows the frame in an OpenCV window (useful for debugging)

Topic published:
  /hybnetic/camera/image_raw  (sensor_msgs/Image)

Parameters (can be set at launch):
  frame_rate  (float, default 30.0)  — frames per second
  show_window (bool,  default True)  — whether to show OpenCV preview
  topic       (str,   default '/hybnetic/camera/image_raw')
"""

import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

from .camera import Camera


class CameraNode(Node):
    """
    A ROS2 node that grabs camera frames and publishes them as Image messages.

    Inheriting from Node gives us all the ROS2 infrastructure:
    publishers, subscribers, timers, parameters, logging.
    """

    def __init__(self):
        # 'camera_node' is the name other nodes will see in the ROS2 graph
        super().__init__('camera_node')

        # ── Parameters ────────────────────────────────────────────────────
        # Parameters let you configure the node from the command line or
        # launch files without changing the code.
        # declare_parameter(name, default_value)
        self.declare_parameter('frame_rate',  30.0)
        self.declare_parameter('show_window', True)
        self.declare_parameter('topic', '/hybnetic/camera/image_raw')

        frame_rate  = self.get_parameter('frame_rate').value
        show_window = self.get_parameter('show_window').value
        topic       = self.get_parameter('topic').value
        self._show_window = show_window

        # ── Publisher ──────────────────────────────────────────────────────
        # create_publisher(message_type, topic_name, queue_size)
        # queue_size=1: only keep the latest frame if a subscriber is slow
        self._pub = self.create_publisher(Image, topic, 1)
        self.get_logger().info(f'Publishing on: {topic}')

        # ── Camera ────────────────────────────────────────────────────────
        # Same camera.py from Step 1 — completely unchanged
        self._camera = Camera(frame_rate=frame_rate)
        self._camera.open()

        # ── Timer ─────────────────────────────────────────────────────────
        # create_timer(period_seconds, callback)
        # ROS2 calls _timer_cb at the given rate, in the spin thread
        period = 1.0 / frame_rate
        self.create_timer(period, self._timer_cb)
        self.get_logger().info(f'Camera node started at {frame_rate} fps.')

    def _timer_cb(self):
        """Called at frame_rate Hz by the ROS2 executor."""
        frame = self._camera.grab_frame()
        if frame is None:
            self.get_logger().warn('No frame received from camera.', throttle_duration_sec=2.0)
            return

        # ── Build the Image message ────────────────────────────────────────
        # sensor_msgs/Image is the standard ROS2 message for raw camera data.
        # We build it manually from the numpy array — no extra library needed.
        msg = Image()

        # header: timestamp + coordinate frame name
        # stamp lets subscribers know exactly when this frame was captured
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera'

        # frame.shape for a mono image is (height, width)
        msg.height, msg.width = frame.shape

        # encoding tells subscribers how to interpret the bytes
        # 'mono8' = one byte per pixel, values 0 (black) to 255 (white)
        msg.encoding = 'mono8'
        msg.is_bigendian = False

        # step = number of bytes in one row = width * bytes_per_pixel
        # For mono8: 1 byte per pixel, so step = width
        msg.step = msg.width

        # data = the raw pixel bytes, row by row
        msg.data = frame.tobytes()

        self._pub.publish(msg)

        # ── Optional preview window ────────────────────────────────────────
        if self._show_window:
            cv2.imshow('HybNetic Camera', frame)
            # waitKey(1): pump the OpenCV event loop (required to show the window)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.get_logger().info('Q pressed — shutting down.')
                rclpy.shutdown()

    def destroy_node(self):
        """Called automatically when the node shuts down."""
        self._camera.close()
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    try:
        # spin() hands control to the ROS2 executor.
        # It blocks here and calls our timer callback at the right rate.
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
