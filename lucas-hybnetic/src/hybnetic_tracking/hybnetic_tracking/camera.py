"""
camera.py — Basler GigE camera interface.

This module has one job: talk to the camera hardware and hand back frames
as numpy arrays. It knows nothing about ROS2, display, or processing.
Keeping it separate means we can test the camera alone and swap it out
later without touching any other code.

The Basler SDK is called "Pylon". The Python bindings are called "pypylon".
Key concepts:
  - TlFactory  : the "Transport Layer Factory" — finds cameras on the network
  - InstantCamera : represents one physical camera
  - GrabResult : a single captured frame + metadata
"""

import numpy as np
import pypylon.pylon as pylon


class Camera:
    """
    Wraps a single Basler GigE camera.

    Typical use:
        cam = Camera()
        cam.open()
        frame = cam.grab_frame()   # numpy array, shape (H, W), dtype uint8
        cam.close()

    Or as a context manager:
        with Camera() as cam:
            frame = cam.grab_frame()
    """

    def __init__(self, frame_rate: float = 30.0):
        """
        frame_rate: how many frames per second to request from the camera.
                    The acA1000-100gm supports up to 100 fps.
        """
        self._frame_rate = frame_rate
        self._camera = None      # will be a pylon.InstantCamera once open()

    def open(self):
        """
        Find the first available Basler camera on the network and connect to it.
        Raises RuntimeError if no camera is found.
        """
        # TlFactory scans all transport layers (GigE, USB3, etc.) for devices
        factory = pylon.TlFactory.GetInstance()
        devices = factory.EnumerateDevices()

        if len(devices) == 0:
            raise RuntimeError(
                "No Basler camera found. Check the Ethernet connection and IP config.")

        # CreateFirstDevice() picks the first camera it finds
        self._camera = pylon.InstantCamera(factory.CreateFirstDevice())
        self._camera.Open()

        # Configure frame rate.
        # Older Basler GigE cameras (acA series) use the "Abs" suffix variant.
        self._camera.AcquisitionFrameRateEnable.Value = True
        self._camera.AcquisitionFrameRateAbs.Value = float(self._frame_rate)

        # GigE packet size — must not exceed the network interface MTU.
        # Our interface has MTU=9000 (jumbo frames), so 8192 is safe.
        # Larger packets = fewer packets per frame = less CPU overhead.
        try:
            self._camera.GevSCPSPacketSize.Value = 8192
        except Exception as e:
            print(f"[Camera] Could not set packet size: {e}")

        # Inter-packet delay (camera-side, in clock ticks).
        # A small delay gives the NIC time to process each packet
        # and prevents receive buffer overflows on the host.
        try:
            self._camera.GevSCPD.Value = 1000
        except Exception as e:
            print(f"[Camera] Could not set inter-packet delay: {e}")

        # Start continuous grabbing — camera streams frames into an internal buffer
        # LatestImageOnly: if we're slow to read, just keep the newest frame
        self._camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

        model = self._camera.GetDeviceInfo().GetModelName()
        print(f"[Camera] Connected to {model} @ {self._frame_rate} fps")

    def grab_frame(self, timeout_ms: int = 2000) -> np.ndarray | None:
        """
        Retrieve the latest frame from the camera buffer.

        Returns a numpy array of shape (height, width) with dtype uint8,
        or None if the grab timed out or failed.

        The values are pixel intensities: 0 = black, 255 = white.
        """
        if not self._camera or not self._camera.IsGrabbing():
            return None

        # RetrieveResult blocks until a frame arrives or timeout_ms elapses
        result = self._camera.RetrieveResult(timeout_ms, pylon.TimeoutHandling_Return)

        if not result or not result.GrabSucceeded():
            print(f"[Camera] Grab failed: {result.ErrorDescription if result else 'no result'}")
            return None

        # .Array gives us the raw pixel data as a numpy array — no copy needed
        frame = result.Array.copy()   # copy before releasing the buffer
        result.Release()              # give the buffer back to the camera
        return frame

    def close(self):
        """Stop grabbing and disconnect from the camera."""
        if self._camera:
            if self._camera.IsGrabbing():
                self._camera.StopGrabbing()
            self._camera.Close()
            self._camera = None
            print("[Camera] Disconnected.")

    # ── Context manager support (allows "with Camera() as cam:") ────────────
    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()
