"""
TLV493D teslameter interface — reads via Arduino serial bridge.

The Arduino runs tlv493d_arduino/tlv493d_arduino.ino, which streams
calibrated Bx,By,Bz values as CSV at 115200 baud.

Units: mT throughout.
"""

import time
import serial

PORT     = '/dev/ttyACM0'
BAUD     = 115200
TIMEOUT  = 0.5    # seconds per readline — short so failures are caught quickly


class Sensor:
    def __init__(self, port: str = PORT):
        self._port = port
        self._ser: serial.Serial | None = None

    def open(self):
        self._ser = serial.Serial(self._port, BAUD, timeout=TIMEOUT)
        time.sleep(2.0)          # wait for Arduino reset after serial open
        self._ser.reset_input_buffer()

    def close(self):
        if self._ser:
            self._ser.close()
            self._ser = None

    def is_open(self) -> bool:
        return self._ser is not None and self._ser.is_open

    def read_one(self) -> tuple[float, float, float] | None:
        """Read one CSV line from Arduino. Returns (Bx, By, Bz) in mT, or None on failure."""
        if not self.is_open():
            return None
        try:
            line = self._ser.readline().decode('ascii', errors='ignore').strip()
        except serial.SerialException:
            return None
        parts = line.split(',')
        if len(parts) != 3:
            return None
        try:
            return float(parts[0]), float(parts[1]), float(parts[2])
        except ValueError:
            return None

    def read_one_reliable(self, max_retries: int = 10) -> tuple[float, float, float]:
        """Flush stale buffer, then retry until a valid line arrives.

        After 5 failed attempts the port is closed and reopened — this recovers
        from Arduino resets caused by coil EMI.  With TIMEOUT=0.5s the total
        worst-case wait is 10 × 0.5 s = 5 s (down from 40 s with the old defaults).
        """
        if self._ser:
            self._ser.reset_input_buffer()
            self._ser.readline()   # discard potentially partial first line
        for attempt in range(max_retries):
            if attempt == 5:       # reconnect mid-retry on repeated failure
                try:
                    self.close()
                    time.sleep(0.3)
                    self.open()
                    self._ser.reset_input_buffer()
                    self._ser.readline()
                except Exception:
                    pass
            result = self.read_one()
            if result is not None:
                return result
        raise RuntimeError(f'TLV493D: no valid reading after {max_retries} attempts')

    def read_one_fresh(self) -> tuple[float, float, float] | None:
        """Flush stale buffer, then wait for the next complete line from the Arduino.

        Use this during continuous sampling where time synchronisation matters.
        Discarding old buffered readings ensures the returned value was sampled
        as close as possible to the moment of the call (within one Arduino cycle,
        ~100 ms at 10 Hz).  Record the motor angle immediately after this returns.
        """
        if not self.is_open():
            return None
        try:
            self._ser.reset_input_buffer()
        except serial.SerialException:
            return None
        return self.read_one()

    def read_averaged(self, n: int) -> tuple[float, float, float] | None:
        """Take n successive readings and return their mean."""
        readings = []
        for _ in range(n):
            r = self.read_one()
            if r is None:
                return None
            readings.append(r)
        return (
            sum(r[0] for r in readings) / n,
            sum(r[1] for r in readings) / n,
            sum(r[2] for r in readings) / n,
        )

    def reconnect(self):
        """Close and reopen the serial port, resetting the Arduino and TLV493D."""
        self.close()
        time.sleep(0.3)
        self.open()

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()
