#!/usr/bin/env python3
"""
TLV493D reader — parses the Infineon example sketch serial output.

Usage: python3 tlv493d_test.py [port]   (default: /dev/ttyACM0)
"""
import sys
import re
import time
import math
import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else '/dev/ttyACM1'

# Matches: "X = 1.23 mT; Y = -4.56 mT; Z = 7.89 mT"
PATTERN = re.compile(r'X\s*=\s*([+-]?\d+\.?\d*)\s*mT.*Y\s*=\s*([+-]?\d+\.?\d*)\s*mT.*Z\s*=\s*([+-]?\d+\.?\d*)\s*mT')

ser = serial.Serial(PORT, 9600, timeout=2.0)
time.sleep(2.0)
ser.reset_input_buffer()

print(f"TLV493D on {PORT} — Ctrl-C to stop\n")
print(f"{'Bx':>10}  {'By':>10}  {'Bz':>10}  {'|B|':>10}")
print("-" * 46)

while True:
    line = ser.readline().decode('ascii', errors='ignore').strip()
    m = PATTERN.search(line)
    if not m:
        continue
    bx, by, bz = float(m.group(1)), float(m.group(2)), float(m.group(3))
    mag = math.sqrt(bx**2 + by**2 + bz**2)
    print(f"{bx:+10.3f}  {by:+10.3f}  {bz:+10.3f}  {mag:10.3f}  mT")
