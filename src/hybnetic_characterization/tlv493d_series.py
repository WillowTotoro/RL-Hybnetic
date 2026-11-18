#!/usr/bin/env python3
"""
TLV493D field measurement series recorder.

Streams live Bx,By,Bz readings to the terminal. Press ENTER to record
5 samples at the current sensor position (append to CSV), reposition
the sensor, press ENTER again, etc. Ctrl-C to stop.

Usage: python3 tlv493d_series.py [port] [out_csv]
  port    default: /dev/ttyACM0
  out_csv default: field_series.csv
"""
import sys
import os
import time
import csv
import select
import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else '/dev/ttyACM0'
OUT_FILE = sys.argv[2] if len(sys.argv) > 2 else 'field_series_coil_randomtest_56.csv'
BAUD = 115200
SAMPLES_PER_SERIES = 10

FILE_EXISTS = os.path.exists(OUT_FILE) and os.path.getsize(OUT_FILE) > 0

ser = serial.Serial(PORT, BAUD, timeout=1.0)
time.sleep(2.0)
ser.reset_input_buffer()


def read_sample():
    while True:
        line = ser.readline().decode('ascii', errors='ignore').strip()
        parts = line.split(',')
        if len(parts) != 3:
            continue
        try:
            return tuple(float(p) for p in parts)
        except ValueError:
            continue


def last_series_idx(path):
    last = 0
    with open(path, newline='') as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if row:
                last = max(last, int(row[0]))
    return last


print(f"TLV493D field series recorder on {PORT} -> {OUT_FILE}")
print(f"Press ENTER to record {SAMPLES_PER_SERIES} samples, Ctrl-C to quit.\n")

series_idx = last_series_idx(OUT_FILE) if FILE_EXISTS else 0
if FILE_EXISTS:
    print(f"{OUT_FILE} already has {series_idx} series, appending from series {series_idx + 1}.\n")

with open(OUT_FILE, 'a' if FILE_EXISTS else 'w', newline='') as f:
    writer = csv.writer(f)
    if not FILE_EXISTS:
        writer.writerow(['series', 'sample', 'bx_mT', 'by_mT', 'bz_mT'])

    try:
        while True:
            bx, by, bz = read_sample()
            print(f"\r  Bx={bx:+7.3f}  By={by:+7.3f}  Bz={bz:+7.3f} mT   [ENTER to record]  ",
                  end='', flush=True)

            ready, _, _ = select.select([sys.stdin], [], [], 0)
            if ready:
                sys.stdin.readline()
                series_idx += 1
                print(f"\n--- Recording series {series_idx} ---")
                for i in range(SAMPLES_PER_SERIES):
                    bx, by, bz = read_sample()
                    writer.writerow([series_idx, i + 1, bx, by, bz])
                    f.flush()
                    print(f"  [{i+1}/{SAMPLES_PER_SERIES}] Bx={bx:+7.3f}  By={by:+7.3f}  Bz={bz:+7.3f} mT")
                print(f"--- Series {series_idx} done. Reposition sensor, then press ENTER for next series ---\n")
    except KeyboardInterrupt:
        print(f"\n\nStopped. {series_idx} series saved to {OUT_FILE}")
