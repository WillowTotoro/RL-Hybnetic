#!/usr/bin/env python3
"""
TLV493D live monitor — reads CSV from Arduino serial bridge.

Usage: python3 sensor_monitor.py [port]   (default: /dev/ttyACM0)
       Keys: r = start/stop CSV log   q = quit
"""
import sys
import csv
import time
import math
import signal
import datetime
import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else '/dev/ttyACM0'
BAUD = 115200


def main():
    ser = serial.Serial(PORT, BAUD, timeout=2.0)
    time.sleep(2.0)
    ser.reset_input_buffer()

    print(f'TLV493D on {PORT} — keys: r=log  q=quit\n')
    print(f"{'Bx':>10}  {'By':>10}  {'Bz':>10}  {'|B|':>10}")
    print('-' * 46)

    log_file = None
    writer   = None
    running  = True

    def _stop(*_):
        nonlocal running
        running = False
    signal.signal(signal.SIGTERM, _stop)

    try:
        import tty, termios, select
        fd  = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)

        def getkey():
            return sys.stdin.read(1) if sys.stdin in select.select([sys.stdin], [], [], 0)[0] else None
    except Exception:
        def getkey():
            return None

    try:
        while running:
            line = ser.readline().decode('ascii', errors='ignore').strip()
            parts = line.split(',')
            if len(parts) != 3:
                continue
            try:
                bx, by, bz = float(parts[0]), float(parts[1]), float(parts[2])
            except ValueError:
                continue

            mag = math.sqrt(bx**2 + by**2 + bz**2)
            print(f'{bx:+10.3f}  {by:+10.3f}  {bz:+10.3f}  {mag:10.3f}  mT')

            if writer:
                now = datetime.datetime.now(datetime.timezone.utc)
                writer.writerow([now.isoformat(timespec='milliseconds'),
                                  f'{bx:.4f}', f'{by:.4f}', f'{bz:.4f}'])

            key = getkey()
            if key == 'q':
                break
            elif key == 'r':
                if writer is None:
                    fname = datetime.datetime.now().strftime('tlv493d_%Y%m%d_%H%M%S.csv')
                    log_file = open(fname, 'w', newline='')
                    writer = csv.writer(log_file)
                    writer.writerow(['time_iso', 'Bx_mT', 'By_mT', 'Bz_mT'])
                    print(f'▶ logging to {fname}')
                else:
                    log_file.close(); log_file = None; writer = None
                    print('⏹ logging stopped')

    except KeyboardInterrupt:
        pass
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except Exception:
            pass
        if log_file:
            log_file.close()
        ser.close()
        print('\nbye')


if __name__ == '__main__':
    main()
