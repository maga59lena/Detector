# Runs ON THE LAPTOP. Streams the numbers from a big .log file to the Pico.
# Usage:  python send_log.py 15-04-2026-cs137-time-all.log [COM5]
import sys
import time

import serial                      # pip install pyserial
from serial.tools import list_ports

CHUNK_LINES = 2000


def find_pico_port():
    for p in list_ports.comports():
        if p.vid == 0x2E8A:        # Raspberry Pi vendor ID
            return p.device
    return None


def parse_value(line):
    line = line.strip()
    if not line.startswith(b"p:"):
        return None
    try:
        return int(line[2:].strip())
    except ValueError:
        return None


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python send_log.py FILE.log [PORT]")
    path = sys.argv[1]
    port = sys.argv[2] if len(sys.argv) > 2 else find_pico_port()
    if not port:
        sys.exit("Pico not found. Pass the port, e.g. COM5")

    print("Using port", port)
    ser = serial.Serial(port, 115200, timeout=5, write_timeout=60)
    time.sleep(0.5)
    ser.reset_input_buffer()
    ser.write(b"START\n")

    local_max = None
    sent = 0
    skipped = 0
    total = sum(1 for _ in open(path, "rb"))
    buf = []
    t0 = time.time()

    def flush():
        if buf:
            ser.write(("\n".join(buf) + "\n").encode())
            buf.clear()

    with open(path, "rb") as f:
        for i, line in enumerate(f, 1):
            v = parse_value(line)
            if v is None:
                skipped += 1
                continue
            if local_max is None or v > local_max:
                local_max = v
            buf.append(str(v))
            sent += 1
            if len(buf) >= CHUNK_LINES:
                flush()
            if i % 200000 == 0:
                print("  %d%%" % (100 * i // total), end="\r", flush=True)
    flush()
    ser.write(b"END\n")
    ser.flush()

    print("Sent %d values (%d lines skipped) in %.0f s. Waiting for Pico..."
          % (sent, skipped, time.time() - t0))

    deadline = time.time() + 120
    while time.time() < deadline:
        resp = ser.readline().decode(errors="ignore").strip()
        if resp.startswith("RESULT"):
            _, best, count, bad = resp.split()
            print("Pico says: highest = %s  (values received: %s, bad: %s)" % (best, count, bad))
            print("Laptop check: highest = %s" % local_max)
            print("MATCH" if int(best) == local_max else "MISMATCH!")
            return
    print("No answer from the Pico. Is main.py on the Pico and VS Code's vREPL closed?")


main()
