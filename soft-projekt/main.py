# Runs ON the Raspberry Pi Pico 2 (save it as main.py on the Pico).
# Receives numbers from the laptop over USB serial and keeps the highest one.
import sys


def run():
    readline = sys.stdin.readline

    # wait for the start marker sent by the laptop
    while readline().strip() != "START":
        pass

    best = None
    count = 0
    bad = 0
    while True:
        line = readline().strip()
        if line == "END":
            break
        try:
            v = int(line)
        except ValueError:
            bad += 1
            continue
        count += 1
        if best is None or v > best:
            best = v

    print("RESULT", best, count, bad)


run()
