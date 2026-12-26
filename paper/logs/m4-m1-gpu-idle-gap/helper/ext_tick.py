"""A process that only sleeps: 20 microseconds at a time, until it is stopped. Wakes a performance core each time."""
import time

while True:
    time.sleep(20e-6)
