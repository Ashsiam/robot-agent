import random

def move_forward(speed, duration):
    print(f"   [ROBOT] moving forward at speed {speed} for {duration} seconds")
    return "moved forward"

def turn_left(angle):
    print(f"   [ROBOT] turning left {angle} degrees")
    return "turned left"

def stop():
    print("   [ROBOT] stopped")
    return "stopped"

def get_distance():
    d = round(random.uniform(10, 200), 1)
    print(f"   [ROBOT] distance sensor reads {d} cm")
    return d