# Simple simulated world: one wall ahead. Turning reveals a new wall.
SECONDS_TO_CM = 50   # cm travelled per second at speed 1.0

distance_to_wall = 150.0

def move_forward(speed, duration):
    global distance_to_wall
    distance_to_wall = max(0.0, distance_to_wall - speed * duration * SECONDS_TO_CM)
    print(f"   [ROBOT] moving forward at speed {speed} for {duration} seconds")
    return "moved forward"

def rotate(angle):
    global distance_to_wall
    side = "left" if angle > 0 else "right"
    distance_to_wall = 150.0
    print(f"   [ROBOT] turning {side} {abs(angle)} degrees")
    return f"turned {side}"

def stop():
    print("   [ROBOT] stopped")
    return "stopped"

def get_distance():
    d = round(distance_to_wall, 1)
    print(f"   [ROBOT] distance sensor reads {d} cm")
    return d

def capture_image():
    return f"Simulated camera: a wall about {round(distance_to_wall)} cm ahead."