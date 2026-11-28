
import os
import cv2
import numpy as np
import pandas as pd

# ----------------------------------
# 1. Settings
# ----------------------------------

INPUT_CSV = "outputs/player_identity/identified_player_positions.csv"
VIDEO_PATH = "data/videos/padel.mp4"

OUTPUT_DIR = "outputs/top_down"

os.makedirs(OUTPUT_DIR, exist_ok=True)

COURT_LENGTH = 20
COURT_WIDTH = 10

CANVAS_WIDTH = 1000
CANVAS_HEIGHT = 500

FPS = 30

# Player colours (BGR)
PLAYER_COLORS = {
    1: (180, 70, 20),       # Player 1 - Blue
    2: (30, 30, 230),       # Player 2 - Red
    3: (245, 245, 245),     # Player 3 - White
    4: (130, 130, 130)      # Player 4 - Grey
}

# ----------------------------------
# 2. Load Data
# ----------------------------------

df = pd.read_csv(INPUT_CSV)

if df.empty:
    raise ValueError("No player position data found.")

print("Position records:", len(df))
print("Players:", sorted(df["actual_player"].unique()))

# ----------------------------------
# 3. Get Original Video Dimensions
# ----------------------------------

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError("Could not open video.")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

cap.release()

# ----------------------------------
# 4. Define Court Transformation
# ----------------------------------

source_corners = np.array([
    [605, 243],
    [1410, 243],
    [1845, 1065],
    [75, 1065]
], dtype=np.float32)

# Scale corners to actual video dimensions
source_corners[:, 0] *= width / 1920
source_corners[:, 1] *= height / 1080

destination_corners = np.array([
    [0, 0],
    [CANVAS_WIDTH - 1, 0],
    [CANVAS_WIDTH - 1, CANVAS_HEIGHT - 1],
    [0, CANVAS_HEIGHT - 1]
], dtype=np.float32)

homography = cv2.getPerspectiveTransform(
    source_corners,
    destination_corners
)

# ----------------------------------
# 5. Transform Player Positions
# ----------------------------------

positions = df[
    ["x", "y"]
].to_numpy(dtype=np.float32).reshape(-1, 1, 2)

transformed = cv2.perspectiveTransform(
    positions,
    homography
)

df["top_x"] = transformed[:, 0, 0]
df["top_y"] = transformed[:, 0, 1]

# ----------------------------------
# 6. Create Top-Down Court
# ----------------------------------

court = np.zeros(
    (CANVAS_HEIGHT, CANVAS_WIDTH, 3),
    dtype=np.uint8
)

court[:] = (45, 105, 65)

# Outer court boundary
cv2.rectangle(
    court,
    (0, 0),
    (CANVAS_WIDTH - 1, CANVAS_HEIGHT - 1),
    (255, 255, 255),
    3
)

# Net at the middle
net_x = CANVAS_WIDTH // 2

cv2.line(
    court,
    (net_x, 0),
    (net_x, CANVAS_HEIGHT),
    (255, 255, 255),
    3
)

# Service lines
service_left = int(CANVAS_WIDTH * 3.05 / COURT_LENGTH)
service_right = int(CANVAS_WIDTH * 16.95 / COURT_LENGTH)

cv2.line(
    court,
    (service_left, 0),
    (service_left, CANVAS_HEIGHT),
    (255, 255, 255),
    2
)

cv2.line(
    court,
    (service_right, 0),
    (service_right, CANVAS_HEIGHT),
    (255, 255, 255),
    2
)

# Centre service lines
cv2.line(
    court,
    (service_left, CANVAS_HEIGHT // 2),
    (service_right, CANVAS_HEIGHT // 2),
    (255, 255, 255),
    2
)

# ----------------------------------
# 7. Draw Player Trajectories
# ----------------------------------

for player_id in sorted(df["actual_player"].unique()):

    player_data = df[
        df["actual_player"] == player_id
    ].sort_values("frame")

    color = PLAYER_COLORS.get(
        int(player_id),
        (255, 255, 255)
    )

    points = player_data[
        ["top_x", "top_y"]
    ].to_numpy(dtype=np.float32)

    frames = player_data["frame"].to_numpy()

    # Keep positions inside court
    valid = (
        (points[:, 0] >= 0)
        & (points[:, 0] < CANVAS_WIDTH)
        & (points[:, 1] >= 0)
        & (points[:, 1] < CANVAS_HEIGHT)
    )

    points = points[valid].astype(np.int32)
    frames = frames[valid]

    if len(points) == 0:
        continue

    # Break trajectories across long tracking gaps
    segments = []
    current_segment = [points[0]]

    for i in range(1, len(points)):

        if frames[i] - frames[i - 1] <= FPS:
            current_segment.append(points[i])

        else:
            segments.append(current_segment)
            current_segment = [points[i]]

    segments.append(current_segment)

    for segment in segments:

        if len(segment) >= 2:
            cv2.polylines(
                court,
                [np.array(segment, dtype=np.int32)],
                False,
                color,
                4
            )

    # Starting position
    start_point = tuple(points[0])

    cv2.circle(
        court,
        start_point,
        9,
        color,
        -1
    )

    cv2.circle(
        court,
        start_point,
        11,
        (0, 0, 0),
        2
    )

    # Latest recorded position
    end_point = tuple(points[-1])

    cv2.circle(
        court,
        end_point,
        10,
        (0, 255, 255),
        -1
    )

    cv2.putText(
        court,
        f"P{int(player_id)}",
        (start_point[0] + 10, start_point[1] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

# ----------------------------------
# 8. Add Title and Legend
# ----------------------------------

cv2.putText(
    court,
    "PADEL PLAYER MOVEMENT - TOP VIEW",
    (15, CANVAS_HEIGHT - 15),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (255, 255, 255),
    2
)

# ----------------------------------
# 9. Save Visualization
# ----------------------------------

output_path = os.path.join(
    OUTPUT_DIR,
    "top_down_visualization.jpg"
)

cv2.imwrite(output_path, court)

print("\nTOP-DOWN VISUALIZATION COMPLETED")
print("--------------------------------")
print("Players visualized:", len(df["actual_player"].unique()))
print("Output saved:", output_path)
