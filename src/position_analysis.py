
import os
import cv2
import numpy as np
import pandas as pd

# ----------------------------------
# 1. File Paths
# ----------------------------------

VIDEO_PATH = "data/videos/padel.mp4"

CSV_PATH = "outputs/player_identity/identified_player_positions.csv"

OUTPUT_DIR = "outputs/position_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------------
# 2. Load Player Position Data
# ----------------------------------

df = pd.read_csv(CSV_PATH)

if df.empty:
    print("Error: No player positions found.")
    exit()

print("Position records:", len(df))
print("Player IDs:", sorted(df["actual_player"].unique()))

# ----------------------------------
# 3. Open Video
# ----------------------------------

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

cap.set(cv2.CAP_PROP_POS_MSEC, 30 * 1000)

ret, background = cap.read()
cap.release()

if not ret:
    print("Error: Could not read video frame.")
    exit()

# ----------------------------------
# 4. Court Polygon
# ----------------------------------

court_polygon = np.array([
    [605, 243],
    [1410, 243],
    [1845, 1065],
    [75, 1065]
], dtype=np.int32)

polygon = court_polygon.copy()

polygon[:, 0] = (
    polygon[:, 0].astype(np.float32)
    * width / 1920
).astype(np.int32)

polygon[:, 1] = (
    polygon[:, 1].astype(np.float32)
    * height / 1080
).astype(np.int32)

# ----------------------------------
# 5. Player Trajectories
# ----------------------------------

trajectory_image = background.copy()

cv2.polylines(
    trajectory_image,
    [polygon],
    isClosed=True,
    color=(0, 255, 255),
    thickness=2
)

player_ids = sorted(df["actual_player"].unique())

for player_id in player_ids:

    player_data = df[
        df["actual_player"] == player_id
    ].sort_values("frame")

    points = player_data[
        ["x", "y"]
    ].to_numpy(dtype=np.int32)

    if len(points) < 2:
        continue

    color = (
        int((player_id * 70) % 255),
        int((player_id * 130) % 255),
        int((player_id * 200) % 255)
    )

    cv2.polylines(
        trajectory_image,
        [points],
        isClosed=False,
        color=color,
        thickness=3
    )

    start_x, start_y = points[0]

    cv2.circle(
        trajectory_image,
        (start_x, start_y),
        8,
        (0, 255, 0),
        -1
    )

    cv2.putText(
        trajectory_image,
        f"Player {player_id}",
        (start_x + 10, start_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

trajectory_path = os.path.join(
    OUTPUT_DIR, "player_trajectories.jpg"
)

cv2.imwrite(trajectory_path, trajectory_image)

print("Trajectory image saved:", trajectory_path)

# ----------------------------------
# 6. Create Player Heatmap
# ----------------------------------

heatmap = np.zeros(
    (height, width),
    dtype=np.float32
)

for _, row in df.iterrows():

    x = int(row["x"])
    y = int(row["y"])

    if 0 <= x < width and 0 <= y < height:
        heatmap[y, x] += 1

heatmap = cv2.GaussianBlur(
    heatmap,
    (0, 0),
    sigmaX=25,
    sigmaY=25
)

if heatmap.max() > 0:

    heatmap = cv2.normalize(
        heatmap,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

colored_heatmap = cv2.applyColorMap(
    heatmap,
    cv2.COLORMAP_JET
)

court_mask = np.zeros(
    (height, width),
    dtype=np.uint8
)

cv2.fillPoly(
    court_mask,
    [polygon],
    255
)

colored_heatmap[court_mask == 0] = 0

heatmap_image = cv2.addWeighted(
    background,
    0.5,
    colored_heatmap,
    0.5,
    0
)

cv2.polylines(
    heatmap_image,
    [polygon],
    isClosed=True,
    color=(255, 255, 255),
    thickness=2
)

heatmap_path = os.path.join(
    OUTPUT_DIR, "player_heatmap.jpg"
)

cv2.imwrite(heatmap_path, heatmap_image)

print("Heatmap saved:", heatmap_path)

# ----------------------------------
# 7. Finish
# ----------------------------------

print("\nPOSITION ANALYSIS COMPLETED")
print("----------------------------")
print("Players analyzed:", len(player_ids))
print("Trajectory:", trajectory_path)
print("Heatmap:", heatmap_path)
