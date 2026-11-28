
import os
import cv2
import numpy as np
import pandas as pd

# ----------------------------------
# 1. Settings
# ----------------------------------

INPUT_CSV = "outputs/player_identity/identified_player_positions.csv"

OUTPUT_DIR = "outputs/player_statistics"

os.makedirs(OUTPUT_DIR, exist_ok=True)

COURT_LENGTH = 20.0
COURT_WIDTH = 10.0

FPS = 30

GRID_ROWS = 5
GRID_COLS = 10

# ----------------------------------
# 2. Load Data
# ----------------------------------

df = pd.read_csv(INPUT_CSV)

if df.empty:
    print("Error: No position data found.")
    exit()

print("Total position records:", len(df))

# ----------------------------------
# 3. Court Coordinates
# ----------------------------------

court_corners = np.array([
    [605, 243],
    [1410, 243],
    [1845, 1065],
    [75, 1065]
], dtype=np.float32)

destination_corners = np.array([
    [0, 0],
    [COURT_LENGTH, 0],
    [COURT_LENGTH, COURT_WIDTH],
    [0, COURT_WIDTH]
], dtype=np.float32)

homography = cv2.getPerspectiveTransform(
    court_corners,
    destination_corners
)

# ----------------------------------
# 4. Transform Player Positions
# ----------------------------------

positions = df[["x", "y"]].to_numpy(
    dtype=np.float32
).reshape(-1, 1, 2)

transformed = cv2.perspectiveTransform(
    positions,
    homography
)

df["court_x"] = transformed[:, 0, 0]
df["court_y"] = transformed[:, 0, 1]

# ----------------------------------
# 5. Calculate Player Statistics
# ----------------------------------

statistics = []

for player_id in sorted(df["actual_player"].unique()):

    player_data = df[
        df["actual_player"] == player_id
    ].sort_values("frame").copy()

    points = player_data[
        ["court_x", "court_y"]
    ].to_numpy()

    frames = player_data["frame"].to_numpy()

    # Calculate distance between consecutive positions
    distances = np.linalg.norm(
        np.diff(points, axis=0),
        axis=1
    )

    frame_gaps = np.diff(frames)

    # Ignore large gaps caused by missed tracking
    valid = (
        (frame_gaps > 0)
        & (frame_gaps <= FPS * 1.0)
    )

    total_distance = distances[valid].sum()

    elapsed_time = frame_gaps[valid].sum() / FPS

    average_speed = (
        total_distance / elapsed_time
        if elapsed_time > 0 else 0
    )

    # Calculate court coverage
    valid_points = (
        (points[:, 0] >= 0)
        & (points[:, 0] <= COURT_LENGTH)
        & (points[:, 1] >= 0)
        & (points[:, 1] <= COURT_WIDTH)
    )

    valid_x = points[valid_points, 0]
    valid_y = points[valid_points, 1]

    grid_x = np.clip(
        (valid_x / COURT_LENGTH * GRID_COLS).astype(int),
        0,
        GRID_COLS - 1
    )

    grid_y = np.clip(
        (valid_y / COURT_WIDTH * GRID_ROWS).astype(int),
        0,
        GRID_ROWS - 1
    )

    visited_cells = len(
        set(zip(grid_x, grid_y))
    )

    total_cells = GRID_ROWS * GRID_COLS

    coverage = (
        visited_cells / total_cells
    ) * 100

    statistics.append({
        "player": f"Player {player_id}",
        "position_records": len(player_data),
        "distance_meters": round(total_distance, 2),
        "average_speed_mps": round(average_speed, 2),
        "court_coverage_percent": round(coverage, 2)
    })

# ----------------------------------
# 6. Save Results
# ----------------------------------

stats_df = pd.DataFrame(statistics)

output_path = os.path.join(
    OUTPUT_DIR,
    "player_statistics.csv"
)

stats_df.to_csv(output_path, index=False)

# ----------------------------------
# 7. Display Results
# ----------------------------------

print("\nPLAYER MOVEMENT STATISTICS")
print("--------------------------")

print(stats_df.to_string(index=False))

print("\nStatistics saved:", output_path)
