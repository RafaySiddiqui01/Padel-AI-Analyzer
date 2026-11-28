
import os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# ----------------------------------
# 1. Settings
# ----------------------------------

VIDEO_PATH = "data/videos/padel.mp4"
OUTPUT_DIR = "outputs/player_tracking"
SAMPLE_DIR = os.path.join(OUTPUT_DIR, "appearance_samples")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SAMPLE_DIR, exist_ok=True)

START_SECONDS = 30
END_SECONDS = 60

MIN_TRACK_FRAMES = 15
MIN_MOVEMENT_PIXELS = 45
MIN_EDGE_DISTANCE = 5

MAX_SAMPLES_PER_ID = 5
SAMPLE_INTERVAL_SECONDS = 1

# ----------------------------------
# 2. BoT-SORT Configuration
# ----------------------------------

TRACKER_CONFIG = os.path.join(
    OUTPUT_DIR, "padel_botsort.yaml"
)

tracker_settings = """
tracker_type: botsort
track_high_thresh: 0.25
track_low_thresh: 0.1
new_track_thresh: 0.3
track_buffer: 90
match_thresh: 0.8
fuse_score: True
gmc_method: sparseOptFlow
proximity_thresh: 0.5
appearance_thresh: 0.8
with_reid: True
model: auto
"""

with open(TRACKER_CONFIG, "w") as file:
    file.write(tracker_settings)

# ----------------------------------
# 3. Load YOLO Model
# ----------------------------------

model = YOLO("yolov8n.pt")

# ----------------------------------
# 4. Court Polygon
# ----------------------------------

court_polygon = np.array([
    [605, 243],
    [1410, 243],
    [1845, 1065],
    [75, 1065]
], dtype=np.int32)

# ----------------------------------
# 5. Open Video
# ----------------------------------

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

start_frame = int(START_SECONDS * fps)
end_frame = int(END_SECONDS * fps)

polygon = court_polygon.copy()

polygon[:, 0] = (
    polygon[:, 0].astype(np.float32) * width / 1920
).astype(np.int32)

polygon[:, 1] = (
    polygon[:, 1].astype(np.float32) * height / 1080
).astype(np.int32)

cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

# ----------------------------------
# 6. Output Video
# ----------------------------------

output_video = os.path.join(
    OUTPUT_DIR, "tracked_players.mp4"
)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    output_video, fourcc, fps, (width, height)
)

# ----------------------------------
# 7. Tracking Storage
# ----------------------------------

player_positions = []
track_history = {}
qualified_track_ids = set()

sample_counts = {}
last_sample_frames = {}

frame_number = start_frame

# ----------------------------------
# 8. Process Video
# ----------------------------------

while frame_number < end_frame:

    ret, frame = cap.read()

    if not ret:
        break

    results = model.track(
        source=frame,
        persist=True,
        tracker=TRACKER_CONFIG,
        classes=[0],
        conf=0.25,
        imgsz=960,
        verbose=False
    )

    result = results[0]

    cv2.polylines(
        frame,
        [polygon],
        isClosed=True,
        color=(0, 255, 255),
        thickness=2
    )

    if result.boxes is not None and result.boxes.id is not None:

        boxes = result.boxes.xyxy.cpu().numpy()
        track_ids = result.boxes.id.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()

        for box, track_id, confidence in zip(
            boxes, track_ids, confidences
        ):

            x1, y1, x2, y2 = map(int, box)

            center_x = (x1 + x2) // 2
            foot_y = y2

            distance = cv2.pointPolygonTest(
                polygon,
                (float(center_x), float(foot_y)),
                True
            )

            if distance <= MIN_EDGE_DISTANCE:
                continue

            if track_id not in track_history:
                track_history[track_id] = []

            track_history[track_id].append(
                (center_x, foot_y)
            )

            positions = np.array(
                track_history[track_id]
            )

            movement = np.max(
                np.linalg.norm(
                    positions - positions[0],
                    axis=1
                )
            )

            if (
                len(positions) >= MIN_TRACK_FRAMES
                and movement >= MIN_MOVEMENT_PIXELS
            ):
                qualified_track_ids.add(track_id)

            if track_id in qualified_track_ids:

                player_positions.append({
                    "frame": frame_number,
                    "time_seconds": round(
                        frame_number / fps, 2
                    ),
                    "player_id": int(track_id),
                    "x": center_x,
                    "y": foot_y,
                    "confidence": float(confidence)
                })

                # ----------------------------------
                # Save Appearance Samples
                # ----------------------------------

                count = sample_counts.get(track_id, 0)

                last_frame = last_sample_frames.get(
                    track_id, -999999
                )

                interval = int(fps * SAMPLE_INTERVAL_SECONDS)

                if (
                    count < MAX_SAMPLES_PER_ID
                    and frame_number - last_frame >= interval
                ):

                    # Keep crop inside frame
                    x1c = max(0, x1)
                    y1c = max(0, y1)
                    x2c = min(width, x2)
                    y2c = min(height, y2)

                    person_crop = frame[
                        y1c:y2c, x1c:x2c
                    ]

                    if person_crop.size > 0:

                        person_height = y2c - y1c

                        # Approximate shorts region
                        shorts_start = int(
                            person_height * 0.45
                        )
                        shorts_end = int(
                            person_height * 0.85
                        )

                        shorts_crop = person_crop[
                            shorts_start:shorts_end, :
                        ]

                        track_folder = os.path.join(
                            SAMPLE_DIR,
                            f"track_{track_id}"
                        )

                        os.makedirs(
                            track_folder, exist_ok=True
                        )

                        sample_number = count + 1

                        cv2.imwrite(
                            os.path.join(
                                track_folder,
                                f"sample_{sample_number}_full.jpg"
                            ),
                            person_crop
                        )

                        if shorts_crop.size > 0:
                            cv2.imwrite(
                                os.path.join(
                                    track_folder,
                                    f"sample_{sample_number}_shorts.jpg"
                                ),
                                shorts_crop
                            )

                        sample_counts[track_id] = sample_number
                        last_sample_frames[track_id] = frame_number

                # ----------------------------------
                # Draw Tracking Results
                # ----------------------------------

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Track ID {track_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.circle(
                    frame,
                    (center_x, foot_y),
                    5,
                    (0, 0, 255),
                    -1
                )

    writer.write(frame)
    frame_number += 1

    if frame_number % int(fps * 5) == 0:
        print(
            f"Processing video time: "
            f"{frame_number / fps:.1f} seconds"
        )

# ----------------------------------
# 9. Release Resources
# ----------------------------------

cap.release()
writer.release()

# ----------------------------------
# 10. Save CSV
# ----------------------------------

columns = [
    "frame", "time_seconds", "player_id",
    "x", "y", "confidence"
]

df = pd.DataFrame(
    player_positions,
    columns=columns
)

csv_path = os.path.join(
    OUTPUT_DIR, "player_positions.csv"
)

df.to_csv(csv_path, index=False)

print("\nTRACKING AND APPEARANCE SAMPLING COMPLETED")
print("------------------------------------------")
print("Video saved:", output_video)
print("CSV saved:", csv_path)
print("Qualified tracking IDs:", len(qualified_track_ids))
print("Total position records:", len(df))
print("Appearance samples:", SAMPLE_DIR)

for track_id, count in sample_counts.items():
    print(f"Track {track_id}: {count} samples")
