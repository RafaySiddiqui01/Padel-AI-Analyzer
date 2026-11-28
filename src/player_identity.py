
import os
import pandas as pd

# ----------------------------------
# 1. File Paths
# ----------------------------------

INPUT_PATH = "outputs/player_tracking/player_positions.csv"

OUTPUT_DIR = "outputs/player_identity"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------------
# 2. Load Tracking Data
# ----------------------------------

df = pd.read_csv(INPUT_PATH)

if df.empty:
    print("No tracking data found.")
    exit()

# ----------------------------------
# 3. Display Temporary IDs
# ----------------------------------

player_ids = sorted(df["player_id"].unique())

print("\nTEMPORARY TRACKING IDs")
print("----------------------")

for player_id in player_ids:

    player_data = df[df["player_id"] == player_id]

    first_seen = player_data["time_seconds"].min()
    last_seen = player_data["time_seconds"].max()

    print(
        f"ID {player_id}: "
        f"{first_seen:.2f}s - {last_seen:.2f}s "
        f"({len(player_data)} detections)"
    )

# ----------------------------------
# 4. Create Identity Mapping
# ----------------------------------

print("\nMap each temporary ID to an actual player.")
print("Use Player 1, Player 2, Player 3 or Player 4.")
print("Enter 0 to skip an ID.\n")

identity_mapping = {}

for track_id in player_ids:

    while True:

        try:
            choice = int(
                input(f"Temporary ID {track_id} belongs to: ")
            )

            if choice in [0, 1, 2, 3, 4]:
                break

            print("Enter a number between 0 and 4.")

        except ValueError:
            print("Please enter a valid number.")

    if choice != 0:
        identity_mapping[track_id] = f"Player {choice}"

# ----------------------------------
# 5. Apply Mapping
# ----------------------------------

df["actual_player"] = df["player_id"].map(
    identity_mapping
)

df = df.dropna(subset=["actual_player"])

# ----------------------------------
# 6. Save Results
# ----------------------------------

output_path = os.path.join(
    OUTPUT_DIR,
    "identified_player_positions.csv"
)

df.to_csv(output_path, index=False)

print("\nIDENTITY MAPPING COMPLETED")
print("--------------------------")
print("Temporary IDs mapped:", len(identity_mapping))
print("Saved:", output_path)
