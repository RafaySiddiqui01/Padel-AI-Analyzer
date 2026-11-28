
import os
import pandas as pd

# ----------------------------------
# 1. File Paths
# ----------------------------------

INPUT_CSV = "outputs/player_tracking/player_positions.csv"

OUTPUT_DIR = "outputs/player_identity"
OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "identified_player_positions.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------------
# 2. Tracking ID to Player Mapping
# ----------------------------------

identity_mapping = {
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    35: 1,
    47: 2,
    48: 1,
    49: 3,
    52: 4,
    68: 3
}

# ----------------------------------
# 3. Load Tracking Data
# ----------------------------------

if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(
        f"Tracking CSV not found: {INPUT_CSV}"
    )

df = pd.read_csv(INPUT_CSV)

if df.empty:
    raise ValueError("Tracking CSV is empty.")

# ----------------------------------
# 4. Assign Actual Player IDs
# ----------------------------------

df["actual_player"] = df["player_id"].map(
    identity_mapping
)

# Separate identified and unidentified tracks
identified_df = df.dropna(
    subset=["actual_player"]
).copy()

identified_df["actual_player"] = (
    identified_df["actual_player"].astype(int)
)

unidentified_df = df[
    df["actual_player"].isna()
]

# ----------------------------------
# 5. Save Identified Data
# ----------------------------------

identified_df.to_csv(
    OUTPUT_CSV,
    index=False
)

# ----------------------------------
# 6. Display Results
# ----------------------------------

print("\nPLAYER RE-IDENTIFICATION COMPLETED")
print("----------------------------------")

print("Total tracking records:", len(df))
print("Identified records:", len(identified_df))
print("Unidentified records:", len(unidentified_df))

print("\nPlayer record counts:")

print(
    identified_df.groupby("actual_player").size()
)

print("\nUnmapped tracking IDs:")

if unidentified_df.empty:
    print("None")
else:
    print(
        sorted(
            unidentified_df["player_id"].unique()
        )
    )

print("\nSaved:", OUTPUT_CSV)
