
import os
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------
# 1. File Paths
# ----------------------------------

INPUT_CSV = "outputs/player_statistics/player_statistics.csv"

OUTPUT_DIR = "outputs/player_comparison"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------------
# 2. Load Statistics
# ----------------------------------

df = pd.read_csv(INPUT_CSV)

if df.empty:
    print("Error: No statistics found.")
    exit()

players = df["player"].tolist()

print("Players:", players)

# ----------------------------------
# 3. Distance Comparison
# ----------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    players,
    df["distance_meters"]
)

plt.title("Player Distance Comparison")
plt.xlabel("Players")
plt.ylabel("Distance Covered (meters)")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

distance_path = os.path.join(
    OUTPUT_DIR,
    "distance_comparison.png"
)

plt.savefig(distance_path, dpi=300)
plt.close()

# ----------------------------------
# 4. Average Speed Comparison
# ----------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    players,
    df["average_speed_mps"]
)

plt.title("Player Average Speed Comparison")
plt.xlabel("Players")
plt.ylabel("Average Speed (m/s)")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

speed_path = os.path.join(
    OUTPUT_DIR,
    "speed_comparison.png"
)

plt.savefig(speed_path, dpi=300)
plt.close()

# ----------------------------------
# 5. Court Coverage Comparison
# ----------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    players,
    df["court_coverage_percent"]
)

plt.title("Player Court Coverage Comparison")
plt.xlabel("Players")
plt.ylabel("Court Coverage (%)")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

coverage_path = os.path.join(
    OUTPUT_DIR,
    "coverage_comparison.png"
)

plt.savefig(coverage_path, dpi=300)
plt.close()

# ----------------------------------
# 6. Finish
# ----------------------------------

print("\nPLAYER COMPARISON COMPLETED")
print("---------------------------")

print("Distance chart:", distance_path)
print("Speed chart:", speed_path)
print("Coverage chart:", coverage_path)
