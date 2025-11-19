import argparse
import os
import re
import time
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.dates import DateFormatter

# --- Global DataFrame to store all radar data ---
COLUMN_NAMES = ["Timestamp", "ID", "X_Distance", "Y_Distance"]
radar_df = pd.DataFrame(columns=COLUMN_NAMES)
radar_df["Timestamp"] = pd.to_datetime(radar_df["Timestamp"])

# Regex for parsing the 'Tracked_Obj_' lines from the log
LOG_PATTERN = re.compile(
    r"^(\d{2}:\d{2}:\d{2}\.\d{3}).*?"
    r"Tracked_Obj_(\d+):\s*"
    r"X=([-\d\.]+?)m\s*"
    r"Y=([-\d\.]+?)m"
)

# A dummy date is used because the log only provides time.
DUMMY_DATE = datetime.now().strftime("%Y-%m-%d")


def parse_new_lines(file_handle):
    """Reads new lines from the file, parses them, and updates the global DataFrame."""
    global radar_df
    new_lines = file_handle.readlines()

    if not new_lines:
        return False  # No new data

    new_data = []
    for line in new_lines:
        match = LOG_PATTERN.search(line)
        if match:
            time_str, obj_id, x_dist, y_dist = match.groups()
            full_timestamp_str = f"{DUMMY_DATE} {time_str}"

            new_data.append(
                {
                    "Timestamp": datetime.strptime(
                        full_timestamp_str, "%Y-%m-%d %H:%M:%S.%f"
                    ),
                    "ID": int(obj_id),
                    "X_Distance": float(x_dist),
                    "Y_Distance": float(y_dist),
                }
            )

    if new_data:
        new_df = pd.DataFrame(new_data)
        radar_df = pd.concat([radar_df, new_df], ignore_index=True)
        return True  # Data was updated

    return False


def animate(i, file_handle, axes):
    """The function called by FuncAnimation to update the plots."""
    was_updated = parse_new_lines(file_handle)

    # Only redraw if there's new data to avoid unnecessary computation
    if not was_updated:
        return

    ax1, ax2, ax3 = axes

    # --- Clear previous plots ---
    ax1.clear()
    ax2.clear()
    ax3.clear()

    # Get unique IDs and assign colors
    if not radar_df.empty:
        unique_ids = sorted(radar_df["ID"].unique())
        colors = plt.cm.get_cmap("tab10", max(10, len(unique_ids)))

        # --- Plot 1: Object ID vs. Time ---
        for i, obj_id in enumerate(unique_ids):
            subset = radar_df[radar_df["ID"] == obj_id]
            ax1.scatter(
                subset["Timestamp"],
                subset["ID"],
                label=f"ID {obj_id}",
                color=colors(i),
                s=15,
            )
        ax1.set_yticks(unique_ids)

        # --- Plot 2: X Distance vs. Time ---
        for i, obj_id in enumerate(unique_ids):
            subset = radar_df[radar_df["ID"] == obj_id]
            ax2.scatter(
                subset["Timestamp"], subset["X_Distance"], color=colors(i), s=15
            )

        # --- Plot 3: Y Distance vs. Time ---
        for i, obj_id in enumerate(unique_ids):
            subset = radar_df[radar_df["ID"] == obj_id]
            ax3.scatter(
                subset["Timestamp"], subset["Y_Distance"], color=colors(i), s=15
            )

    # --- Re-apply formatting (since clear() removes it) ---
    ax1.set_ylabel("Detected Object ID")
    ax1.set_title("Object Detections Over Time")
    ax1.grid(True, linestyle="--", linewidth=0.5)

    ax2.set_ylabel("X Distance (m)")
    ax2.set_title("Longitudinal Distance (X) Over Time")
    ax2.grid(True, linestyle="--", linewidth=0.5)

    ax3.set_ylabel("Y Distance (m)")
    ax3.set_title("Lateral Distance (Y) Over Time")
    ax3.grid(True, linestyle="--", linewidth=0.5)

    # Common X-axis formatting
    date_format = DateFormatter("%H:%M:%S")
    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)
    ax3.xaxis.set_major_formatter(date_format)
    ax3.set_xlabel("Time (HH:MM:SS)")

    # Auto-rotate date labels
    fig = ax1.get_figure()
    fig.autofmt_xdate()

    # Re-create the legend
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", title="Object ID")
    fig.tight_layout(rect=[0, 0, 0.9, 0.96])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Live plot data from a Starkenn radar log file."
    )
    parser.add_argument(
        "logfile",
        type=str,
        help="Path to the radar log file being actively written to.",
    )
    args = parser.parse_args()

    print(f"Waiting for log file to be created at: {args.logfile}")
    while not os.path.exists(args.logfile):
        time.sleep(1)
    print("Log file found. Starting live plotter...")

    # --- Setup the plot ---
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
    fig.suptitle("Live Radar Tracked Object Analysis", fontsize=16)

    try:
        with open(args.logfile, "r") as log_f:
            # Go to the end of the file
            log_f.seek(0, 2)

            # Start the animation
            ani = FuncAnimation(
                fig,
                animate,
                fargs=(log_f, axes),
                interval=500,  # Update every 500 ms
                cache_frame_data=False,
            )
            plt.show()

    except KeyboardInterrupt:
        print("\nPlotter stopped.")
    except Exception as e:
        print(f"An error occurred: {e}")
