import os
import pandas as pd
import numpy as np
from metrics import get_viewpoint_tiles

# Tiling configuration
tiles_h, tiles_v = 8, 6
equi_width, equi_height = 1024, 512
fov_h_rad, fov_v_rad = np.deg2rad(110), np.deg2rad(90)

# Edge proximity threshold (10%)
x_tile_size = 1.0 / tiles_h
y_tile_size = 1.0 / tiles_v
x_margin = x_tile_size * 0.1
y_margin = y_tile_size * 0.1

# Edge detection helper
def is_near_edge(val, tile_size, margin):
    num_tiles = int(1.0 / tile_size)
    for i in range(1, num_tiles):
        if abs(val - i * tile_size) <= margin:
            return 1
    return 0

# Input/output dataset paths
input_dir = "/content/drive/MyDrive/FoV_Project/File For Google Colab/Dataset/Logs"
output_dir = "/content/drive/MyDrive/FoV_Project/File For Google Colab/Dataset_TileChange_8x6/Logs"

for video in os.listdir(input_dir):
    video_out_path = os.path.join(output_dir, video)
    os.makedirs(video_out_path, exist_ok=True)

    for user_file in os.listdir(os.path.join(input_dir, video)):
        file_path = os.path.join(input_dir, video, user_file)
        df = pd.read_csv(file_path)

        #  Compute tile coverage per frame
        tile_sets = [
            set(get_viewpoint_tiles(
                df.loc[i, ["head_yaw", "head_pitch", "head_roll"]].values,
                tiles_h, tiles_v, equi_width, equi_height, fov_h_rad, fov_v_rad
            ))
            for i in range(len(df))
        ]

        #  Detect tile change
        tile_change_flags = [
            1 if len(tile_sets[t].symmetric_difference(tile_sets[t + 1])) >= 1 else 0
            for t in range(len(df) - 1)
        ] + [0]

        #  Detect edge proximity
        edge_proximity_flags = [
            1 if is_near_edge(row['eye_x_t'], x_tile_size, x_margin) or is_near_edge(row['eye_y_t'], y_tile_size, y_margin)
            else 0 for _, row in df.iterrows()
        ]

        # Report change count
        print(f" {user_file}: {sum(tile_change_flags)} tile changes, {sum(edge_proximity_flags)} edge proximities out of {len(df)} frames")

        # Save new columns
        df["tileChange_8x6"] = tile_change_flags
        df["edgeProximity_8x6"] = edge_proximity_flags

        out_path = os.path.join(video_out_path, user_file)
        df.to_csv(out_path, index=False)
