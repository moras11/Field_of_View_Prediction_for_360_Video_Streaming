import os
import pandas as pd
import numpy as np
from metrics import get_viewpoint_tiles

tiles_h, tiles_v = 10, 8
equi_width, equi_height = 1024, 512
fov_h_rad, fov_v_rad = np.deg2rad(110), np.deg2rad(90)

input_dir = "/content/drive/MyDrive/FoV_Project/File For Google Colab/Dataset/Logs"
output_dir = "/content/drive/MyDrive/FoV_Project/File For Google Colab/Dataset_TileChange_10x8/Logs"

for video in os.listdir(input_dir):
    video_out_path = os.path.join(output_dir, video)
    os.makedirs(video_out_path, exist_ok=True)

    for user_file in os.listdir(os.path.join(input_dir, video)):
        file_path = os.path.join(input_dir, video, user_file)
        df = pd.read_csv(file_path)

        tile_sets = [
            set(get_viewpoint_tiles(
                df.loc[i, ["head_yaw", "head_pitch", "head_roll"]].values,
                tiles_h, tiles_v, equi_width, equi_height, fov_h_rad, fov_v_rad
            ))
            for i in range(len(df))
        ]

        tile_change_flags = [
            1 if len(tile_sets[t].symmetric_difference(tile_sets[t + 1])) >= 1 else 0
            for t in range(len(df) - 1)
        ] + [0]

        print(f" {user_file}: {sum(tile_change_flags)} tile changes out of {len(tile_change_flags)} frames")
        df["tileChange_10x8"] = tile_change_flags
        out_path = os.path.join(video_out_path, user_file)
        df.to_csv(out_path, index=False)