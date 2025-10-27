import numpy as np

DEBUG = False  # Toggle for printing overlap info

# Convert Cartesian (x, y, z) to spherical coordinates
def cartesian_to_spherical(x, y, z):
    theta = np.arctan2(y, x)
    if theta < 0:
        theta += 2 * np.pi
    phi = np.arccos(z)
    return theta, phi

# Convert spherical coordinates to pixel positions on equirectangular projection
def spher_to_pixel(phi, theta, width, height):
    return np.floor(width * phi / (2 * np.pi)), np.floor(height * theta / np.pi)

# Handle edge wraparound
def adjust_value(value, max_value):
    if value >= max_value:
        value -= max_value
    elif value < 0:
        value += max_value
    return value

# Add tile IDs in a row from start to end (with wraparound)
def add_fov_row(row, first_col, last_col, tiles_h):
    row_tiles = []
    col = first_col
    while True:
        row_tiles.append(row * tiles_h + adjust_value(col, tiles_h) + 1)
        if adjust_value(col, tiles_h) == adjust_value(last_col, tiles_h):
            break
        col += 1
    return row_tiles

# Collect all tile IDs covered in the FoV box
def get_fov_tiles(topleft_h, topleft_v, bottomRight_h, bottomRight_v, tiles_h, tiles_v):
    fov_tiles = []
    row = topleft_v
    while True:
        fov_tiles.extend(add_fov_row(adjust_value(row, tiles_v), topleft_h, bottomRight_h, tiles_h))
        if adjust_value(row, tiles_v) == adjust_value(bottomRight_v, tiles_v):
            break
        row += 1
    return fov_tiles

# Convert pixel coordinates to tile indices (tile grid positions)
def get_point_tile_indices(x_pixel, y_pixel, tile_width_pixels, tile_height_pixels):
    return int(np.floor(x_pixel / tile_width_pixels)), int(np.floor(y_pixel / tile_height_pixels))

# Convert a 3D point (viewport center in Cartesian) to the list of tiles covered by its FoV
def get_viewpoint_tiles(pov, tiles_h, tiles_v, equi_width, equi_height, fov_h_rad, fov_v_rad):
    x, y, z = pov
    # Normalize the viewpoint vector to unit sphere (ensure valid spherical coords)
    norm = np.linalg.norm([x, y, z])
    if norm != 0:
        x, y, z = x / norm, y / norm, z / norm
    phi, theta = cartesian_to_spherical(x, y, z)
    x_pixel, y_pixel = spher_to_pixel(phi, theta, equi_width, equi_height)

    # Compute width and height of FoV in pixels
    vp_h_pixels = (equi_width / (2 * np.pi)) * fov_h_rad
    vp_v_pixels = (equi_height / np.pi) * fov_v_rad

    # Calculate pixel boundaries of the FoV box on the equirectangular projection
    top_left = (x_pixel - vp_h_pixels / 2, y_pixel - vp_v_pixels / 2)
    bottom_right = (x_pixel + vp_h_pixels / 2, y_pixel + vp_v_pixels / 2)

    # Tile dimensions in pixels
    tile_width = equi_width / tiles_h
    tile_height = equi_height / tiles_v

    tl_x, tl_y = get_point_tile_indices(top_left[0], top_left[1], tile_width, tile_height)
    br_x, br_y = get_point_tile_indices(bottom_right[0], bottom_right[1], tile_width, tile_height)

    return get_fov_tiles(tl_x, tl_y, br_x, br_y, tiles_h, tiles_v)

# Apply get_viewpoint_tiles to all records in a dataset
def get_records_tiles(records, tiles_h, tiles_v, equi_width, equi_height, fov_h_rad, fov_v_rad):
    all_tiles = []
    for i, window in enumerate(records):
        tile_ids = []
        for p in window:
            tile_ids.extend(get_viewpoint_tiles(p, tiles_h, tiles_v, equi_width, equi_height, fov_h_rad, fov_v_rad))
        unique_tiles = list(set(tile_ids))
        if DEBUG:
            print(f"[DEBUG] Frame {i}: Tiles = {unique_tiles}")
        all_tiles.append(unique_tiles)
    return all_tiles

# Calculate accuracy and overhead based on tile overlap between actual and predicted FoVs
def calculate_metrics(actual_tiles, pred_tiles):
    accuracies, overheads = [], []
    for i, (actual, pred) in enumerate(zip(actual_tiles, pred_tiles)):
        actual_set = set(actual)
        pred_set = set(pred)
        intersection = actual_set.intersection(pred_set)
        extra_tiles = pred_set.difference(intersection)

        acc = len(intersection) / len(actual_set) if len(actual_set) else 0
        oh = len(extra_tiles) / len(actual_set) if len(actual_set) else 0

        if DEBUG:
            print(f"[DEBUG] Sample {i} — Actual: {len(actual_set)}, Predicted: {len(pred_set)}, Overlap: {len(intersection)}, Accuracy: {acc:.4f}, Overhead: {oh:.4f}")

        accuracies.append(acc)
        overheads.append(oh)
    return overheads, accuracies

# Separate indices for non-static and static samples based on motion (tile crossing) metadata
def crossings_to_motion_index(crossings):
    nonstatic_indices, static_indices = [], []
    for i, c in enumerate(crossings):
        if np.sum(np.abs(c)) > 0:
            nonstatic_indices.append(i)
        else:
            static_indices.append(i)
    return nonstatic_indices, static_indices

# Calculate separate metrics for non-static and static viewing segments
def calculate_metrics_by_motion(actual_tiles, pred_tiles, crossings):
    nonstatic_indices, static_indices = crossings_to_motion_index(crossings)
    overhead_ns, accuracy_ns = calculate_metrics(
        [actual_tiles[i] for i in nonstatic_indices],
        [pred_tiles[i] for i in nonstatic_indices]
    )
    overhead_st, accuracy_st = calculate_metrics(
        [actual_tiles[i] for i in static_indices],
        [pred_tiles[i] for i in static_indices]
    )
    return {
        "non_static": {"overhead": overhead_ns, "accuracy": accuracy_ns},
        "static":    {"overhead": overhead_st, "accuracy": accuracy_st}
    }
