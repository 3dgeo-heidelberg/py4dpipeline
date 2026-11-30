"""Small, memory-bounded LAS tiling helpers used by the pipeline."""

import copy
import json
import math
import shutil
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path

import laspy
import numpy as np
import psutil
from tqdm import tqdm

from helpers import atomic_output, write_projection_evlrs


def writable_las_header(header):
    """Copy a LAS header, removing metadata that laspy cannot write."""

    # Copy the header before changing it.
    header = copy.deepcopy(header)
    # Remove COPC information because a new file is created.
    if header.vlrs.get("CopcInfoVlr"):
        header.vlrs.extract("CopcInfoVlr")
    return header


def available_memory(settings):
    """Return available RAM, allowing deterministic test overrides."""

    # DEFAULT PARAMETER: Use the currently available memory.
    return int(settings.get("_available_memory", psutil.virtual_memory().available))


def voxel_alignment(config):
    """Find a common alignment for configured voxel and core-point spacings."""

    # Collect all voxel and core point spacings.
    spacings = []

    def collect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("voxel_size", "core_point_spacing") and float(item) > 0:
                    spacings.append(Fraction(str(item)))
                else:
                    collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    # Search all parts of the configuration.
    collect(config)
    if not spacings:
        # DEFAULT PARAMETER: Without spacings, the alignment is 1.0.
        return 1.0

    # Find a grid interval that fits all spacings.
    denominator = math.lcm(*(spacing.denominator for spacing in spacings))
    integers = [spacing.numerator * denominator // spacing.denominator for spacing in spacings]
    return float(Fraction(math.lcm(*integers), denominator))


def point_cloud_stats(input_files):
    """Return total points, largest point record, and highest bbox density."""

    # DEFAULT PARAMETER: Assume at least 24 bytes per point.
    points = 0
    point_size = 24
    density = 0.0
    # Obtain point count, size, and density from the LAS headers.
    for input_file in input_files:
        with laspy.open(input_file) as las_file:
            header = las_file.header
            points += header.point_count
            point_size = max(point_size, header.point_format.size)
            # DEFAULT PARAMETER: The minimum area is 1 m².
            area = max(
                (header.maxs[0] - header.mins[0])
                * (header.maxs[1] - header.mins[1]),
                1.0,
            )
            density = max(density, header.point_count / area)
    return points, point_size, density


def resolve_tiling(settings, input_files, memory_factor, step):
    """Resolve ``enabled: auto`` from LAS headers and available RAM."""

    # Copy the settings before resolving automatic tiling.
    settings = dict(settings or {})
    # DEFAULT PARAMETER: Tiling is disabled.
    mode = settings.get("enabled", False)
    if mode != "auto":
        settings["enabled"] = bool(mode)
        return settings

    # Estimate how many points fit into memory.
    points, point_size, _ = point_cloud_stats(input_files)
    # DEFAULT PARAMETER: Use at most 60% of available memory.
    memory_budget = available_memory(settings) * float(settings.get("max_memory_fraction", 0.6))
    automatic_limit = int(memory_budget / (point_size * float(memory_factor)))
    # DEFAULT PARAMETER: Use the estimated point limit.
    point_limit = int(settings.get("max_points_in_memory", automatic_limit))
    settings["enabled"] = points > point_limit
    decision = "using tiles" if settings["enabled"] else "processing directly"
    tqdm.write(
        f"{step}: {points:,} points, automatic limit {point_limit:,} -> {decision}"
    )
    return settings


def automatic_tile_size(input_files, settings):
    """Derive a conservative tile size from RAM and the densest input file."""

    # Estimate the tile size from point density and memory.
    _, point_size, density = point_cloud_stats(input_files)
    # DEFAULT PARAMETER: Use at most 60% of available memory.
    memory_budget = available_memory(settings) * float(settings.get("max_memory_fraction", 0.6))
    # DEFAULT PARAMETER: The tile memory factor is 20.0.
    memory_factor = float(settings.get("tile_memory_factor", 20.0))
    # DEFAULT PARAMETER: One tile uses 25% of this memory.
    target_fraction = float(settings.get("tile_memory_fraction", 0.25))
    target_points = memory_budget / (point_size * memory_factor) * target_fraction
    # DEFAULT PARAMETER: Use a density safety factor of 2.0.
    density_safety = float(settings.get("density_safety_factor", 2.0))
    tile_size = math.sqrt(target_points / max(density * density_safety, 1.0))
    # DEFAULT PARAMETER: Tile size is limited to 2-1000 m.
    tile_size = min(
        float(settings.get("max_tile_size", 1000.0)),
        max(float(settings.get("min_tile_size", 2.0)), tile_size),
    )
    # DEFAULT PARAMETER: The grid alignment is 1.0.
    alignment = float(settings.get("_voxel_alignment", 1.0))
    # Reduce the tile size to fit the grid alignment.
    tile_size = max(alignment, math.floor(tile_size / alignment) * alignment)
    tqdm.write(
        f"Automatic tile size: {tile_size:g} m "
        f"(target {target_points:,.0f} points per dense tile)"
    )
    return tile_size


def make_grid(input_files, settings):
    """Return one XY grid shared by all input files."""

    if not input_files:
        raise ValueError("No point clouds found for tile grid")
    # DEFAULT PARAMETER: Tile size is calculated automatically.
    configured_size = settings.get("tile_size", "auto")
    tile_size = (
        automatic_tile_size(input_files, settings)
        if configured_size == "auto"
        else float(configured_size)
    )
    if tile_size <= 0:
        raise ValueError("tile_size must be greater than zero")
    # Calculate the lower-left grid origin if it is not given.
    origin = settings.get("origin")
    if origin is None:
        mins = []
        for input_file in input_files:
            with laspy.open(input_file) as las_file:
                mins.append(las_file.header.mins[:2])
        minimum = np.min(mins, axis=0)
        # Align the origin with the tile size.
        origin = np.floor(minimum / tile_size) * tile_size
    return tile_size, float(origin[0]), float(origin[1])


def validate_voxel_grid(settings, voxel_size):
    """Ensure py4dgeo.Vapc voxels are not cut by tile boundaries."""

    # Check that tile boundaries follow the voxel grid.
    tile_size, origin_x, origin_y = settings["_grid"]
    voxel_size = float(voxel_size)
    if voxel_size <= 0:
        raise ValueError("voxel_size must be greater than zero")
    values = np.array([tile_size, origin_x, origin_y], dtype=float) / voxel_size
    if not np.allclose(values, np.round(values), rtol=0, atol=1e-8):
        raise ValueError("Tile size and origin must be multiples of the voxel size")


def merge_las(input_files, output_file, chunk_size=1_000_000, source_ids=None):
    """Merge LAS/LAZ files without loading complete files into memory."""

    # DEFAULT PARAMETER: Merge 1,000,000 points per chunk.
    # Prepare the input and output paths.
    input_files = [Path(path) for path in input_files]
    if not input_files:
        raise ValueError("Please provide at least one point cloud to merge.")
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    # The first file defines the output format.
    with laspy.open(input_files[0]) as first_file:
        header = writable_las_header(first_file.header)
        total = first_file.header.point_count
    for path in input_files[1:]:
        with laspy.open(path) as input_las:
            if input_las.header.point_format != header.point_format:
                raise ValueError(
                    f"Incompatible LAS dimensions in {path}: "
                    f"expected {header.point_format}, found {input_las.header.point_format}."
                )
            total += input_las.header.point_count
    with (
        atomic_output(output_file, point_count=total) as temporary,
        tqdm(total=total, desc="Merging point clouds", unit="points", unit_scale=True) as progress,
        laspy.open(temporary, "w", header=header) as output,
    ):
        # Add each point cloud in its given order.
        for index, input_file in enumerate(input_files):
            with laspy.open(input_file) as current_file:
                for points in current_file.chunk_iterator(chunk_size):
                    # Apply the scale and offset of the output file.
                    if not np.array_equal(current_file.header.scales, header.scales) or not np.array_equal(current_file.header.offsets, header.offsets):
                        points.change_scaling(scales=header.scales, offsets=header.offsets)
                    if source_ids is not None:
                        points.point_source_id = np.full(len(points), source_ids[index], dtype=np.uint16)
                    output.write_points(points)
                    progress.update(len(points))
        write_projection_evlrs(output)
    return output_file


def transform_las(input_file, output_file, transformation, chunk_size=1_000_000):
    """Apply an affine transformation chunk by chunk."""

    # DEFAULT PARAMETER: Transform 1,000,000 points per chunk.
    # Keep the input format for the output point cloud.
    with laspy.open(input_file) as input_las:
        header = writable_las_header(input_las.header)
        total = input_las.header.point_count
        with (
            atomic_output(output_file, point_count=total) as temporary,
            tqdm(total=total, desc="Applying transformation", unit="points", unit_scale=True) as progress,
            laspy.open(temporary, "w", header=header) as output_las,
        ):
            for points in input_las.chunk_iterator(chunk_size):
                # Apply rotation and translation to the coordinates.
                xyz = np.column_stack((points.x, points.y, points.z))
                xyz = xyz @ transformation[:3, :3].T + transformation[:3, 3]
                points.x, points.y, points.z = xyz.T
                output_las.write_points(points)
                progress.update(len(points))
            write_projection_evlrs(output_las)


class TileWriterCache:
    """Keep a bounded number of LAS tile writers open."""

    def __init__(self, output_dir, header, max_open_files=64):
        # DEFAULT PARAMETER: Keep up to 64 tile files open.
        self.output_dir = Path(output_dir)
        self.header = header
        self.max_open_files = max(1, int(max_open_files))
        # Store open files in the order of their last use.
        self.handles = OrderedDict()
        self.paths = {}

    def write(self, key, points):
        """Append points to one tile and return its path."""

        # Do not write empty point groups.
        if len(points) == 0:
            return None
        path = self.output_dir / f"tile_{key[0]}_{key[1]}.las"
        # The current file is moved to the end of the list.
        handle = self.handles.pop(key, None)
        if handle is None:
            # Close the least recently used file if required.
            if len(self.handles) >= self.max_open_files:
                _, old_handle = self.handles.popitem(last=False)
                self._close_handle(old_handle)
            # Append to an existing tile or create a new tile.
            if path.exists():
                handle = laspy.open(path, "a")
            else:
                handle = laspy.open(path, "w", header=writable_las_header(self.header))
        self.handles[key] = handle
        self.paths[key] = path
        # Use the available laspy write method.
        if hasattr(handle, "append_points"):
            handle.append_points(points)
        else:
            handle.write_points(points)
        return path

    @staticmethod
    def _close_handle(handle):
        with handle:
            write_projection_evlrs(handle)

    def close(self):
        """Close all cached tile writers."""

        # Close all tile files after writing.
        for handle in self.handles.values():
            self._close_handle(handle)
        self.handles.clear()


def write_grouped_tiles(points, source_indices, tile_x, tile_y, writers):
    """Sort point indices once and write contiguous tile groups."""

    # Skip empty point groups.
    if len(source_indices) == 0:
        return set()
    keys = set()
    # Sort the point indices by tile.
    order = np.lexsort((tile_y, tile_x))
    sorted_x = tile_x[order]
    sorted_y = tile_y[order]
    sorted_indices = source_indices[order]
    # Find where a new tile starts.
    changes = np.flatnonzero(
        (sorted_x[1:] != sorted_x[:-1])
        | (sorted_y[1:] != sorted_y[:-1])
    ) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(order)]))
    # Write the points of each tile together.
    for start, end in zip(starts, ends):
        key = int(sorted_x[start]), int(sorted_y[start])
        writers.write(key, points[sorted_indices[start:end]])
        keys.add(key)
    return keys


def split_las(input_file, output_dir, settings, buffer=0.0):
    """Stream a LAS/LAZ file into buffered XY tiles."""

    # DEFAULT PARAMETER: The tile buffer is 0.0.
    # Create an empty folder for the tiles.
    output_dir = Path(output_dir)
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    tile_size, origin_x, origin_y = settings["_grid"]
    # DEFAULT PARAMETER: Read 1,000,000 points per chunk.
    chunk_size = int(settings.get("chunk_size", 1_000_000))
    core_tiles = set()
    buffer = float(buffer)
    if buffer < 0:
        raise ValueError("Tile buffer must not be negative")

    # Read the point cloud in chunks and write its tiles.
    with laspy.open(input_file) as input_las:
        header = input_las.header
        total = input_las.header.point_count
        writers = TileWriterCache(
            output_dir,
            header,
            # DEFAULT PARAMETER: Keep up to 64 tile files open.
            settings.get("max_open_tile_files", 64),
        )
        try:
            with tqdm(total=total, desc=f"Splitting {Path(input_file).name}", unit="points", unit_scale=True) as progress:
                for points in input_las.chunk_iterator(chunk_size):
                    # Determine the tile of each point.
                    x = np.asarray(points.x)
                    y = np.asarray(points.y)
                    ix = np.floor((x - origin_x) / tile_size).astype(np.int32)
                    iy = np.floor((y - origin_y) / tile_size).astype(np.int32)
                    indices = np.arange(len(points), dtype=np.int64)

                    # Write each point to its main tile.
                    core_tiles.update(
                        write_grouped_tiles(points, indices, ix, iy, writers)
                    )

                    # Buffer points are also written to neighboring tiles.
                    if buffer:
                        local_x = x - (origin_x + ix * tile_size)
                        local_y = y - (origin_y + iy * tile_size)
                        if buffer <= tile_size:
                            # A small buffer includes the eight neighboring tiles.
                            left = local_x < buffer
                            right = local_x >= tile_size - buffer
                            bottom = local_y < buffer
                            top = local_y >= tile_size - buffer
                            neighbors = (
                                (-1, 0, left),
                                (1, 0, right),
                                (0, -1, bottom),
                                (0, 1, top),
                                (-1, -1, left & bottom),
                                (-1, 1, left & top),
                                (1, -1, right & bottom),
                                (1, 1, right & top),
                            )
                        else:
                            # A large buffer can include more distant tiles.
                            neighbor_count = int(math.ceil(buffer / tile_size))
                            neighbors = []
                            for dx in range(-neighbor_count, neighbor_count + 1):
                                for dy in range(-neighbor_count, neighbor_count + 1):
                                    if dx == 0 and dy == 0:
                                        continue
                                    # Select points within the buffered tile.
                                    mask = (
                                        (local_x >= dx * tile_size - buffer)
                                        & (local_x < (dx + 1) * tile_size + buffer)
                                        & (local_y >= dy * tile_size - buffer)
                                        & (local_y < (dy + 1) * tile_size + buffer)
                                    )
                                    neighbors.append((dx, dy, mask))
                        # Write the selected points to the neighboring tiles.
                        for dx, dy, mask in neighbors:
                            edge_indices = np.flatnonzero(mask)
                            write_grouped_tiles(
                                points,
                                edge_indices,
                                ix[edge_indices] + dx,
                                iy[edge_indices] + dy,
                                writers,
                            )
                    progress.update(len(points))
        finally:
            # Close all files, also after an error.
            writers.close()
    return writers.paths, core_tiles


def crop_tile(input_file, output_file, key, settings):
    """Remove a tile buffer and return the number of retained points."""

    # Calculate the bounds of the main tile.
    tile_size, origin_x, origin_y = settings["_grid"]
    xmin = origin_x + key[0] * tile_size
    ymin = origin_y + key[1] * tile_size
    count = 0
    with laspy.open(input_file) as input_las:
        with laspy.open(output_file, "w", header=writable_las_header(input_las.header)) as output_las:
            # DEFAULT PARAMETER: Crop 1,000,000 points per chunk.
            for points in input_las.chunk_iterator(int(settings.get("chunk_size", 1_000_000))):
                # Each boundary point belongs to one tile only.
                mask = (
                    (points.x >= xmin) & (points.x < xmin + tile_size)
                    & (points.y >= ymin) & (points.y < ymin + tile_size)
                )
                if np.any(mask):
                    output_las.write_points(points[mask])
                    count += int(np.count_nonzero(mask))
            write_projection_evlrs(output_las)
    return count


def append_las(input_file, output_file, chunk_size=1_000_000):
    """Append one completed tile, closing the output after every tile."""

    # DEFAULT PARAMETER: Append 1,000,000 points per chunk.
    output_file = Path(output_file)
    with laspy.open(input_file) as input_las:
        # Append to an existing output or create a new output.
        if output_file.exists():
            with laspy.open(output_file, "a") as output_las:
                input_format = input_las.header.point_format
                output_format = output_las.header.point_format
                # Check whether attribute order differs.
                reorder_dimensions = input_format != output_format
                if reorder_dimensions:
                    input_schema = {
                        dimension.name: repr(dimension)
                        for dimension in input_format.dimensions
                    }
                    output_schema = {
                        dimension.name: repr(dimension)
                        for dimension in output_format.dimensions
                    }
                    # Attribute names and data types must match.
                    if input_schema != output_schema:
                        raise ValueError(
                            f"Cannot append '{input_file}' to '{output_file}': "
                            "their LAS point dimensions or data types differ."
                        )
                for points in input_las.chunk_iterator(chunk_size):
                    # Use the scale and offset of the output file.
                    if not np.array_equal(points.scales, output_las.header.scales) or not np.array_equal(points.offsets, output_las.header.offsets):
                        points.change_scaling(
                            scales=output_las.header.scales,
                            offsets=output_las.header.offsets,
                        )
                    # Reorder attributes if required.
                    if reorder_dimensions:
                        reordered = laspy.ScaleAwarePointRecord.zeros(
                            len(points), header=output_las.header
                        )
                        for dimension_name in output_format.dimension_names:
                            reordered[dimension_name] = points[dimension_name]
                        points = reordered
                    output_las.append_points(points)
        else:
            # The first tile defines the output format.
            header = writable_las_header(input_las.header)
            with laspy.open(output_file, "w", header=header) as output_las:
                for points in input_las.chunk_iterator(chunk_size):
                    output_las.write_points(points)
                write_projection_evlrs(output_las)


def save_tile_state(path, state):
    """Atomically save progress after an output append has been closed."""

    # First write a temporary state file.
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temporary.replace(path)


def output_point_count(path):
    """Read the persisted point count without loading point data."""

    # A missing file has a point count of zero.
    if not Path(path).exists():
        return 0
    with laspy.open(path) as las_file:
        return int(las_file.header.point_count)


def process_tiles(input_file, output_file, process, settings, buffer=0.0, *, operation_settings=None):
    """Process tiles with resumable per-tile outputs and an atomic final merge."""

    # DEFAULT PARAMETER: The tile buffer is 0.0.
    # Separate intermediate and completed tile results.
    output_file = Path(output_file)
    workspace = Path(output_file).parent / "_tiles" / f"{Path(output_file).stem}_{process.__name__}"
    state_file = workspace / "progress.json"
    raw_dir = workspace / "raw"
    core_dir = workspace / "core"
    completed_dir = workspace / "completed"
    # Derive a readable name for the progress display.
    step = process.__name__.replace("_tile", "").replace("_", " ")
    completed_successfully = False
    # Store the input and tile settings for continuation.
    input_path = Path(input_file).resolve()
    input_stat = input_path.stat()
    resume_signature = {
        "input_file": str(input_path),
        "input_size": input_stat.st_size,
        "input_mtime_ns": input_stat.st_mtime_ns,
        "grid": list(settings["_grid"]),
        "buffer": float(buffer),
        "operation_settings": json.dumps(operation_settings, sort_keys=True),
    }
    try:
        # Continue a previous run or create new tiles.
        state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
        if (
            state.get("format_version") == 3
            and not state.get("finished")
            and all(state.get(key) == value for key, value in resume_signature.items())
        ):
            # Restore the tile coordinates from the state file.
            tile_keys = [tuple(key) for key in state["tile_keys"]]
            completed = {tuple(key) for key in state["completed"]}
            # Each completed non-empty tile must have an output file.
            missing_outputs = [
                key
                for key in completed
                if str(key[0]) + "," + str(key[1]) in state["nonempty"]
                and not (completed_dir / f"tile_{key[0]}_{key[1]}.las").exists()
            ]
            if missing_outputs:
                raise ValueError(
                    f"Cannot safely resume {output_file}: {len(missing_outputs)} "
                    "completed tile outputs are missing. Remove the workspace and "
                    "partial output to restart this step."
                )
            # Rebuild the paths of the input tiles.
            tiles = {
                key: workspace / "input" / f"tile_{key[0]}_{key[1]}.las"
                for key in tile_keys
            }
            tqdm.write(f"Resuming {step}: {len(completed)}/{len(tile_keys)} tiles completed")
        else:
            # Split the input and create a new state file.
            shutil.rmtree(workspace, ignore_errors=True)
            raw_dir.mkdir(parents=True)
            core_dir.mkdir()
            tiles, core_tiles = split_las(input_file, workspace / "input", settings, buffer)
            tile_keys = sorted(core_tiles)
            completed = set()
            state = {
                **resume_signature,
                "format_version": 3,
                "tile_keys": [list(key) for key in tile_keys],
                "completed": [],
                "nonempty": [],
            }
            save_tile_state(state_file, state)

        # Create missing output folders.
        raw_dir.mkdir(parents=True, exist_ok=True)
        core_dir.mkdir(parents=True, exist_ok=True)
        completed_dir.mkdir(parents=True, exist_ok=True)
        # Process all unfinished tiles.
        for key in tqdm(tile_keys, desc=f"Processing {step}", unit="tile"):
            if key in completed:
                continue
            raw_output = raw_dir / f"tile_{key[0]}_{key[1]}.las"
            core_output = core_dir / raw_output.name
            raw_output.unlink(missing_ok=True)
            core_output.unlink(missing_ok=True)
            # Process the buffered tile and then remove the buffer.
            process(tiles[key], raw_output)
            if crop_tile(raw_output, core_output, key, settings):
                completed_output = completed_dir / core_output.name
                core_output.replace(completed_output)
                state["nonempty"].append(f"{key[0]},{key[1]}")

            # Store progress before removing intermediate files.
            completed.add(key)
            state["completed"] = [list(item) for item in sorted(completed)]
            save_tile_state(state_file, state)
            Path(tiles[key]).unlink(missing_ok=True)
            raw_output.unlink(missing_ok=True)
            core_output.unlink(missing_ok=True)

        # Collect the completed non-empty tile outputs.
        completed_outputs = [
            completed_dir / f"tile_{key[0]}_{key[1]}.las"
            for key in tile_keys
            if f"{key[0]},{key[1]}" in state["nonempty"]
        ]
        if not completed_outputs:
            raise ValueError(f"Processing {step} produced only empty tiles")
        merge_las(
            completed_outputs,
            output_file,
            # DEFAULT PARAMETER: Merge 1,000,000 points per chunk.
            int(settings.get("chunk_size", 1_000_000)),
        )
        if settings.get("keep_tiles", False):
            state["finished"] = True
            save_tile_state(state_file, state)
        completed_successfully = True
    finally:
        # After an error, keep tiles for the next run.
        if completed_successfully and not settings.get("keep_tiles", False):
            shutil.rmtree(workspace, ignore_errors=True)


def process_tile_pairs(
    reference_file, changed_file, output_file, process, settings, buffer=0.0, *, include_unmatched=False
):
    """Process buffered tile pairs, with None for missing changed tiles when requested."""

    # DEFAULT PARAMETER: The tile buffer is 0.0.
    # Create new tiles for each pair.
    workspace = Path(output_file).parent / "_tiles" / f"{Path(output_file).stem}_{process.__name__}"
    shutil.rmtree(workspace, ignore_errors=True)
    raw_dir = workspace / "raw"
    core_dir = workspace / "core"
    raw_dir.mkdir(parents=True)
    core_dir.mkdir()
    outputs = []
    step = process.__name__.replace("_tile", "").replace("_", " ")
    try:
        # Split both epochs with the same grid and buffer.
        reference_tiles, core_tiles = split_las(reference_file, workspace / "reference", settings, buffer)
        changed_tiles, _ = split_las(changed_file, workspace / "changed", settings, buffer)
        tile_keys = sorted(core_tiles if include_unmatched else core_tiles & changed_tiles.keys())
        for key in tqdm(tile_keys, desc=f"Processing {step}", unit="tile"):
            raw_output = raw_dir / f"tile_{key[0]}_{key[1]}.las"
            core_output = core_dir / raw_output.name
            # Process both buffered tiles and then remove the buffer.
            process(reference_tiles[key], changed_tiles.get(key), raw_output)
            if crop_tile(raw_output, core_output, key, settings):
                outputs.append(core_output)
        if not outputs:
            raise ValueError(f"Processing {step} produced only empty tiles")
        # DEFAULT PARAMETER: Merge 1,000,000 points per chunk.
        merge_las(outputs, output_file, int(settings.get("chunk_size", 1_000_000)))
    finally:
        if not settings.get("keep_tiles", False):
            shutil.rmtree(workspace, ignore_errors=True)


def dimension_std(input_file, dimension, chunk_size=1_000_000):
    """Calculate a NaN-aware standard deviation without loading the file."""

    # DEFAULT PARAMETER: Read 1,000,000 points per chunk.
    # Compute the required sums without storing all values.
    values_sum = squared_sum = 0.0
    count = 0
    with laspy.open(input_file) as input_las:
        total = input_las.header.point_count
        with tqdm(total=total, desc="Computing registration error", unit="points", unit_scale=True) as progress:
            for points in input_las.chunk_iterator(chunk_size):
                # Ignore NaN and infinite values.
                values = np.asarray(points[dimension], dtype=float)
                values = values[np.isfinite(values)]
                values_sum += values.sum()
                squared_sum += np.square(values).sum()
                count += values.size
                progress.update(len(points))
    if count == 0:
        return np.nan
    # Avoid a negative variance caused by rounding.
    variance = squared_sum / count - (values_sum / count) ** 2
    return np.sqrt(max(variance, 0.0))
