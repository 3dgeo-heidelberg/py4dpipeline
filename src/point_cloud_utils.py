
import laspy
import numpy as np
import py4dgeo
import re
from pathlib import Path
from helpers import save_vapc
from tiling import merge_las, process_tile_pairs, process_tiles, resolve_tiling, validate_voxel_grid

# Disable details to keep the output clear.
py4dgeo.enable_trace(False)
py4dgeo.enable_timeit(False)


def filter_scalar_additional_dimensions(input_files, dimensions):
    """Keep dimensions that exist as scalar values in every input LAS file."""

    # Remove attributes that are not scalar values in all files.
    scalar_dimensions = set(dimensions)
    for input_file in input_files:
        with laspy.open(input_file) as las_file:
            available = {
                dimension.name
                for dimension in las_file.header.point_format.dimensions
                if dimension.num_elements == 1
            }
        scalar_dimensions.intersection_update(available)
        if not scalar_dimensions:
            break

    # Keep the original attribute names and order.
    return {
        column_id: column_name
        for column_id, column_name in dimensions.items()
        if column_id in scalar_dimensions
    }


def find_common_additional_dimensions(input_files: list):
    """Find shared LAS dimensions populated within each file's first chunk."""

    # Start the comparison with the first file.
    common_dimensions = None
    for input_file in input_files:
        # Only consider scalar LAS attributes.
        with laspy.open(input_file) as las_file:
            current_dimensions = {
                dimension.name
                for dimension in las_file.header.point_format.dimensions
                if dimension.num_elements == 1
            }
            current_dimensions.difference_update({"X", "Y", "Z", "ExtraBytes"})

            if common_dimensions is not None:
                current_dimensions.intersection_update(common_dimensions)

            if not current_dimensions:
                common_dimensions = set()
                break

            # Check the first chunk for attributes with valid values.
            # DEFAULT PARAMETER: Inspect the first 1,000,000 points.
            unresolved_dimensions = set(current_dimensions)
            populated_dimensions = set()
            for points_chunk in las_file.chunk_iterator(1_000_000):
                for dim in tuple(unresolved_dimensions):
                    values = np.asarray(points_chunk[dim])
                    if values.size == 0:
                        continue
                    if values.dtype.kind in ("f", "c"):
                        has_values = np.any(np.isfinite(values) & (values != 0))
                    else:
                        has_values = np.any(values)
                    if has_values:
                        populated_dimensions.add(dim)
                        unresolved_dimensions.remove(dim)
                break

            # Keep populated attributes that occur in all files.
            if common_dimensions is None:
                common_dimensions = populated_dimensions
            else:
                common_dimensions.intersection_update(populated_dimensions)

            if not common_dimensions:
                break

    if common_dimensions is None:
        common_dimensions = set()

    # Sort the attributes to obtain the same order in each run.
    dimension_dict = {dim: dim for dim in sorted(common_dimensions)}
    return dimension_dict


def merge_point_clouds(input_files: list, output_file:str, settings: dict = None, additional_dimensions: dict = None):
    """Merge several scans into one point cloud while retaining shared attributes."""

    settings = settings or {}
    if not input_files:
        raise ValueError("Please provide at least one point cloud to merge.")

    # Derive point source IDs from filenames if a pattern is provided.
    ids = []
    if "add_id" in settings:
        id_name = settings["add_id"]
        if "XXX" not in id_name:
            raise ValueError("The 'add_id' pattern must include 'XXX' as numeric placeholder.")
        prefix, suffix = id_name.split("XXX", 1)
        id_pattern = re.compile(rf"{re.escape(prefix)}(\d+){re.escape(suffix)}")
        for filename in input_files:
            match = id_pattern.search(str(filename))
            if match is None:
                raise ValueError(f"Could not extract ID from filename: {filename}")
            else:
                id_value = int(match.group(1))
            ids.append(id_value)
    else:
        # DEFAULT PARAMETER: Without a pattern, the input order defines the ID.
        ids = list(range(len(input_files)))

    # DEFAULT PARAMETER: Merge 1,000,000 points per chunk.
    merge_las(
        input_files,
        output_file,
        chunk_size=int(settings.get("chunk_size", 1_000_000)),
        source_ids=ids,
    )

def subsample_point_cloud(
    input_file: str,
    output_file: str,
    settings: dict,
    additional_dimensions: dict = None,
    tiling_settings: dict = None,
):
    """Reduce point density with configurable voxel-based spatial subsampling."""

    # Replace missing settings with empty dictionaries.
    settings = settings or {}
    additional_dimensions = additional_dimensions or {}
    if "voxel_size" not in settings:
        raise ValueError("Please provide a voxel size for subsampling.")

    # Check the selected subsampling method.
    supported_methods = ["closest_to_centroids", "closest_to_voxel_centers", "centroid", "voxel_center"]
    subsampling_method = settings.get("subsampling_method")
    if subsampling_method is None:
        # DEFAULT PARAMETER: Keep the point closest to each voxel centroid.
        print("No subsampling method provided, using 'closest_to_centroids' as default.")
        subsampling_method = "closest_to_centroids"
    elif subsampling_method not in supported_methods:
        raise ValueError(f"Unsupported subsampling method '{subsampling_method}'. Supported methods: {supported_methods}")

    # Decide on tiling before loading the point cloud.
    if tiling_settings:
        # DEFAULT PARAMETER: Subsampling uses a memory factor of 8.0.
        tiling_settings = resolve_tiling(
            tiling_settings,
            [input_file],
            tiling_settings.get("memory_factor", 8.0),
            f"Subsampling {Path(input_file).name}",
    )

    def subsample(infile, outfile):
        with laspy.open(infile) as input_las:
            source_header = input_las.header
        epoch = py4dgeo.read_from_las(infile, additional_dimensions=additional_dimensions)
        vp = py4dgeo.Vapc(epoch, voxel_size=settings["voxel_size"])
        save_vapc(
            vp.reduce_to_feature(subsampling_method),
            outfile,
            source_header=source_header,
        )

    # The tile grid must align with the voxel grid.
    if tiling_settings and tiling_settings.get("enabled", False):
        validate_voxel_grid(tiling_settings, settings["voxel_size"])
        return process_tiles(
            input_file, output_file, subsample, tiling_settings,
            operation_settings=(settings["voxel_size"], subsampling_method, additional_dimensions),
        )
    return subsample(input_file, output_file)


def _mask_buffer_size(settings):
    """Return a validated cubic mask buffer measured in whole voxels."""

    value = (settings or {}).get("buffer_size", 0)
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Mask buffer_size must be a non-negative integer")
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        raise ValueError("Mask buffer_size must be a non-negative integer")
    if (
        not np.isfinite(numeric_value)
        or numeric_value < 0
        or not numeric_value.is_integer()
    ):
        raise ValueError("Mask buffer_size must be a non-negative integer")
    return int(numeric_value)


def _expand_voxel_indices(voxel_indices, buffer_size):
    """Expand unique occupied voxels by a cubic buffer in all directions."""

    voxel_indices = np.asarray(voxel_indices, dtype=np.int64)
    if voxel_indices.ndim != 2 or voxel_indices.shape[1] != 3:
        raise ValueError("Voxel indices must have shape (N, 3)")
    occupied_voxels = np.unique(voxel_indices, axis=0)
    if occupied_voxels.size == 0 or buffer_size == 0:
        return occupied_voxels

    # Match VAPC's compute_voxel_buffer semantics: a buffer of one adds all
    # 26 neighboring voxels, including diagonal neighbors.
    offsets = np.arange(-buffer_size, buffer_size + 1, dtype=np.int64)
    offset_grid = np.stack(
        np.meshgrid(offsets, offsets, offsets, indexing="ij"), axis=-1
    ).reshape(-1, 3)
    expanded_voxels = (
        occupied_voxels[:, None, :] + offset_grid[None, :, :]
    ).reshape(-1, 3)
    return np.unique(expanded_voxels, axis=0)


def mask_point_cloud(input_file:str, 
                     mask_file:str, 
                     output_file:str, 
                     settings: dict = None, 
                     additional_dimensions: dict = None,
                     tiling_settings: dict = None):
    """Select points from a cloud using the occupied voxels of a mask cloud."""

    # Replace missing settings with empty dictionaries.
    settings = settings or {}
    additional_dimensions = additional_dimensions or {}
    try:
        voxel_size = float(settings["voxel_size"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("Masking requires a positive settings.voxel_size")
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("Masking requires a positive settings.voxel_size")
    buffer_size = _mask_buffer_size(settings)
    if tiling_settings:
        # DEFAULT PARAMETER: Masking uses a memory factor of 8.0.
        tiling_settings = resolve_tiling(
            tiling_settings,
            [input_file, mask_file],
            tiling_settings.get("memory_factor", 8.0),
            f"Masking {Path(input_file).name}",
        )
    def mask(infile, current_mask, outfile):
        # Keep the input point format and its additional attributes.
        with laspy.open(infile) as input_las:
            source_header = input_las.header
        epoch_in = py4dgeo.read_from_las(infile, additional_dimensions=additional_dimensions)
        epoch_mask = py4dgeo.read_from_las(current_mask)
        # A shared origin guarantees that both point clouds use identical voxel
        # indices, including when the operation is split into tiles. Pass a
        # list because py4dgeo's constructor evaluates ``origin`` as a Boolean.
        voxel_origin = [0.0, 0.0, 0.0]
        vp_in = py4dgeo.Vapc(
            epoch=epoch_in, voxel_size=voxel_size, origin=voxel_origin
        )
        vp_mask = py4dgeo.Vapc(
            epoch=epoch_mask, voxel_size=voxel_size, origin=voxel_origin
        )

        if buffer_size:
            # Reduce the mask to unique occupied voxels and expand that set by
            # the requested number of voxels in X, Y, and Z.
            mask_voxel_indices = _expand_voxel_indices(
                vp_mask.compute_voxel_indices(), buffer_size
            )
            # Build a normal py4dgeo mask containing one point at each expanded
            # voxel centre. No standalone VAPC dependency or mutation of
            # py4dgeo's internal voxel arrays is needed.
            mask_voxel_centres = (
                mask_voxel_indices.astype(float) * voxel_size
                + np.asarray(voxel_origin)
                + voxel_size / 2
            )
            vp_mask = py4dgeo.Vapc(
                epoch=py4dgeo.Epoch(cloud=mask_voxel_centres),
                voxel_size=voxel_size,
                origin=voxel_origin,
            )

        # Keep input points in occupied (possibly expanded) mask voxels.
        vp_in.select_by_mask(vapc_mask=vp_mask, overwrite=True)
        if len(vp_in.epoch.cloud) == 0:
            raise ValueError(
                f"Masking '{Path(infile).name}' with "
                f"'{Path(current_mask).name}' selected zero points "
                f"(voxel_size={voxel_size}, buffer_size={buffer_size}). "
                "Check that the "
                f"point cloud still overlaps the mask and that the preceding "
                f"registration transformation is valid."
            )
        save_vapc(vp_in, outfile, source_header=source_header)

    # For large data, process matching tiles.
    if tiling_settings and tiling_settings.get("enabled", False):
        validate_voxel_grid(tiling_settings, voxel_size)
        # A spatial mask buffer needs at least the same physical overlap in the
        # tile splitter so mask voxels outside a tile can expand into its core.
        tile_buffer = max(
            float(tiling_settings.get("buffer", 0.0)),
            buffer_size * voxel_size,
        )
        return process_tile_pairs(
            input_file,
            mask_file,
            output_file,
            mask,
            tiling_settings,
            # DEFAULT PARAMETER: The mask tile buffer is 0.0.
            buffer=tile_buffer,
        )

    # Without tiling, process the complete cloud.
    return mask(input_file, mask_file, output_file)
