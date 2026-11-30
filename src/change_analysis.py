import laspy
import py4dgeo
import numpy as np
from pathlib import Path
from helpers import save_vapc
from tiling import dimension_std, process_tile_pairs, resolve_tiling, validate_voxel_grid

# Disable details to keep the output clear.
py4dgeo.enable_trace(False)
py4dgeo.enable_timeit(False)


def m3c2_buffer(settings):
    """Return a conservative tile buffer for M3C2 neighborhoods."""

    # DEFAULT PARAMETER: Missing neighborhood sizes add no buffer (0).
    values = [settings.get("cyl_radius", 0), settings.get("max_distance", 0)]
    values.extend(settings.get("normal_radii", []))
    return max(map(float, values))

def compute_change(method:str, 
                   reference_file:str, 
                   changed_file:str, 
                   reference_file_annotated_by_change:str, 
                   settings: dict, 
                   additional_dimensions: dict = None,
                   tiling_settings: dict = None,
                   reference_additional_dimensions: dict = None,
                   changed_additional_dimensions: dict = None):
    """Compute point cloud change and save the resulting attributes."""

    method = (method or "").lower().strip().replace("-", "_").replace(" ", "_")
    method = {
        "cloud_to_cloud": "c2c",
        "nn": "c2c",
        "nearest_neighbor": "c2c",
        "nearest_neighbour": "c2c",
        "occupancy": "delta_vapc",
    }.get(method, method)
    if method not in ("m3c2", "c2c", "delta_vapc"):
        raise NotImplementedError(f"Method {method} not implemented yet.")

    # Use separate attributes only if they are provided for each epoch.
    reference_additional_dimensions = (
        additional_dimensions or {}
        if reference_additional_dimensions is None
        else reference_additional_dimensions
    )
    changed_additional_dimensions = (
        additional_dimensions or {}
        if changed_additional_dimensions is None
        else changed_additional_dimensions
    )

    def compute_change_tile(current_reference, current_changed, current_output):
        # Copy the settings before adapting them for the selected method.
        current_settings = dict(settings or {})
        # Use the point format and CRS of the reference cloud for the output.
        with laspy.open(current_reference) as reference_las:
            source_header = reference_las.header

        # Load both epochs and their additional attributes.
        reference_epoch = py4dgeo.read_from_las(current_reference, additional_dimensions=reference_additional_dimensions)
        changed_epoch = None
        if current_changed is not None:
            changed_epoch = py4dgeo.read_from_las(current_changed, additional_dimensions=changed_additional_dimensions)

        if method == "delta_vapc":
            result = run_occupancy_difference(
                reference_epoch,
                changed_epoch,
                current_settings,
            )
            save_vapc(result, current_output, source_header=source_header)
            return

        # Reduce the reference cloud to obtain the core points.
        if "core_point_spacing" in current_settings:
            corepoint_spacing = float(current_settings.pop("core_point_spacing"))
            vp = py4dgeo.Vapc(reference_epoch, voxel_size=corepoint_spacing)
            vp_reduced = vp.reduce_to_feature("closest_to_centroids")
        else:
            # DEFAULT PARAMETER: 99.51 is unused because no reduction follows.
            vp_reduced = py4dgeo.Vapc(reference_epoch, voxel_size=99.51)

        corepoints = vp_reduced.epoch.cloud
        if method == "m3c2":
            m3c2, distances, uncertainties = run_m3c2(
                reference_epoch,
                changed_epoch,
                corepoints,
                current_settings,
            )
            directions = m3c2.directions()
            attributes_to_save = {
                "distance": distances,
                "significant": np.abs(distances) >= uncertainties["lodetection"],
                # "lodetection": uncertainties["lodetection"],
                # "spread1": uncertainties["spread1"],
                # "spread2": uncertainties["spread2"],
                # "num_points1": uncertainties["num_samples1"],
                # "num_points2": uncertainties["num_samples2"],
                # "normal_x": directions[:, 0],
                # "normal_y": directions[:, 1],
                # "normal_z": directions[:, 2],
                # "normal_radius": m3c2.directions_radii(),
            }
        else:
            if changed_epoch is None:
                distances = np.full(len(corepoints), np.nan)
            else:
                distances = run_c2c(
                    reference_epoch,
                    changed_epoch,
                    corepoints,
                    current_settings,
                )
            attributes_to_save = {"distance": distances}

        # Add the results as attributes to the core points.
        vp_reduced.out= attributes_to_save
        save_vapc(vp_reduced, current_output, source_header=source_header)

    # Decide on tiling from the input size and available memory.
    settings = dict(settings or {})
    if tiling_settings:
        # DEFAULT PARAMETER: Change analysis uses a memory factor of 20.0.
        tiling_settings = resolve_tiling(
            tiling_settings,
            [reference_file, changed_file],
            tiling_settings.get("memory_factor", 20.0),
            f"Change analysis {Path(changed_file).name}",
        )

    # For large data, process matching tiles from both epochs.
    if tiling_settings and tiling_settings.get("enabled", False):
        if method == "delta_vapc":
            raise ValueError(
                "Tile-wise delta_vapc is not supported because unmatched tiles "
                "are required for occupancy change. Disable tiling for this stage."
            )
        if "core_point_spacing" in settings:
            validate_voxel_grid(tiling_settings, settings["core_point_spacing"])
        # DEFAULT PARAMETER: The method search distance defines the tile buffer.
        buffer = float(tiling_settings.get("buffer", m3c2_buffer(settings)))
        if method == "c2c":
            max_distance = float(settings.get("max_distance", np.inf))
            if not np.isfinite(max_distance) or max_distance < 0:
                raise ValueError("Tile-wise c2c requires a finite, non-negative settings.max_distance")
            required_buffer = max_distance
            if settings.get("correspondence_filter") == "mutual_nearest_neighbors":
                # Include reverse-match competitors and the full voxels used to select them.
                required_buffer = 2 * max_distance + float(settings.get("core_point_spacing", 0))
            buffer = max(buffer, required_buffer)
        return process_tile_pairs(
            reference_file,
            changed_file,
            reference_file_annotated_by_change,
            compute_change_tile,
            tiling_settings,
            buffer=buffer,
            include_unmatched=method == "c2c",
        )

    # For small data, process both complete clouds.
    return compute_change_tile(reference_file, changed_file, reference_file_annotated_by_change)

def compute_registration_error(method:str, 
                   reference_file:str, 
                   changed_file:str, 
                   reference_file_annotated_by_change:str, 
                   settings: dict, 
                   additional_dimensions: dict = None,
                   tiling_settings: dict = None,
                   reference_additional_dimensions: dict = None,
                   changed_additional_dimensions: dict = None):
    """Estimate registration uncertainty from M3C2 distances in stable areas."""

    # Apply M3C2 to point clouds from stable areas.
    compute_change(
        method=method,
        reference_file=reference_file,
        changed_file=changed_file,
        reference_file_annotated_by_change=reference_file_annotated_by_change,
        settings=settings,
        additional_dimensions=additional_dimensions,
        reference_additional_dimensions=reference_additional_dimensions,
        changed_additional_dimensions=changed_additional_dimensions,
        tiling_settings=tiling_settings,
    )

    # The distance spread is used as registration error.
    registration_error = dimension_std(reference_file_annotated_by_change, "distance")
    print(
        f"Registration error based on point distances in stable parts is {registration_error:.3f} m."
    )
    return registration_error


def run_m3c2(reference_epoch, changed_epoch, corepoints, settings):
    m3c2 = py4dgeo.M3C2(
        epochs=(reference_epoch, changed_epoch),
        corepoints=corepoints,
        **settings,
    )
    distances, uncertainties = m3c2.run()
    return m3c2, distances, uncertainties

def run_c2c(reference_epoch, changed_epoch, corepoints, settings):
    c2c = py4dgeo.C2C(
        epochs=(reference_epoch, changed_epoch),
        corepoints=corepoints,
        **settings,
    )
    distances = c2c.run()
    return distances

def run_occupancy_difference(reference_epoch, changed_epoch, settings):
    if "voxel_size" not in settings:
        raise ValueError("delta_vapc requires settings.voxel_size")
    voxel_size = settings["voxel_size"]
    voxel_reference = py4dgeo.Vapc(reference_epoch, voxel_size=voxel_size)
    voxel_changed = py4dgeo.Vapc(changed_epoch, voxel_size=voxel_size)
    return voxel_reference.delta_vapc(voxel_changed)
