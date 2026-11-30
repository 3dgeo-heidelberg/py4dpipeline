import math
import os
from pathlib import Path
from helpers import add_configuration_stage, run_configured_stage


def validate_registration_transformation(transformation, stage):
    """Reject malformed or non-finite registration transformations."""

    # A valid transformation is a 4 x 4 matrix.
    shape = getattr(transformation, "shape", None)
    if shape != (4, 4):
        raise ValueError(
            f"Registration stage '{stage}' returned a transformation with "
            f"shape {shape}; expected (4, 4)."
        )
    #Reject transformations with invalid values.
    if not all(
        math.isfinite(float(value))
        for row in transformation
        for value in row
    ):
        raise ValueError(
            f"Registration stage '{stage}' returned a transformation containing "
            f"NaN or infinite values. The selected points or surface normals "
            f"likely do not constrain this registration method sufficiently."
        )
    return transformation


def compose_registration_transformations(cumulative, residual):
    """Compose a new residual transform after the existing transformation."""

    # Check both transformations before combining them.
    validate_registration_transformation(cumulative, "cumulative")
    validate_registration_transformation(residual, "residual")
    return residual @ cumulative


def register_point_clouds(
    method: str,
    reference_file: str,
    to_be_registered_file: str,
    settings: dict,
    additional_dimensions: dict = None,
    output_dir: str = None,
    tiling_settings: dict = None,
    reference_additional_dimensions: dict = None,
    moving_additional_dimensions: dict = None,
):
    """Estimate one ICP transformation that aligns a moving cloud to a reference."""

    # Load these libraries only when registration is used.
    import numpy as np
    import py4dgeo
    from tiling import resolve_tiling

    # Disable details to keep the output clear.
    py4dgeo.enable_trace(False)
    py4dgeo.enable_timeit(False)

    # Copy the settings before adapting them.
    settings = dict(settings or {})

    # Use separate attributes only if they are provided for each epoch.
    reference_additional_dimensions = (
        additional_dimensions
        if reference_additional_dimensions is None
        else reference_additional_dimensions
    )
    moving_additional_dimensions = (
        additional_dimensions
        if moving_additional_dimensions is None
        else moving_additional_dimensions
    )
    corepoint_spacing = settings.pop("core_point_spacing", None)
    reference_input = reference_file
    moving_input = to_be_registered_file

    # Decide on tiling from both input clouds.
    if tiling_settings:
        # DEFAULT PARAMETER: Registration uses a memory factor of 12.0.
        tiling_settings = resolve_tiling(
            tiling_settings,
            [reference_file, to_be_registered_file],
            tiling_settings.get("memory_factor", 12.0),
            f"Registration {Path(to_be_registered_file).name}",
        )

    # For tiled registration, first reduce both point clouds.
    if tiling_settings and tiling_settings.get("enabled", False):
        if corepoint_spacing is None:
            raise ValueError("Tile-wise registration requires core_point_spacing")
        from point_cloud_utils import subsample_point_cloud
        reference_input = Path(output_dir) / "reference_reduced.las"
        moving_input = Path(output_dir) / "moving_reduced.las"
        # DEFAULT PARAMETER: Keep the point closest to each voxel centroid.
        reduction = {"voxel_size": corepoint_spacing, "subsampling_method": "closest_to_centroids"}
        subsample_point_cloud(reference_file, reference_input, reduction, reference_additional_dimensions, tiling_settings)
        subsample_point_cloud(to_be_registered_file, moving_input, reduction, moving_additional_dimensions, tiling_settings)

    # Load the complete or reduced point clouds.
    reference_epoch = py4dgeo.read_from_las(reference_input, additional_dimensions=reference_additional_dimensions)
    to_be_registered_epoch = py4dgeo.read_from_las(moving_input, additional_dimensions=moving_additional_dimensions)
    # Center both epochs on the mean of the reference epoch.
    reduction_point = reference_epoch.cloud.mean(axis=0)
    reference_epoch = py4dgeo.Epoch(
        reference_epoch.cloud - reduction_point,
        additional_dimensions=reference_epoch.additional_dimensions,
    )
    to_be_registered_epoch = py4dgeo.Epoch(
        to_be_registered_epoch.cloud - reduction_point,
        additional_dimensions=to_be_registered_epoch.additional_dimensions,
    )

    # Without tiling, reduce both clouds to the core point spacing.
    if corepoint_spacing is not None and not (tiling_settings and tiling_settings.get("enabled", False)):
        corepoint_spacing = float(corepoint_spacing)
        if not np.isfinite(corepoint_spacing) or corepoint_spacing <= 0:
            raise ValueError(f"Invalid core_point_spacing: {corepoint_spacing}")
        vp_reference = py4dgeo.Vapc(reference_epoch,voxel_size=corepoint_spacing)
        reference_reduced = vp_reference.reduce_to_feature("closest_to_centroids")
        # Release the full reference cloud and voxel data before reducing the moving cloud.
        del vp_reference, reference_epoch
        vp_to_be_registered = py4dgeo.Vapc(to_be_registered_epoch,voxel_size=corepoint_spacing)
        to_be_registered_reduced = vp_to_be_registered.reduce_to_feature("closest_to_centroids")
        # ICP only needs the reduced clouds from here on.
        del vp_to_be_registered, to_be_registered_epoch
    else:
        # DEFAULT PARAMETER: 99.51 is unused because no reduction follows.
        reference_reduced = py4dgeo.Vapc(reference_epoch, voxel_size=99.51)
        to_be_registered_reduced = py4dgeo.Vapc(to_be_registered_epoch, voxel_size=99.51)

    # Apply the selected ICP method.
    if method == "icp":
        trafo = py4dgeo.iterative_closest_point(
            reference_epoch = reference_reduced.epoch,
            epoch = to_be_registered_reduced.epoch,
            **settings)
    elif method == "icp_with_stable_areas":
        # DEFAULT PARAMETER: The normal radius is 1.
        normal_radius = settings.pop("normal_radius", 1)
        reference_reduced.epoch.calculate_normals(radius=normal_radius)
        to_be_registered_reduced.epoch.calculate_normals(radius=normal_radius)
        trafo = py4dgeo.icp_with_stable_areas(
            reference_epoch = reference_reduced.epoch,
            epoch = to_be_registered_reduced.epoch,
            **settings)
    elif method == "point_to_plane_icp":
        # DEFAULT PARAMETER: The normal radius is 1.
        normal_radius = settings.pop("normal_radius", 1)
        reference_reduced.epoch.calculate_normals(radius=normal_radius)
        to_be_registered_reduced.epoch.calculate_normals(radius=normal_radius)
        trafo = py4dgeo.point_to_plane_icp(
            reference_epoch = reference_reduced.epoch,
            epoch = to_be_registered_reduced.epoch,
            **settings)
    else: 
        raise NotImplementedError(f"Method {method} not implemented yet.")

    # Convert the result back to the original coordinate system.
    trafo = centered_to_absolute_matrix(trafo.affine_transformation, reduction_point)
    return trafo

def centered_to_absolute_matrix(T_centered, reduction_point):
    """Convert a transformation from centered coordinates to absolute coordinates."""

    import numpy as np

    # Account for the earlier shift to the reference center.
    to_centered = np.eye(4)
    to_centered[:3, 3] = -reduction_point

    to_absolute = np.eye(4)
    to_absolute[:3, 3] = reduction_point

    return to_absolute @ T_centered @ to_centered

def do_multi_scale_registration(
    methods: list,
    reference_file: str,
    to_be_registered_file: str,
    output_dir: str,    
    settings: list,
    additional_dimensions: dict = None,
    keep_intermediate_files: bool = False,
    tiling_settings: list = None,
    reference_additional_dimensions: dict = None,
    moving_additional_dimensions: dict = None,
    mask_file: str = None,
    mask_configs: list = None,
    mask_tiling_settings: list = None,
    stage_names: list = None,
):
    """Run coarse-to-fine registration stages and return their cumulative transform."""

    # Store each transformation and use one intermediate point cloud.
    trafos = []
    original_to_be_registered_file = Path(to_be_registered_file)
    output_dir = Path(output_dir)
    to_be_registered_file_intermediate = original_to_be_registered_file
    intermediate_file = output_dir / (
        f"{original_to_be_registered_file.stem}_registration_intermediate"
        f"{original_to_be_registered_file.suffix}"
    )
    cumulative_trafo = None
    # Combine each method with its settings.
    registration_steps = list(zip(methods, settings))
    for index, (method, setting) in enumerate(registration_steps):
        # Use the JSON key so diagnostics point to the relevant settings.
        if stage_names and index < len(stage_names):
            stage_key = f"register_epochs.registration_stages.{stage_names[index]}"
        else:
            stage_key = f"registration stage {index + 1} ({method})"
        # Select tiling and mask settings for the current stage.
        current_tiling = tiling_settings[index] if tiling_settings else None
        current_reference_file = reference_file
        current_moving_file = to_be_registered_file_intermediate
        mask_config = mask_configs[index] if mask_configs else {}
        current_mask_file = mask_config.get("path", mask_file)
        use_mask = bool(mask_config.get("use", current_mask_file is not None))
        # The mask limits both epochs to the same stable area.
        if use_mask:
            if not current_mask_file:
                error = ValueError(
                    "Registration mask is enabled, but no mask path was provided"
                )
                raise add_configuration_stage(error, stage_key)
            from point_cloud_utils import mask_point_cloud

            mask_settings = dict(mask_config.get("settings", {}))
            if "voxel_size" not in mask_settings:
                error = ValueError("Each registration mask requires settings.voxel_size")
                raise add_configuration_stage(error, stage_key)
            mask_tiling = (
                mask_tiling_settings[index]
                if mask_tiling_settings
                else mask_config.get("tiling")
            )
            masked_reference = output_dir / f"reference_masked_{index:02d}.las"
            masked_moving = output_dir / f"moving_masked_{index:02d}.las"
            run_configured_stage(
                stage_key,
                mask_point_cloud,
                reference_file,
                current_mask_file,
                masked_reference,
                mask_settings,
                reference_additional_dimensions,
                mask_tiling,
            )
            run_configured_stage(
                stage_key,
                mask_point_cloud,
                to_be_registered_file_intermediate,
                current_mask_file,
                masked_moving,
                mask_settings,
                moving_additional_dimensions,
                mask_tiling,
            )
            current_reference_file = masked_reference
            current_moving_file = masked_moving

        # Estimate the transformation for this scale.
        trafo = run_configured_stage(
            stage_key,
            register_point_clouds,
            method=method,
            reference_file=current_reference_file,
            to_be_registered_file=current_moving_file,
            settings=setting,
            additional_dimensions=additional_dimensions,
            reference_additional_dimensions=reference_additional_dimensions,
            moving_additional_dimensions=moving_additional_dimensions,
            output_dir=output_dir,
            tiling_settings=current_tiling,
        )
        trafo = run_configured_stage(
            stage_key,
            validate_registration_transformation,
            trafo,
            stage_key,
        )

        # Remove the previous intermediate point cloud.
        if to_be_registered_file_intermediate != original_to_be_registered_file and not keep_intermediate_files:
            # The original point cloud is never removed here.
            os.remove(to_be_registered_file_intermediate)
        # Combine the new and previous transformations.
        trafos.append(trafo)
        if cumulative_trafo is None:
            cumulative_trafo = trafo
        else:
            cumulative_trafo = compose_registration_transformations(
                cumulative_trafo, trafo
            )

        # The last stage needs no further intermediate point cloud.
        if index == len(registration_steps) - 1:
            break

        # Prepare the moving point cloud for the next stage.
        to_be_registered_file_intermediate = intermediate_file
        print(trafo)
        from tiling import transform_las
        run_configured_stage(
            stage_key,
            transform_las,
            original_to_be_registered_file,
            to_be_registered_file_intermediate,
            cumulative_trafo,
            # DEFAULT PARAMETER: Transform 1,000,000 points per chunk.
            int((current_tiling or {}).get("chunk_size", 1_000_000)),
        )
    return trafos, cumulative_trafo
