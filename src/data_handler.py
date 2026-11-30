import json
import hashlib
from copy import deepcopy
from pathlib import Path
from helpers import PipelineTracker, atomic_output, run_configured_stage
import os
import shutil

def setup_project_structure(config, tracker):
    """Create the project output folders and register their paths in the tracker."""

    # Create the output and project folders.
    output_path = Path(config['output_dir'])
    output_path.mkdir(parents=True, exist_ok=True)

    # All results are stored in the project folder.
    project_path = output_path / config['project_name']
    project_path.mkdir(parents=True, exist_ok=True)

    # Create one folder for each pipeline stage.
    for step in ["01_epoch_preprocessing", "02_registration", "03_change_analysis"]:
        step_path = project_path / step
        step_path.mkdir(parents=True, exist_ok=True)
        tracker.put(f"{step}_path", step_path)
    tracker.put("project_path", project_path)

    return project_path

def _merge_config(defaults, overrides):
    """Recursively merge configuration values, giving overrides precedence."""

    # Copy the settings before merging them.
    merged = deepcopy(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_config(merged[key], value)
        else:
            # Lists and single values replace the profile value.
            merged[key] = deepcopy(value)
    return merged


def load_config_and_templates(config_path, _loading=None):
    """Load a config and recursively apply its optional parameter profile."""

    # Resolve paths to detect circular references.
    config_path = Path(config_path).resolve()
    loading = () if _loading is None else _loading
    if config_path in loading:
        chain = " -> ".join(str(path) for path in (*loading, config_path))
        raise ValueError(f"Circular parameter_config reference: {chain}")

    # Load and check the JSON configuration.
    with config_path.open("r", encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration root must be a JSON object: {config_path}")

    # Without a parameter profile, the configuration is complete.
    parameter_config = config.pop("parameter_config", None)
    if parameter_config is None:
        return config
    if not isinstance(parameter_config, str) or not parameter_config.strip():
        raise ValueError(
            f"parameter_config must be a non-empty path string: {config_path}"
        )

    # Relative profile paths start at the configuration folder.
    profile_path = Path(parameter_config)
    if not profile_path.is_absolute():
        profile_path = config_path.parent / profile_path
    # Load the profile first and then apply local settings.
    defaults = load_config_and_templates(profile_path, (*loading, config_path))
    return _merge_config(defaults, config)

def get_tracker(config):
    """Create a tracker and restore its project checkpoint when available."""

    # Store the pipeline state in the project folder.
    project_path = Path(config['output_dir']) / config['project_name']
    return PipelineTracker(
        output_dir=Path(config['output_dir']),
        state_file=project_path / "pipeline_state.json",
    )

def file_signature(input_files, *, allow_missing=False):
    """Return a stable signature which changes with the source point clouds."""

    # Use paths, sizes, and modification times to detect changes.
    files = []
    for input_file in map(Path, input_files):
        try:
            stat = input_file.stat()
        except FileNotFoundError:
            if not allow_missing:
                raise
            files.append((str(input_file.resolve()), None, None))
        else:
            files.append((str(input_file.resolve()), stat.st_size, stat.st_mtime_ns))
    # The resulting signature should be stable between runs.
    return hashlib.sha256(json.dumps(files).encode()).hexdigest()

def get_epochs(config, tracker):
    """Discover epoch folders, point clouds, metadata, and common LAS attributes."""

    from point_cloud_utils import (
        filter_scalar_additional_dimensions,
        find_common_additional_dimensions,
    )

    # Each subfolder is one epoch. LAS/LAZ files are its point clouds.
    epoch_folder = Path(config['epoch_folder'])
    candidate_epoch_paths = sorted(
        (path for path in epoch_folder.iterdir() if path.is_dir()),
        key=lambda path: path.name,
    )
    # Ignore folders without point clouds.
    epoch_paths = []
    epoch_point_clouds = {}
    for epoch_path in candidate_epoch_paths:
        point_clouds = sorted(
            (
                path
                for path in epoch_path.iterdir()
                if path.is_file() and path.suffix.lower() in (".las", ".laz")
            ),
            key=lambda path: path.name,
        )
        if point_clouds:
            epoch_paths.append(epoch_path)
            epoch_point_clouds[epoch_path] = point_clouds
        else:
            print(
                f"Skipping directory without LAS/LAZ point clouds: {epoch_path}"
            )
    if not epoch_paths:
        raise ValueError(
            f"No epoch directories containing .las or .laz files were found in "
            f"'{epoch_folder}'."
        )
    # Create one signature for all input point clouds.
    epochs = []
    point_clouds = [
        point_cloud
        for epoch_path in epoch_paths
        for point_cloud in epoch_point_clouds[epoch_path]
    ]
    source_signature = file_signature(point_clouds)
    # Reuse known attributes if the input files are unchanged.
    if tracker.get("epoch_source_signature") == source_signature:
        dimensions = tracker.get("epoch_additional_dimensions") or {}
    else:
        dimensions = {}
        tracker.put("epoch_source_signature", source_signature)
        tracker.put("epoch_additional_dimensions", dimensions)
    # Collect the files and metadata of each epoch.
    for epoch_path in epoch_paths:
        current_epoch_point_clouds = epoch_point_clouds[epoch_path]
        epoch = {
            "name": epoch_path.name,
            "path": epoch_path,
            "point_clouds": current_epoch_point_clouds,
            # Other files are stored as metadata.
            "metadata": [
                path
                for path in epoch_path.iterdir()
                if not (
                    path.is_file()
                    and path.suffix.lower() in (".las", ".laz")
                )
            ],
        }
        # Find LAS attributes shared by all point clouds of the epoch.
        additional_dimensions = dimensions.get(epoch["name"])
        if additional_dimensions is None:
            additional_dimensions = find_common_additional_dimensions(epoch["point_clouds"])
            dimensions[epoch["name"]] = additional_dimensions
            tracker.put("epoch_additional_dimensions", dimensions)
        else:
            # Check stored attributes against the current files.
            scalar_dimensions = filter_scalar_additional_dimensions(
                epoch["point_clouds"], additional_dimensions
            )
            if scalar_dimensions != additional_dimensions:
                additional_dimensions = scalar_dimensions
                dimensions[epoch["name"]] = additional_dimensions
                tracker.put("epoch_additional_dimensions", dimensions)
        # Add the attributes to the epoch and pipeline state.
        epoch["metadata"].append({"additional_dimensions": additional_dimensions})
        epochs.append(epoch)
        tracker.put(epoch['name'], epoch)
    return epochs

def setup_tiling(epochs, config, tracker):
    """Create the shared tile grid when tiling is enabled."""

    # DEFAULT PARAMETER: Tiling is disabled.
    settings = dict(config.get("tiling", {}))
    if settings.get("enabled", False):
        from tiling import make_grid, voxel_alignment
        # Create one tile grid for all point clouds and steps.
        files = [point_cloud for epoch in epochs for point_cloud in epoch["point_clouds"]]
        settings["_voxel_alignment"] = voxel_alignment(config)
        grid_signature = hashlib.sha256(json.dumps({
            "files": file_signature(files),
            "settings": settings,
        }, sort_keys=True).encode()).hexdigest()
        # Reuse the grid if inputs and settings are unchanged.
        grid_cache = tracker.get("tile_grid_cache") or {}
        if grid_cache.get("signature") == grid_signature:
            grid = grid_cache["grid"]
        else:
            grid = make_grid(files, settings)
            tracker.put("tile_grid_cache", {"signature": grid_signature, "grid": grid})
        tracker.put("tile_grid", grid)

def get_tiling_settings(config, tracker, step_config=None):
    """Combine global tile settings with optional per-step settings."""

    # Combine global and step-specific tiling settings.
    settings = dict(config.get("tiling", {}))
    # DEFAULT PARAMETER: Global and step tiling are disabled.
    global_enabled = settings.get("enabled", False)
    step_settings = dict((step_config or {}).get("tiling", {}))
    step_enabled = step_settings.pop("enabled", False)
    settings.update(step_settings)
    # Tiling requires activation in both settings.
    if not global_enabled or not step_enabled:
        settings["enabled"] = False
    elif global_enabled == "auto" or step_enabled == "auto":
        settings["enabled"] = "auto"
    else:
        settings["enabled"] = True
    # Active tiling uses the shared grid.
    if settings["enabled"]:
        settings["_grid"] = tracker.get("tile_grid")
    return settings

def get_stage_mask_config(mask_config, stage_config):
    """Combine the global stable-area mask with one registration stage."""

    # Settings of a stage overwrite the global mask settings.
    stage_mask = (stage_config or {}).get("mask", {})
    result = dict(mask_config or {})
    result.update({
        key: value
        for key, value in stage_mask.items()
        if key not in ("settings", "tiling")
    })
    result["settings"] = {
        **result.get("settings", {}),
        **stage_mask.get("settings", {}),
    }
    result["tiling"] = {
        **result.get("tiling", {}),
        **stage_mask.get("tiling", {}),
    }
    return result

def apply_preprocessing_method(
    input:dict,
    output:dict, 
    method:str, 
    settings: dict,
    additional_dimensions: dict,
    tiling_settings: dict = None,
):
    """Dispatch one configured preprocessing step to its implementation."""

    # Call the selected preprocessing method.
    if method in ("sor", "scor"):
        from outlier import remove_outliers
        remove_outliers(method=method, 
                        infile=input["infile"], 
                        outfile=output["outfile"], 
                        settings=settings, 
                        additional_dimensions=additional_dimensions,
                        tiling_settings=tiling_settings)
    elif method == "subsample":
        from point_cloud_utils import subsample_point_cloud
        subsample_point_cloud(
            input_file=input["infile"],
            output_file=output["outfile"],
            settings=settings,
            additional_dimensions=additional_dimensions,
            tiling_settings=tiling_settings)
    else:
        raise NotImplementedError(f"Method {method} not implemented yet.")

def should_recompute(step_config):
    """Return whether a configured step must run even if its output exists."""

    # DEFAULT PARAMETER: Existing results are reused.
    return bool((step_config or {}).get("recompute", False))

def all_outputs_exist(output_files):
    """Return whether every expected output file already exists."""
    return all(Path(output_file).exists() for output_file in output_files)

def stage_signature(input_files, *settings):
    """Fingerprint ordered inputs and effective processing settings."""
    data = [file_signature(input_files), settings]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def completed_stage_matches(tracker, key, signature, outputs):
    """Only reuse files published by a matching, successful stage."""
    return all_outputs_exist(outputs) and tracker.get(key) == [
        signature, file_signature(outputs)
    ]


def record_completed_stage(tracker, key, signature, outputs):
    tracker.put(key, [signature, file_signature(outputs)])

def preprocess_epoch(epoch, config, tracker):
    """Clean, merge, and optionally subsample all point clouds of one epoch."""

    # Stage 1: Prepare the folder and check for previous results.
    epoch_preprocessing_path = tracker.get("01_epoch_preprocessing_path") / epoch["name"]
    epoch_preprocessing_path.mkdir(parents=True, exist_ok=True)
    tracker.put(f"{epoch['name']}_preprocessing_path", epoch_preprocessing_path)
    epoch["preprocessed_point_clouds"] = []
    intermediate_point_clouds = []

    def copy_or_link_point_cloud(input_file, output_file):
        """Hard-link an unchanged cloud to the output, falling back to a copy."""

        # Compare the input and output paths first.
        input_file = Path(input_file)
        output_file = Path(output_file)
        if input_file.resolve() == output_file.resolve():
            return
        with atomic_output(output_file) as temporary:
            try:
                os.link(input_file, temporary)
            except OSError:
                shutil.copy2(input_file, temporary)

    # Read all preprocessing settings.
    preprocess_steps = config.get("preprocess_epochs", {})
    # DEFAULT PARAMETER: Final subsampling is disabled.
    subsampling_step = config.get("subsample_merged_epochs", {})
    subsampling_enabled = subsampling_step.get("subsample", False)
    additional_dimensions = dict(epoch["metadata"][-1]["additional_dimensions"])
    merge_step = config.get("merge_epochs", {})
    # DEFAULT PARAMETER: Merge 1,000,000 points per chunk.
    merge_settings = {"chunk_size": config.get("tiling", {}).get("chunk_size", 1_000_000)}
    scan_tiling = {
        name: get_tiling_settings(config, tracker, step)
        for name, step in preprocess_steps.items()
    }
    subsampling_tiling = get_tiling_settings(config, tracker, subsampling_step)

    def matches_final_subsampling(step_config):
        # Only another subsampling step can replace final subsampling.
        method = (step_config or {}).get("method")
        if method != "subsample":
            return False
        scan_settings = (step_config or {}).get("settings", {})
        final_settings = subsampling_step.get("settings", {})
        # Compare the voxel sizes of both steps.
        try:
            same_voxel_size = (
                float(scan_settings["voxel_size"])
                == float(final_settings["voxel_size"])
            )
        except (KeyError, TypeError, ValueError):
            return False
        # DEFAULT PARAMETER: Both steps keep points closest to voxel centroids.
        return (
            same_voxel_size
            and scan_settings.get(
                "subsampling_method", "closest_to_centroids"
            )
            == final_settings.get(
                "subsampling_method", "closest_to_centroids"
            )
        )

    # Avoid repeated subsampling of a single point cloud.
    skip_redundant_final_subsampling = (
        subsampling_enabled
        and len(epoch["point_clouds"]) == 1
        and any(matches_final_subsampling(step) for step in preprocess_steps.values())
    )
    final_subsampling_required = (
        subsampling_enabled and not skip_redundant_final_subsampling
    )

    def scan_preprocessing_output(point_cloud):
        # Use a work file if final subsampling follows.
        if final_subsampling_required and len(epoch["point_clouds"]) == 1:
            return (
                epoch_preprocessing_path
                / f"{point_cloud.stem}_before_final_subsample{point_cloud.suffix}"
            )
        return epoch_preprocessing_path / point_cloud.name

    # Recompute the epoch if one step requests it.
    recompute_epoch_preprocessing = (
        any(should_recompute(step_config) for step_config in preprocess_steps.values())
        or should_recompute(subsampling_step)
        or should_recompute(merge_step)
    )
    # Define the final filename of the epoch.
    if len(epoch["point_clouds"]) == 1:
        final_epoch_point_cloud = epoch_preprocessing_path / epoch["point_clouds"][0].name
    else:
        final_epoch_point_cloud = epoch_preprocessing_path / f"{epoch['name']}.laz"
    epoch_key = f"{epoch['name']}_preprocessing_signature"
    epoch_signature = stage_signature(
        epoch["point_clouds"],
        [
            (name, step.get("method"), step.get("settings", {}), scan_tiling[name])
            for name, step in preprocess_steps.items()
        ],
        additional_dimensions,
        merge_settings if len(epoch["point_clouds"]) > 1 else {},
        subsampling_step.get("settings", {}) if final_subsampling_required else {},
        subsampling_tiling if final_subsampling_required else {},
    )
    if len(epoch["point_clouds"]) > 1:
        epoch["metadata"][-1]["additional_dimensions"] = {
            **additional_dimensions, "point_source_id": "point_source_id"
        }
    if (
        not recompute_epoch_preprocessing
        and completed_stage_matches(tracker, epoch_key, epoch_signature, [final_epoch_point_cloud])
    ):
        epoch["recent_for_pairwise_comparison"] = final_epoch_point_cloud
        epoch["preprocessed_point_clouds"] = [final_epoch_point_cloud]
        tracker.put("recent_for_pairwise_comparison", final_epoch_point_cloud)
        tracker.put(f"{epoch['name']}_preprocessed_point_clouds", epoch["preprocessed_point_clouds"])
        return
    if skip_redundant_final_subsampling:
        print(
            f"Skipping redundant final subsampling for single-file epoch "
            f"'{epoch['name']}'"
        )

    # Stage 2: Apply all scan-level steps in their given order.
    scans_recomputed = False
    for point_cloud in epoch["point_clouds"]:
        # Without preprocessing, link or copy the input point cloud.
        if not preprocess_steps:
            clean_point_cloud = scan_preprocessing_output(point_cloud)
            scan_key = f"{epoch_key}:{point_cloud.name}:copy"
            signature = stage_signature([point_cloud])
            if not completed_stage_matches(tracker, scan_key, signature, [clean_point_cloud]):
                copy_or_link_point_cloud(point_cloud, clean_point_cloud)
                record_completed_stage(tracker, scan_key, signature, [clean_point_cloud])
                scans_recomputed = True
            epoch["preprocessed_point_clouds"].append(clean_point_cloud)
            continue
        # Each step uses the result of the previous step.
        original_stem = point_cloud.stem
        clean_point_cloud = scan_preprocessing_output(point_cloud)
        input = {
            "infile": point_cloud,
        }
        number_of_steps = len(preprocess_steps)
        force_remaining_steps = False
        for step_index, (step_name, step_config) in enumerate(preprocess_steps.items(), start=1):
            # Read the settings and define its output file.
            method = step_config.get("method")
            settings = step_config.get("settings", {})
            if step_index == number_of_steps:
                outfile = clean_point_cloud
            else:
                outfile = epoch_preprocessing_path / f"{original_stem}_{step_index:02d}_{step_name}_{method}.laz"
            output = {
                "outfile": outfile
            }
            # Recomputing this reduction also repeats the following steps.
            force_remaining_steps |= should_recompute(step_config) or (
                skip_redundant_final_subsampling
                and should_recompute(subsampling_step)
                and matches_final_subsampling(step_config)
            )
            scan_key = f"{epoch_key}:{point_cloud.name}:{step_index}:{step_name}"
            signature = stage_signature(
                [input["infile"]], method, settings, additional_dimensions, scan_tiling[step_name]
            )
            if (
                not force_remaining_steps
                and completed_stage_matches(tracker, scan_key, signature, [outfile])
            ):
                input["infile"] = output["outfile"]
                continue
            run_configured_stage(
                f"preprocess_epochs.{step_name}",
                apply_preprocessing_method,
                input,
                output,
                method,
                settings,
                additional_dimensions,
                scan_tiling[step_name],
            )
            record_completed_stage(tracker, scan_key, signature, [outfile])
            force_remaining_steps = True
            scans_recomputed = True
            if outfile != clean_point_cloud:
                intermediate_point_clouds.append(outfile)
            # The result is the input for the next step.
            input["infile"] = output["outfile"]
        epoch["preprocessed_point_clouds"].append(input["infile"])

    point_clouds_for_merge = epoch["preprocessed_point_clouds"]

    # Stage 3: Merge all point clouds of the epoch.
    if len(point_clouds_for_merge) == 1:
        merged_epoch = point_clouds_for_merge[0]
        epoch["recent_for_pairwise_comparison"] = merged_epoch
        tracker.put("recent_for_pairwise_comparison", merged_epoch)
    else:
        # Use a work file if final subsampling follows.
        if final_subsampling_required:
            merged_epoch = epoch_preprocessing_path / f"{epoch['name']}_before_final_subsample.laz"
        else:
            merged_epoch = epoch_preprocessing_path / f"{epoch['name']}.laz"
        merge_key = f"{epoch_key}:merge"
        signature = stage_signature(point_clouds_for_merge, merge_settings)
        # Reuse an existing merged point cloud if possible.
        if (
            scans_recomputed or should_recompute(merge_step)
            or not completed_stage_matches(tracker, merge_key, signature, [merged_epoch])
        ):
            from point_cloud_utils import merge_point_clouds

            run_configured_stage(
                "merge_epochs",
                merge_point_clouds,
                input_files=point_clouds_for_merge,
                output_file=merged_epoch,
                settings=merge_settings,
                additional_dimensions=additional_dimensions
            )
            record_completed_stage(tracker, merge_key, signature, [merged_epoch])
        epoch["recent_for_pairwise_comparison"] = merged_epoch
        tracker.put("recent_for_pairwise_comparison", merged_epoch)
        intermediate_point_clouds.extend(point_clouds_for_merge)

    # Stage 4: Optionally subsample the merged point cloud.
    if final_subsampling_required:
        subsampled_point_cloud = final_epoch_point_cloud
        subsampling_work_file = (
            epoch_preprocessing_path
            / f"{subsampled_point_cloud.stem}_subsampling_in_progress{subsampled_point_cloud.suffix}"
        )
        # First write a work file and then create the final file.
        from point_cloud_utils import subsample_point_cloud
        run_configured_stage(
            "subsample_merged_epochs",
            subsample_point_cloud,
            input_file=merged_epoch,
            output_file=subsampling_work_file,
            settings=subsampling_step["settings"],
            additional_dimensions=epoch["metadata"][-1]["additional_dimensions"],
            tiling_settings=subsampling_tiling)
        subsampling_work_file.replace(subsampled_point_cloud)
        epoch["recent_for_pairwise_comparison"] = subsampled_point_cloud
        tracker.put("recent_for_pairwise_comparison", subsampled_point_cloud)

    # Stage 5: Keep only the point cloud used for registration.
    final_point_cloud = Path(epoch["recent_for_pairwise_comparison"]).resolve()
    for file in intermediate_point_clouds:
        file = Path(file)
        if file.resolve() == final_point_cloud or not file.exists():
            continue
        if file.resolve().parent == epoch_preprocessing_path.resolve():
            os.remove(file)
    # Remove remaining work files.
    for file in list(epoch_preprocessing_path.glob("*.la?")):
        if file.resolve() != final_point_cloud:
            os.remove(file)

    epoch["preprocessed_point_clouds"] = [epoch["recent_for_pairwise_comparison"]]
    tracker.put(f"{epoch['name']}_preprocessed_point_clouds", epoch["preprocessed_point_clouds"])
    record_completed_stage(tracker, epoch_key, epoch_signature, [final_epoch_point_cloud])
    epoch["preprocessing_recomputed"] = True

def pair_epochs(epochs, config, config_key="register_epochs"):
    """Pair epochs against a fixed reference or as consecutive observations."""

    if len(epochs) < 2:
        raise ValueError(f"{config_key} requires at least two epochs (found {len(epochs)}).")

    # Also support the previous reference setting.
    pairing_key = "pairing"
    pairing_config = config.get(config_key, {}).get(pairing_key, {})
    if not pairing_config:
        pairing_key = "reference_epoch"
        pairing_config = config.get(config_key, {}).get(pairing_key, {})

    # DEFAULT PARAMETER: Pair consecutive epochs.
    if pairing_config.get("fixed", False):
        # DEFAULT PARAMETER: The first epoch is the fixed reference.
        reference_epoch_index = pairing_config.get("reference_epoch_index", 0)
        if type(reference_epoch_index) is not int or not 0 <= reference_epoch_index < len(epochs):
            raise ValueError(
                f"{config_key}.{pairing_key}.reference_epoch_index must be an integer "
                f"from 0 to {len(epochs) - 1}."
            )
        reference_epoch = epochs[reference_epoch_index]
        return [
            (reference_epoch, epoch)
            for index, epoch in enumerate(epochs)
            if index != reference_epoch_index
        ]

    # Each epoch is compared with the previous epoch.
    return [(epochs[i], epochs[i + 1]) for i in range(len(epochs) - 1)]


def registration_error_settings(config):
    registration_error = config.get("register_epochs", {}).get("registration_error", {})
    if not registration_error:
        stages = config.get("change_analysis", {}).get("change_analysis_stages", {})
        for name, stage in stages.items():
            if stage.get("method") == "m3c2":
                return {**stage, "use": True}, f"change_analysis.change_analysis_stages.{name}"
    return registration_error, "register_epochs.registration_error"


def registration_recompute_flags(config):
    registration = config.get("register_epochs", {})
    stable_mask = config.get("masks", {}).get("stable_area_mask", {})
    error, _ = registration_error_settings(config)
    recompute_registration = (
        should_recompute(registration)
        or should_recompute(stable_mask)
        or any(
            should_recompute(stage) or should_recompute(stage.get("mask"))
            for stage in registration.get("registration_stages", {}).values()
        )
    )
    recompute_error = should_recompute(error) or should_recompute(error.get("mask"))
    return recompute_registration, recompute_error


def _registration_inputs(epoch_pair, config, tracker):
    files = tuple(epoch["recent_for_pairwise_comparison"] for epoch in epoch_pair)
    stages = config.get("register_epochs", {}).get("registration_stages", {})
    stable_mask = config.get("masks", {}).get("stable_area_mask", {})
    default_mask_path = tracker.get("stable_area_path") or stable_mask.get("path")
    return files, stages, stable_mask, default_mask_path


def registration_attempt_signature(epoch_pair, config, tracker):
    """Identify failed attempts so changed inputs and settings are retried."""
    files, stages, stable_mask, default_mask_path = _registration_inputs(epoch_pair, config, tracker)
    reference_file, moving_file = files
    reference_name = epoch_pair[0]["name"]
    if reference_name != tracker.get("registration_reference_epoch_name"):
        reference_file = tracker.get(f"{reference_name}_registered_point_cloud") or reference_file
    error, _ = registration_error_settings(config)
    mask_paths = [
        step.get("mask", {}).get("path")
        for step in [*stages.values(), error]
    ]
    mask_files = file_signature(
        [path for path in [default_mask_path, *mask_paths] if path],
        allow_missing=True,
    )

    def settings_without_recompute(step):
        settings = {key: value for key, value in step.items() if key != "recompute"}
        if "mask" in settings:
            settings["mask"] = {
                key: value for key, value in settings["mask"].items() if key != "recompute"
            }
        return settings

    return stage_signature(
        [reference_file, moving_file],
        [(name, settings_without_recompute(stage)) for name, stage in stages.items()],
        settings_without_recompute(error),
        settings_without_recompute(stable_mask),
        mask_files,
        config.get("tiling", {}),
        tracker.get("tile_grid"),
        config.get("subsample_merged_epochs", {}).get("settings", {}),
    )


def register_epoch_pair(epoch_pair, config, tracker):
    """Register an epoch pair, persist transforms, and estimate optional error."""

    def finite_transformation_file(path):
        """Return whether a saved transformation is a finite 4x4 matrix."""

        # Only reuse complete and valid transformation files.
        try:
            import numpy as np

            matrix = np.loadtxt(path, delimiter=",")
        except (OSError, ValueError):
            return False
        return matrix.shape == (4, 4) and bool(np.all(np.isfinite(matrix)))

    # Collect the registration stages in their given order.
    files, registration_stages, stable_mask_config, default_stable_area_path = _registration_inputs(
        epoch_pair, config, tracker
    )
    full_reference_file, moving_file = files
    methods = []
    settings = []
    registration_tiling = []
    registration_mask_configs = []
    registration_mask_tiling = []
    for stage_config in registration_stages.values():
        # Store the method, settings, tiling, and mask of each stage.
        methods.append(stage_config.get("method"))
        settings.append(stage_config.get("settings", {}))
        registration_tiling.append(get_tiling_settings(config, tracker, stage_config))
        stage_mask_config = get_stage_mask_config(stable_mask_config, stage_config)
        registration_mask_configs.append(stage_mask_config)
        registration_mask_tiling.append(
            get_tiling_settings(config, tracker, stage_mask_config)
        )
    # Prepare the inputs and output folders of the epoch pair.
    reference_additional_dimensions = epoch_pair[0]["metadata"][-1]["additional_dimensions"]
    moving_additional_dimensions = epoch_pair[1]["metadata"][-1]["additional_dimensions"]
    registration_path = tracker.get("02_registration_path")
    reference_registration_path = registration_path / epoch_pair[0]["name"]
    pair_registration_path = registration_path / epoch_pair[1]["name"]
    reference_registration_path.mkdir(parents=True, exist_ok=True)
    pair_registration_path.mkdir(parents=True, exist_ok=True)
    # Create an empty folder for intermediate files.
    temp_registration_path = pair_registration_path / "_tmp_registration"
    if temp_registration_path.exists():
        shutil.rmtree(temp_registration_path)
    temp_registration_path.mkdir(parents=True, exist_ok=True)

    def keep_only_outputs(folder, allowed_outputs):
        """Remove temporary or stale files while retaining declared outputs."""

        # Compare complete paths with the allowed outputs.
        allowed_outputs = {Path(output).resolve() for output in allowed_outputs}
        for output in folder.iterdir():
            if output.resolve() in allowed_outputs:
                continue
            if output.is_dir():
                shutil.rmtree(output)
            else:
                output.unlink()

    # The last mask defines the final stable area.
    final_mask_config = (
        registration_mask_configs[-1]
        if registration_mask_configs
        else stable_mask_config
    )
    # Combine stored and current mask settings.
    stable_mask_tiling = get_tiling_settings(config, tracker, final_mask_config)
    # DEFAULT PARAMETER: Stable-area masking is disabled.
    use_stable_area_mask = bool(tracker.get("use_stable_area_mask") or stable_mask_config.get("use", False))
    use_registration_mask = any(
        mask_config.get("use", use_stable_area_mask)
        for mask_config in registration_mask_configs
    )
    stable_area_path = final_mask_config.get(
        "path",
        default_stable_area_path,
    )
    # Preserve the source encoding instead of putting uncompressed LAS bytes in
    # a file whose name claims that it is LAZ.
    def registered_point_cloud_file(folder, source_file):
        source_file = Path(source_file)
        return folder / (
            f"{source_file.stem}_registered{source_file.suffix.lower()}"
        )

    # Consecutive registration uses the preceding registered epoch as its
    # reference. Therefore every subsequent result remains in the first
    # reference epoch's coordinate frame without a separate composition step.
    reference_name = epoch_pair[0]["name"]
    moving_name = epoch_pair[1]["name"]
    registration_reference_name = (
        tracker.get("registration_reference_epoch_name") or reference_name
    )
    if reference_name == registration_reference_name:
        reference_registered_file = registered_point_cloud_file(
            reference_registration_path, full_reference_file
        )
        reference_final_trafo_file = reference_registration_path / (
            f"final_trafo_{registration_reference_name}_{reference_name}.csv"
        )
    else:
        reference_registered_file = tracker.get(
            f"{reference_name}_registered_point_cloud"
        )
        reference_final_trafo_file = tracker.get(
            f"{reference_name}_final_trafo_file"
        )
        if reference_registered_file is None or reference_final_trafo_file is None:
            raise RuntimeError(
                "Consecutive registration requires the preceding epoch's "
                f"completed outputs before registering {reference_name} - "
                f"{moving_name}."
            )
        reference_registered_file = Path(reference_registered_file)
        reference_final_trafo_file = Path(reference_final_trafo_file)

    reference_file = (
        full_reference_file
        if reference_name == registration_reference_name
        else reference_registered_file
    )
    registration_signature_key = (
        f"{reference_name}_{moving_name}_registration_input_signature"
    )

    registered_full_file = registered_point_cloud_file(
        pair_registration_path, moving_file
    )
    final_trafo_file = pair_registration_path / (
        f"final_trafo_{reference_name}_{moving_name}.csv"
    )
    # Read the settings for registration error estimation.
    registration_error_config, registration_error_stage_key = registration_error_settings(config)
    # DEFAULT PARAMETER: Registration error estimation is disabled.
    use_registration_error = bool(registration_error_config.get("use", False))
    if use_registration_error and registration_error_config.get("mask"):
        # Error estimation can use a tighter mask than the registration stages.
        final_mask_config = get_stage_mask_config(
            final_mask_config, registration_error_config
        )
        stable_area_path = final_mask_config.get("path", default_stable_area_path)
        stable_mask_tiling = get_tiling_settings(config, tracker, final_mask_config)
    needs_final_stable_mask = use_stable_area_mask or use_registration_error
    final_mask_stage_key = "masks.stable_area_mask"
    if registration_stages:
        last_registration_stage_name = list(registration_stages)[-1]
        if registration_stages[last_registration_stage_name].get("mask"):
            final_mask_stage_key = (
                "register_epochs.registration_stages."
                f"{last_registration_stage_name}.mask"
            )
    if use_registration_error and registration_error_config.get("mask"):
        final_mask_stage_key = f"{registration_error_stage_key}.mask"
    reference_masked_registered_file = None
    masked_registered_file = None
    registration_error_las = None
    registration_error_csv = None
    stable_outputs = []
    # Add stable area outputs if they are required.
    if needs_final_stable_mask:
        reference_masked_registered_file = reference_registration_path / (
            f"{reference_registered_file.stem}_stable_area"
            f"{reference_registered_file.suffix.lower()}"
        )
        masked_registered_file = pair_registration_path / (
            f"{registered_full_file.stem}_stable_area"
            f"{registered_full_file.suffix.lower()}"
        )
        stable_outputs.append(masked_registered_file)
        if use_registration_error:
            registration_error_las = pair_registration_path / f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_registration_error.laz"
            registration_error_csv = pair_registration_path / f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_registration_error.csv"
            stable_outputs.extend([registration_error_las, registration_error_csv])
    # Repeat registration if one related step requests it.
    recompute_registration, recompute_registration_error = registration_recompute_flags(config)
    recompute_registration |= any(
        epoch.get("preprocessing_recomputed") for epoch in epoch_pair
    ) or bool(epoch_pair[0].get("registration_recomputed"))

    stage_masks = []
    for mask_config, tiling in zip(registration_mask_configs, registration_mask_tiling):
        path = mask_config.get("path", default_stable_area_path)
        use_mask = mask_config.get("use", path is not None)
        stage_masks.append((
            use_mask,
            file_signature([path], allow_missing=True) if use_mask and path else None,
            mask_config.get("settings", {}) if use_mask else {},
            tiling if use_mask else {},
        ))
    chunk_size = int(config.get("tiling", {}).get("chunk_size", 1_000_000))
    registration_signature = stage_signature(
        [reference_file, moving_file],
        list(zip(registration_stages, methods, settings, registration_tiling, stage_masks)),
        chunk_size,
        reference_additional_dimensions,
        moving_additional_dimensions,
    )
    pair_transform_outputs = [registered_full_file, final_trafo_file]
    base_registration_complete = (
        not recompute_registration
        and all_outputs_exist([reference_registered_file, reference_final_trafo_file])
        and completed_stage_matches(
            tracker, registration_signature_key, registration_signature, pair_transform_outputs
        )
        and finite_transformation_file(final_trafo_file)
    )

    mask_settings = dict(final_mask_config.get("settings", {}))
    if "voxel_size" not in mask_settings:
        mask_settings.update(config.get("subsample_merged_epochs", {}).get("settings", {}))
    error_tiling = get_tiling_settings(config, tracker, registration_error_config)
    stable_signature_key = f"{reference_name}_{moving_name}_registration_stable_signature"
    stable_signature = stage_signature(
        [],
        registration_signature,
        file_signature([stable_area_path], allow_missing=True)
        if needs_final_stable_mask and stable_area_path else None,
        mask_settings if needs_final_stable_mask else {},
        stable_mask_tiling if needs_final_stable_mask else {},
        use_registration_error,
        registration_error_config.get("method", "m3c2") if use_registration_error else None,
        registration_error_config.get("settings", {}) if use_registration_error else {},
        error_tiling if use_registration_error else {},
    )
    try:
        # Reuse a complete registration if recomputation is not requested.
        if (
            base_registration_complete
            and not recompute_registration_error
            and (not needs_final_stable_mask or reference_masked_registered_file.exists())
            and completed_stage_matches(tracker, stable_signature_key, stable_signature, stable_outputs)
        ):
            # Add the previous results to the pipeline state.
            import numpy as np

            tracker.put(f"{epoch_pair[0]['name']}_registered_point_cloud", reference_registered_file)
            tracker.put(f"{epoch_pair[0]['name']}_final_trafo_file", reference_final_trafo_file)
            tracker.put(f"{epoch_pair[1]['name']}_registered_point_cloud", registered_full_file)
            tracker.put(f"{epoch_pair[1]['name']}_final_trafo_file", final_trafo_file)
            tracker.put(f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_final_trafo_file", final_trafo_file)
            tracker.record(
                f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_registration_cumulative_trafo",
                np.loadtxt(final_trafo_file, delimiter=","),
            )
            if needs_final_stable_mask:
                tracker.put(f"{epoch_pair[0]['name']}_registered_stable_area_point_cloud", reference_masked_registered_file)
                tracker.put(f"{epoch_pair[1]['name']}_registered_stable_area_point_cloud", masked_registered_file)
                if registration_error_csv is not None:
                    import numpy as np
                    registration_error = float(np.loadtxt(registration_error_csv, delimiter=",", skiprows=1))
                    tracker.record(f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_registration_error", registration_error)
                    tracker.record(f"{epoch_pair[1]['name']}_registration_error", registration_error)
                    tracker.put(f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_registration_error_file", registration_error_csv)
            return

        # Each enabled mask requires a valid path.
        missing_stage_mask = any(
            mask_config.get("use", use_stable_area_mask)
            and not mask_config.get("path", default_stable_area_path)
            for mask_config in registration_mask_configs
        )
        if use_registration_error and not stable_area_path:
            raise ValueError(
                "Registration error estimation requires a stable-area mask path. "
                "Set masks.stable_area_mask.path, or set "
                "register_epochs.registration_error.mask.path to override it. "
                "The path is required even when masks.stable_area_mask.use is false."
            )
        if (needs_final_stable_mask and not stable_area_path) or missing_stage_mask:
            raise ValueError("Stable area mask is enabled, but no stable area mask path was provided.")
        stable_area_path = Path(stable_area_path) if stable_area_path else None
        # Load NumPy only if further processing is required.
        import numpy as np
        if base_registration_complete:
            # Load and store the previous transformation.
            tqdm_message = (
                f"Reusing completed registration: "
                f"{epoch_pair[0]['name']} - {epoch_pair[1]['name']}"
            )
            print(tqdm_message)
            cumulative_trafo = np.loadtxt(final_trafo_file, delimiter=",")
            tracker.record(
                f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_registration_cumulative_trafo",
                cumulative_trafo,
            )
        else:
            # Compute a new transformation if required.
            if registration_stages:
                from registration import do_multi_scale_registration

                # Apply the registration stages from coarse to fine.
                trafos, cumulative_trafo = do_multi_scale_registration(
                    methods=methods,
                    reference_file=reference_file,
                    to_be_registered_file=moving_file,
                    output_dir=temp_registration_path,
                    settings=settings,
                    reference_additional_dimensions=reference_additional_dimensions,
                    moving_additional_dimensions=moving_additional_dimensions,
                    keep_intermediate_files=False,
                    tiling_settings=registration_tiling,
                    mask_file=default_stable_area_path if use_registration_mask else None,
                    mask_configs=registration_mask_configs,
                    mask_tiling_settings=registration_mask_tiling,
                    stage_names=list(registration_stages),
                )
            else:
                # Without registration, we use the unchanged coordinates.
                trafos = []
                cumulative_trafo = np.eye(4)
                print(
                    "No registration stages configured; computing registration "
                    "error from the input alignment."
                )
            # The preceding registered epoch already uses the common frame, so
            # the estimated transform is also the final transform for the moving
            # epoch.
            tracker.record(f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_registration_trafos", trafos)
            tracker.record(f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_registration_cumulative_trafo", cumulative_trafo)

            # Only the common reference is unchanged. A consecutive reference
            # keeps the registered output produced when it was the moving epoch.
            if reference_name == registration_reference_name:
                with atomic_output(reference_registered_file) as temporary:
                    shutil.copy2(full_reference_file, temporary)
                with atomic_output(reference_final_trafo_file) as temporary:
                    np.savetxt(temporary, np.eye(4), delimiter=",")

            if registration_stages:
                # Transform the complete moving point cloud.
                from tiling import transform_las
                transform_las(
                    moving_file,
                    registered_full_file,
                    cumulative_trafo,
                    chunk_size,
                )
            else:
                with atomic_output(registered_full_file) as temporary:
                    shutil.copy2(moving_file, temporary)
            with atomic_output(final_trafo_file) as temporary:
                np.savetxt(temporary, cumulative_trafo, delimiter=",")
            record_completed_stage(
                tracker, registration_signature_key, registration_signature, pair_transform_outputs
            )
            epoch_pair[1]["registration_recomputed"] = True

        # Add the registration outputs to the pipeline state.
        tracker.put(f"{epoch_pair[0]['name']}_registered_point_cloud", reference_registered_file)
        tracker.put(f"{epoch_pair[0]['name']}_final_trafo_file", reference_final_trafo_file)
        tracker.put(f"{epoch_pair[1]['name']}_registered_point_cloud", registered_full_file)
        tracker.put(f"{epoch_pair[1]['name']}_final_trafo_file", final_trafo_file)
        tracker.put(f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_final_trafo_file", final_trafo_file)

        allowed_outputs = {
            registered_full_file.resolve(),
            final_trafo_file.resolve(),
        }
        if needs_final_stable_mask:
            # Extract stable areas again after registration.
            from point_cloud_utils import mask_point_cloud

            run_configured_stage(
                final_mask_stage_key,
                mask_point_cloud,
                input_file=reference_registered_file,
                mask_file=stable_area_path,
                output_file=reference_masked_registered_file,
                settings=mask_settings,
                additional_dimensions=reference_additional_dimensions,
                tiling_settings=stable_mask_tiling,
            )
            tracker.put(f"{epoch_pair[0]['name']}_registered_stable_area_point_cloud", reference_masked_registered_file)

            run_configured_stage(
                final_mask_stage_key,
                mask_point_cloud,
                input_file=registered_full_file,
                mask_file=stable_area_path,
                output_file=masked_registered_file,
                settings=mask_settings,
                additional_dimensions=moving_additional_dimensions,
                tiling_settings=stable_mask_tiling,
            )
            allowed_outputs.add(masked_registered_file.resolve())
            tracker.put(f"{epoch_pair[1]['name']}_registered_stable_area_point_cloud", masked_registered_file)

            # Use both stable areas to estimate registration error.
            from change_analysis import compute_registration_error
            if use_registration_error:
                # DEFAULT PARAMETER: Use M3C2.
                registration_error = run_configured_stage(
                    registration_error_stage_key,
                    compute_registration_error,
                    method=registration_error_config.get("method", "m3c2"),
                    reference_file=reference_masked_registered_file,
                    changed_file=masked_registered_file,
                    reference_file_annotated_by_change=registration_error_las,
                    settings=registration_error_config.get("settings", {}),
                    reference_additional_dimensions=reference_additional_dimensions,
                    changed_additional_dimensions=moving_additional_dimensions,
                    tiling_settings=error_tiling,
                )
                # Save the registration error in a separate CSV file.
                with atomic_output(registration_error_csv) as temporary:
                    np.savetxt(
                        temporary,
                        np.array([registration_error]),
                        delimiter=",",
                        header="registration_error",
                        comments="",
                    )
                allowed_outputs.add(registration_error_las.resolve())
                allowed_outputs.add(registration_error_csv.resolve())
                tracker.record(f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_registration_error", registration_error)
                tracker.record(f"{epoch_pair[1]['name']}_registration_error", registration_error)
                tracker.put(f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_registration_error_file", registration_error_csv)
                epoch_pair[1]["registration_error_recomputed"] = True

        # Remove old files after all outputs are available.
        keep_only_outputs(pair_registration_path, allowed_outputs)
        record_completed_stage(tracker, stable_signature_key, stable_signature, stable_outputs)
    finally:
        # Always remove intermediate registration files.
        if temp_registration_path.exists():
            shutil.rmtree(temp_registration_path)


def run_change_analysis(epoch_pair, config, tracker, *, stage_statuses=None):
    """Run configured change methods for one registered pair and track outputs."""

    import numpy as np

    # Without a change analysis stage, no further processing is needed.
    change_analysis_config = config.get("change_analysis", {})
    change_analysis_stages = change_analysis_config.get("change_analysis_stages", {})
    if not change_analysis_stages:
        return

    # Prepare the attributes and output folders of the epoch pair.
    reference_additional_dimensions = epoch_pair[0]["metadata"][-1]["additional_dimensions"]
    changed_additional_dimensions = epoch_pair[1]["metadata"][-1]["additional_dimensions"]
    change_analysis_path = tracker.get("03_change_analysis_path")
    reference_change_path = change_analysis_path / epoch_pair[0]["name"]
    pair_change_path = change_analysis_path / epoch_pair[1]["name"]
    reference_change_path.mkdir(parents=True, exist_ok=True)
    pair_change_path.mkdir(parents=True, exist_ok=True)

    # Use the complete registered point clouds.
    reference_file = tracker.get(f"{epoch_pair[0]['name']}_registered_point_cloud")
    changed_file = tracker.get(f"{epoch_pair[1]['name']}_registered_point_cloud")
    if reference_file is None or changed_file is None:
        raise ValueError("Change analysis requires registered point clouds.")

    # First use the registration error of this epoch pair.
    registration_error = tracker.results.get(f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_registration_error")
    # Otherwise, combine available errors of both epochs.
    if registration_error is None:
        epoch_registration_errors = [
            tracker.results.get(f"{epoch['name']}_registration_error")
            for epoch in epoch_pair
        ]
        epoch_registration_errors = [
            error
            for error in epoch_registration_errors
            if error is not None
        ]
        if epoch_registration_errors:
            # Combine independent errors by root-sum-of-squares.
            # If there is no direct registration-error estimate we 
            # combine the two available epoch errors
            registration_error = float(np.sqrt(np.sum(np.square(epoch_registration_errors))))

    # DEFAULT PARAMETER: Unstable-area masking is disabled.
    unstable_mask_config = config.get("masks", {}).get("unstable_area_mask", {})
    unstable_mask_tiling = get_tiling_settings(config, tracker, unstable_mask_config)
    use_unstable_area_mask = bool(tracker.get("use_unstable_area_mask") or unstable_mask_config.get("use", False))
    change_reference_file = reference_file
    change_changed_file = changed_file
    inputs_recomputed = any(
        epoch.get("preprocessing_recomputed") or epoch.get("registration_recomputed")
        for epoch in epoch_pair
    )
    if use_unstable_area_mask:
        # Limit change analysis to the unstable area.
        unstable_area_path = tracker.get("unstable_area_path") or unstable_mask_config.get("path")
        if not unstable_area_path:
            raise ValueError("Unstable area mask is enabled, but no unstable area mask path was provided.")
        from point_cloud_utils import mask_point_cloud
        unstable_area_path = Path(unstable_area_path)
        # Use the subsampling voxel size if the mask has none.
        mask_settings = dict(unstable_mask_config.get("settings", {}))
        if "voxel_size" not in mask_settings:
            mask_settings.update(config.get("subsample_merged_epochs", {}).get("settings", {}))

        # Reuse the masked point clouds for all scales.
        mask_output_path = pair_change_path / "_masked" / epoch_pair[0]["name"]
        mask_output_path.mkdir(parents=True, exist_ok=True)
        change_reference_file = mask_output_path / "reference_masked.laz"
        change_changed_file = mask_output_path / "changed_masked.laz"
        mask_key = f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_change_mask_signature"
        mask_signature = stage_signature(
            [reference_file, changed_file, unstable_area_path],
            mask_settings,
            unstable_mask_tiling,
            reference_additional_dimensions,
            changed_additional_dimensions,
        )
        mask_outputs = [change_reference_file, change_changed_file]
        if (
            inputs_recomputed or should_recompute(unstable_mask_config)
            or not completed_stage_matches(tracker, mask_key, mask_signature, mask_outputs)
        ):
            run_configured_stage(
                "masks.unstable_area_mask",
                mask_point_cloud,
                input_file=reference_file,
                mask_file=unstable_area_path,
                output_file=change_reference_file,
                settings=mask_settings,
                additional_dimensions=reference_additional_dimensions,
                tiling_settings=unstable_mask_tiling,
            )
            run_configured_stage(
                "masks.unstable_area_mask",
                mask_point_cloud,
                input_file=changed_file,
                mask_file=unstable_area_path,
                output_file=change_changed_file,
                settings=mask_settings,
                additional_dimensions=changed_additional_dimensions,
                tiling_settings=unstable_mask_tiling,
            )
            record_completed_stage(tracker, mask_key, mask_signature, mask_outputs)
            inputs_recomputed = True
        tracker.put(f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_change_mask_file", unstable_area_path)

    for stage_name, stage_config in change_analysis_stages.items():
        # Compute each change analysis stage separately.
        method = stage_config.get("method")
        settings = dict(stage_config.get("settings", {}))
        # M3C2 includes the registration error if it is available.
        if registration_error is not None and method == "m3c2":
            settings["registration_error"] = registration_error
        stage_prefix = f"{epoch_pair[0]['name']}_{epoch_pair[1]['name']}_{stage_name}_change"
        configuration_stage = f"change_analysis.change_analysis_stages.{stage_name}"
        change_output_file = pair_change_path / f"{stage_prefix}.laz"
        stage_key = f"{stage_prefix}_signature"
        tiling_settings = get_tiling_settings(config, tracker, stage_config)
        signature = stage_signature(
            [change_reference_file, change_changed_file],
            method,
            settings,
            tiling_settings,
            reference_additional_dimensions,
            changed_additional_dimensions,
        )
        error_recomputed = method == "m3c2" and any(
            epoch.get("registration_error_recomputed") for epoch in epoch_pair
        )
        # Reuse an existing result of this scale.
        reuse_output = (
            not (inputs_recomputed or error_recomputed or should_recompute(stage_config))
            and completed_stage_matches(tracker, stage_key, signature, [change_output_file])
        )
        if not reuse_output:
            from change_analysis import compute_change
            run_configured_stage(
                configuration_stage,
                compute_change,
                method=method,
                reference_file=change_reference_file,
                changed_file=change_changed_file,
                reference_file_annotated_by_change=change_output_file,
                settings=settings,
                reference_additional_dimensions=reference_additional_dimensions,
                changed_additional_dimensions=changed_additional_dimensions,
                tiling_settings=tiling_settings,
            )
            record_completed_stage(tracker, stage_key, signature, [change_output_file])
        tracker.put(f"{stage_prefix}_file", change_output_file)
        if stage_statuses is not None:
            stage_statuses[configuration_stage] = "succeeded"
