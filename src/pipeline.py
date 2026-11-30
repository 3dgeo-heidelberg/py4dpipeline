"""Command-line entry point for py4dpipeline."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import traceback


REGISTRATION_FAILURE_NOTE = "REGISTRATION_FAILED.txt" # DEFAULT PARAMETER: Failed registrations use this filename.



def _registration_failure_guidance(error):
    """Return targeted, user-facing guidance for common registration failures."""

    # Search error message for known problems.
    message = str(error).lower()
    if "stable supervoxel" in message:
        return (
            "The registration could not find enough stable supervoxels. If "
            "a stable-area mask is enabled, first check that it uses "
            "exactly the same coordinate system as both epochs and inspect "
            "how many points remain after masking. A larger ICP "
            "distance threshold cannot restore points that the mask removed. Also "
            "consider a smaller min_svp_num or supervoxel resolution only after "
            "confirming that the mask overlap is correct."
        )
    
    # Empty clouds often indicate a problem with the mask or coordinates.
    if "selected zero points" in message or "empty" in message:
        return (
            "A processing step produced an empty point cloud. A likely cause "
            "is that the mask and input cloud do not overlap in the same coordinate "
            "system, or that the mask voxel size is too small for their positional "
            "difference."
        )
    
    # Invalid transformations may result from insufficient geometry.
    if "nan" in message or "infinite" in message or "non-finite" in message:
        return (
            "The estimated transformation was not finite. Common causes are too few "
            "or poorly distributed points, invalid surface normals, insufficient "
            "overlap, or geometry that does not constrain all transformation axes."
        )
    
    # Memory problems can be addressed by tiling or stronger reduction.
    if isinstance(error, MemoryError) or "out of memory" in message:
        return (
            "The process ran out of memory. Consier reducing the "
            "cloud more aggressively by increasing core_point_spacing."
        )
    
    # For other errors, we suggest more general checks.
    return (
        "No specific diagnosis is available for this exception. Check the final "
        "traceback entries first, then verify input paths, coordinate systems, point cloud "
        "overlap, mask overlap, and the registration thresholds."
    )


def write_registration_failure_note(
    tracker, reference_epoch, moving_epoch, error, config=None
):
    """Persist a readable diagnostic for one unsuccessful registration pair."""

    # Store the note with the incomplete registration outputs.
    pair_folder = Path(tracker.get("02_registration_path")) / moving_epoch["name"]
    pair_folder.mkdir(parents=True, exist_ok=True)
    note_path = pair_folder / REGISTRATION_FAILURE_NOTE
    # Include the settings that are relevant for registration.
    config = config or {}
    current_stage = getattr(error, "configuration_stage", "register_epochs")
    register_config = config.get("register_epochs", {})
    mask_config = config.get("masks", {}).get("stable_area_mask", {})
    diagnostic_config = {
        "stable_area_mask": mask_config,
        "pairing": register_config.get("pairing"),
        "registration_stages": register_config.get("registration_stages", {}),
        "registration_error": register_config.get("registration_error", {}),
    }
    # Write a short explanation and the full error details.
    note_path.write_text(
        "REGISTRATION FAILED\n"
        "===================\n\n"
        "What happened\n"
        "-------------\n"
        "The pipeline could not calculate a valid transformation for this pair.\n"
        "Outputs in this folder are incomplete and must not be used.\n\n"
        f"Reference epoch: {reference_epoch['name']}\n"
        f"Reference file: {reference_epoch.get('recent_for_pairwise_comparison', 'unknown')}\n"
        f"Moving epoch: {moving_epoch['name']}\n"
        f"Moving file: {moving_epoch.get('recent_for_pairwise_comparison', 'unknown')}\n"
        f"Time: {datetime.now().astimezone().isoformat()}\n\n"
        "Current configuration stage\n"
        "----------------------------\n"
        f"{current_stage}\n\n"
        "Immediate error\n"
        "---------------\n"
        f"{type(error).__name__}: {error}\n\n"
        "Likely explanation\n"
        "------------------\n"
        f"{_registration_failure_guidance(error)}\n\n"
        "How to retry\n"
        "------------\n"
        "1. Correct the input, mask, coordinate system, or registration settings.\n"
        "2. Run the pipeline again. Changed inputs or settings trigger a new attempt.\n"
        "3. To retry with the same inputs and settings, set recompute=true on "
        "register_epochs, the affected registration stage, the stable-area mask, "
        "or registration_error.\n\n"
        "Relevant configuration\n"
        "----------------------\n"
        f"{json.dumps(diagnostic_config, indent=2, default=str)}\n\n"
        "Technical traceback\n"
        "-------------------\n"
        f"{traceback.format_exc()}",
        encoding="utf-8",
    )
    return note_path


def run_pipeline(config_path):
    """Run the existing point-cloud workflow from an external JSON config."""

    from data_handler import get_tracker, load_config_and_templates, setup_project_structure
    from helpers import atomic_output

    config = load_config_and_templates(config_path)
    tracker = get_tracker(config)
    # Only registration errors restored or computed in this run can affect M3C2.
    for key in list(tracker.results):
        if key.endswith("_registration_error"):
            del tracker.results[key]
    project_path = setup_project_structure(config, tracker)

    summary = {
        "status": "failed",
        "preprocessing": [],
        "registration": [],
        "change_analysis": [],
    }
    try:
        _run_configured_pipeline(config, tracker, summary)
    except (Exception, KeyboardInterrupt) as error:
        summary["error"] = {
            "configuration_stage": getattr(error, "configuration_stage", None),
            "error_type": type(error).__name__,
            "error": str(error),
        }
        raise
    else:
        complete = all(
            outcome["status"] == "succeeded"
            for stage in ("preprocessing", "registration", "change_analysis")
            for outcome in summary[stage]
        )
        summary["status"] = "succeeded" if complete else "incomplete"
    finally:
        with atomic_output(project_path / "run_summary.json") as temporary:
            temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        tracker.results["run_summary"] = summary
    return tracker


def _pair_outcomes(pairs, other_epoch_key, stages):
    return [
        {
            "reference_epoch": reference["name"],
            other_epoch_key: other["name"],
            "status": "skipped",
            "reason": "Pipeline stopped before this pair.",
            "stages": dict.fromkeys(stages, "skipped"),
        }
        for reference, other in pairs
    ]


def _run_configured_pipeline(config, tracker, summary):
    # Load processing functions only when the pipeline is started.
    from data_handler import (
        get_epochs,
        pair_epochs,
        preprocess_epoch,
        register_epoch_pair,
        registration_attempt_signature,
        registration_error_settings,
        registration_recompute_flags,
        run_change_analysis,
        setup_tiling,
    )
    from helpers import run_configured_stage

    # Stage 2: discover epoch folders and their LAS/LAZ point clouds.
    epochs = run_configured_stage("epoch_folder", get_epochs, config, tracker)
    summary["preprocessing"] = [{"epoch": epoch["name"], "status": "skipped"} for epoch in epochs]

    # Validate both pairing requests before processing point clouds.
    registration_stages = (
        config.get("register_epochs", {}).get("registration_stages", {})
    )
    change_analysis_stages = (
        config.get("change_analysis", {}).get("change_analysis_stages", {})
    )
    # DEFAULT PARAMETER: Registration error calculation is disabled.
    registration_error_enabled = bool(
        config.get("register_epochs", {})
        .get("registration_error", {})
        .get("use", False)
    )
    register_config = config.get("register_epochs", {})
    registration_pairs = []
    if registration_stages or registration_error_enabled:
        registration_pairs = run_configured_stage("register_epochs", pair_epochs, epochs, config)
        stage_keys = [f"register_epochs.registration_stages.{name}" for name in registration_stages]
        error_config, error_key = registration_error_settings(config)
        if error_config.get("use", False):
            stage_keys.append(error_key)
        summary["registration"] = _pair_outcomes(registration_pairs, "moving_epoch", stage_keys)

    change_pairs = []
    if change_analysis_stages:
        change_pairs = run_configured_stage(
            "change_analysis", pair_epochs, epochs, config, config_key="change_analysis"
        )
        stage_keys = [
            f"change_analysis.change_analysis_stages.{name}" for name in change_analysis_stages
        ]
        summary["change_analysis"] = _pair_outcomes(change_pairs, "changed_epoch", stage_keys)

    run_configured_stage("tiling", setup_tiling, epochs, config, tracker)

    # Stage 3: clean, merge, and reduce every epoch independently.
    for epoch, outcome in zip(epochs, summary["preprocessing"]):
        outcome["status"] = "failed"
        run_configured_stage("preprocess_epochs", preprocess_epoch, epoch, config, tracker)
        outcome["status"] = "succeeded"

    # Stage 4: align each configured registration pair and save its transform.
    registration_pairing = (
        register_config.get("pairing")
        or register_config.get("reference_epoch", {})
    )
    # DEFAULT PARAMETER: Pair consecutive epochs.
    fixed_registration_reference = bool(registration_pairing.get("fixed", False))
    # Recompute settings allows us to repeat failed registrations.
    registration_recompute_requested = any(registration_recompute_flags(config))
    # Record failed epochs and exclude them from change analysis.
    failed_registration_epochs = set()
    if registration_pairs:
        tracker.put(
            "registration_reference_epoch_name",
            registration_pairs[0][0]["name"],
        )
        registration_outcomes = summary["registration"]
        for (reference_epoch, moving_epoch), outcome in zip(registration_pairs, registration_outcomes):
            operation = "Registration" if registration_stages else "Registration error"
            print(f"{operation}: {reference_epoch['name']} - {moving_epoch['name']}")
            # Skip an unchanged previous failure unless recomputation was requested.
            failure_note = (
                Path(tracker.get("02_registration_path"))
                / moving_epoch["name"]
                / REGISTRATION_FAILURE_NOTE
            )
            status_key = f"{reference_epoch['name']}_{moving_epoch['name']}_registration_status"
            epoch_pair = (reference_epoch, moving_epoch)
            attempt_signature = registration_attempt_signature(epoch_pair, config, tracker)
            previous_status = tracker.results.get(status_key, {})
            if (
                failure_note.exists()
                and not registration_recompute_requested
                and not reference_epoch.get("preprocessing_recomputed")
                and not moving_epoch.get("preprocessing_recomputed")
                and not reference_epoch.get("registration_recomputed")
                and previous_status.get("signature") == attempt_signature
            ):
                outcome["reason"] = "Unchanged registration failure from a previous run."
                outcome["note"] = str(failure_note)
                print(
                    f"Skipping previously failed {operation.lower()} "
                    f"(recompute is false): {reference_epoch['name']} - "
                    f"{moving_epoch['name']}. See {failure_note}"
                )
                failed_registration_epochs.add(moving_epoch["name"])
                if not fixed_registration_reference:
                    raise RuntimeError(
                        "Cannot continue consecutive registration after a "
                        f"previous failure. See {failure_note} or set "
                        "recompute to true to retry."
                    )
                continue
            # We register one pair and store errors if it fails.
            pair_status = {
                "status": outcome["status"],
                "reference_epoch": outcome["reference_epoch"],
                "moving_epoch": outcome["moving_epoch"],
            }
            try:
                run_configured_stage(
                    "register_epochs",
                    register_epoch_pair,
                    epoch_pair,
                    config,
                    tracker,
                )
            except (Exception, KeyboardInterrupt) as error:
                try:
                    note_path = write_registration_failure_note(
                        tracker, reference_epoch, moving_epoch, error, config
                    )
                except Exception as note_error:
                    note_path = failure_note
                    print(
                        f"Could not write registration failure note to "
                        f"{note_path}: {note_error}"
                    )
                # Also store the failure in the pipeline state.
                current_stage = getattr(error, "configuration_stage", "register_epochs")
                pair_status.update(
                    status="failed",
                    configuration_stage=current_stage,
                    error_type=type(error).__name__,
                    error=str(error),
                    note=str(note_path),
                )
                tracker.record(status_key, {**pair_status, "signature": attempt_signature})
                outcome.pop("reason")
                outcome.update(pair_status)
                stage_statuses = outcome["stages"]
                for index, stage_key in enumerate(stage_statuses):
                    if current_stage == stage_key or current_stage.startswith(stage_key + "."):
                        stage_statuses.update(dict.fromkeys(list(stage_statuses)[:index], "succeeded"))
                        stage_statuses[stage_key] = "failed"
                        break
                print(
                    f"Registration failed during {current_stage}. "
                    f"Details written to {note_path}"
                )
                # An interrupt stops the pipeline; fixed-reference failures can be skipped.
                if isinstance(error, KeyboardInterrupt):
                    raise
                if not fixed_registration_reference:
                    raise
                failed_registration_epochs.add(moving_epoch["name"])
                continue
            # A successful retry removes the previous error note.
            if failure_note.exists():
                failure_note.unlink()
            pair_status["status"] = "succeeded"
            outcome.pop("reason")
            outcome.update(pair_status)
            outcome["stages"] = dict.fromkeys(outcome["stages"], "succeeded")
            tracker.record(status_key, pair_status)
    elif change_analysis_stages:
        # Without registration, we assume that the point clouds are aligned.
        for epoch in epochs:
            tracker.put(
                f"{epoch['name']}_registered_point_cloud",
                epoch["recent_for_pairwise_comparison"],
            )

    # Stage 5: run every configured change analysis pair.
    if change_pairs:
        change_outcomes = summary["change_analysis"]
        for (reference_epoch, changed_epoch), outcome in zip(change_pairs, change_outcomes):
            # Exclude pairs with failed registrations.
            if (
                reference_epoch["name"] in failed_registration_epochs
                or changed_epoch["name"] in failed_registration_epochs
            ):
                outcome["reason"] = "An epoch in the pair failed registration."
                print(
                    f"Skipping change analysis after registration failure: "
                    f"{reference_epoch['name']} - {changed_epoch['name']}"
                )
                continue
            print(f"Change analysis: {reference_epoch['name']} - {changed_epoch['name']}")
            outcome.pop("reason")
            outcome["status"] = "failed"
            try:
                run_configured_stage(
                    "change_analysis",
                    run_change_analysis,
                    (reference_epoch, changed_epoch),
                    config,
                    tracker,
                    stage_statuses=outcome["stages"],
                )
            except (Exception, KeyboardInterrupt) as error:
                current_stage = getattr(error, "configuration_stage", "change_analysis")
                outcome["configuration_stage"] = current_stage
                if current_stage in outcome["stages"]:
                    outcome["stages"][current_stage] = "failed"
                raise
            outcome["status"] = "succeeded"


def main():
    """Parse the configuration path and execute the pipeline."""

    # DEFAULT PARAMETER: The command expects one JSON configuration path.
    parser = argparse.ArgumentParser(description="Run py4dpipeline on multi-epoch point clouds.")
    parser.add_argument("config", help="Path to a JSON pipeline configuration file.")
    args = parser.parse_args()
    tracker = run_pipeline(args.config)
    return 0 if tracker.results["run_summary"]["status"] == "succeeded" else 1


# We start the pipeline only when this file is run directly.
if __name__ == "__main__":
    raise SystemExit(main())
