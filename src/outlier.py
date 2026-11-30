import laspy
import py4dgeo
from pathlib import Path
from helpers import save_vapc
from tiling import process_tiles, resolve_tiling

# Disable details to keep the output clear.
py4dgeo.enable_trace(False)
py4dgeo.enable_timeit(False)

def remove_outliers(
    method: str,
    infile: str,
    outfile: str,
    settings: dict,
    additional_dimensions: dict = None,
    tiling_settings: dict = None,
):
    """Remove scan outliers with SOR and save the cleaned point cloud."""

    # Check the selected method before loading the point cloud.
    if method is None:
        raise ValueError("Please provide an outlier removal method.")
    method_name = method.lower().strip()
    if method_name not in ("sor", "scor"):
        raise ValueError(
            f"Method {method} not supported. Please choose 'sor'."
        )
    additional_dimensions = additional_dimensions or {}

    # Decide on tiling if settings are provided.
    if tiling_settings:
        # DEFAULT PARAMETER: Outlier removal uses a memory factor of 16.0.
        tiling_settings = resolve_tiling(
            tiling_settings,
            [infile],
            tiling_settings.get("memory_factor", 16.0),
            f"Outlier removal {Path(infile).name}",
    )

    def remove_outliers_tile(current_infile, current_outfile):
        # Keep the input point format and load its additional attributes.
        with laspy.open(current_infile) as input_las:
            source_header = input_las.header
        epoch = py4dgeo.read_from_las(current_infile, additional_dimensions=additional_dimensions)
        method_settings = dict(settings or {})

        # SOR directly returns the filtered epoch.
        if method_name == "sor":
            clean_epoch, _ = py4dgeo.statistical_outlier_removal(
                epoch,
                remove_points=True,
                **method_settings,
            )
        elif method_name == "scor":
            # ScOR support can be added here in the future.
            raise NotImplementedError("ScOR outlier removal is not supported yet")

        # DEFAULT PARAMETER: 99.51 is unused because no reduction follows.
        save_vapc(
            py4dgeo.Vapc(clean_epoch, voxel_size=99.51),
            current_outfile,
            source_header=source_header,
        )

    # Tile buffers provide neighbors along tile boundaries.
    if tiling_settings and tiling_settings.get("enabled", False):
        if "buffer" not in tiling_settings:
            raise ValueError("Tile-wise outlier removal requires a buffer")
        return process_tiles(
            infile, outfile, remove_outliers_tile, tiling_settings, float(tiling_settings["buffer"]),
            operation_settings=(method_name, settings or {}, additional_dimensions),
        )

    # Without tiling, process the complete cloud.
    return remove_outliers_tile(infile, outfile)
