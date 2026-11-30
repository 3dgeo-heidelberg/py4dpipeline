# py4dpipeline

py4dpipeline is a configuration-driven Python pipeline for preparing,
registering, and comparing multi-epoch LAS/LAZ point clouds. It accepts TLS, ALS, UAV
photogrammetry, UAV LiDAR, and other sources once all files use compatible
coordinates and units. Processing is Python-native and built primarily on
[`py4dgeo`](https://github.com/3dgeo-heidelberg/py4dgeo).

This README is the single start page and configuration reference.

> [!IMPORTANT]
> Every epoch and mask must already use the same coordinate reference system
> (CRS) and linear unit to run py4dpipeline.

## Find something quickly

- [Run in five minutes](#run-in-five-minutes)
- [Pipeline at a glance](#pipeline-at-a-glance)
- [Methods and implementation links](#methods-and-implementation-links)
- [Parameter selection guide](#parameter-selection-guide)
- [Extensively tested workflow: Äußeres Hochebenkar (AHK)](#extensively-tested-workflow-ahk)
- [Detailed reference](#detailed-reference)
- [Installation, input, execution, outputs, and restart](#installation-and-operation)
- [Configuration structure, profiles, pairing, and shared controls](#configuration-and-pairing)
- [Preprocessing, merge, and subsampling](#preprocessing-reference)
- [Stable and unstable masks](#mask-reference)
- [Registration](#registration-reference)
- [Registration error and change analysis](#change-reference)
- [Tiling and memory](#tiling-reference)
- [Troubleshooting](#troubleshooting-reference)
- [Extended pipeline flowchart](#extended-pipeline-flowchart)
- [Citation](#citation)
- [Acknowledgments](ACKNOWLEDGMENTS.md)

## Pipeline at a glance

```mermaid
flowchart LR
    A[1. Epoch point clouds<br/>LAS / LAZ] --> B[2. Prepare clouds<br/>preprocess, merge, subsample]
    B --> C[3. Align epochs<br/>optional registration]
    C --> D[4. Analyze change<br/>M3C2, C2C, occupancy difference]
```

*Figure 1. The four core phases of py4dpipeline.*

Registration and change analysis are optional. If registration stages are
omitted, change analysis assumes that the input epochs are already aligned.
See the [extended pipeline flowchart](#extended-pipeline-flowchart) for optional
branches, intermediate products, and registration-error estimation.

## Run in five minutes

### 1. Install

In a Miniforge Prompt or initialized shell:

```text
mamba create -n py4dpipeline_env python=3.12 -c conda-forge
mamba activate py4dpipeline_env
mamba install -c conda-forge numpy numba laspy lazrs-python psutil tqdm
python -m pip install py4dgeo
```

### 2. Organize the inputs

```text
project_data/
|-- epochs/
|   |-- 2023-06-15/
|   |   |-- scan_01.laz
|   |   `-- scan_02.laz
|   `-- 2024-06-20/
|       `-- point_cloud.laz
`-- masks/
    |-- stable_area.laz
    `-- change_area.laz
```

Each immediate child of `epoch_folder` containing `.las` or `.laz` files is
one epoch. Epochs and files are sorted by name; ISO dates (`YYYY-MM-DD`) are a
safe convention. Keep masks outside `epoch_folder` or they will be discovered
as epochs. All files in one epoch folder are treated as scans of that epoch:
py4dpipeline preprocesses them individually, then merges them into one epoch cloud
before registration. This step does not align the scans. Files in the same
folder must already be co-registered in a common coordinate frame. py4dpipeline
registers the resulting epoch cloud against another epoch, not the individual
files within an epoch.

### 3. Copy a configuration

Choose the closest starting point:

| Goal | Configuration |
|---|---|
| Äußeres Hochebenkar (AHK) | [`configuration/ahk.json`](configuration/ahk.json) |
| Complete generic workflow | [`configuration/examples/complete_pipeline.json`](configuration/examples/complete_pipeline.json) |
| Preprocessing only | [`configuration/examples/preprocessing_only.json`](configuration/examples/preprocessing_only.json) |
| Registration only | [`configuration/examples/coregistration_only.json`](configuration/examples/coregistration_only.json) |
| Change analysis only | [`configuration/examples/change_analysis_only.json`](configuration/examples/change_analysis_only.json) |
| Grossglockner | [`configuration/grossglockner.json`](configuration/grossglockner.json) |
| Leferenz | [`configuration/leferenz.json`](configuration/leferenz.json) |

At minimum, change:

```json
{
  "project_name": "my_project",
  "output_dir": "D:\\py4dpipeline_results",
  "epoch_folder": "D:\\py4dpipeline_data\\epochs"
}
```

### 4. Run from the repository root

```text
python src/pipeline.py configuration/my_project.json
```

Use `python src/pipeline.py --help` to verify that the environment and entry
point are available.

### 5. Check the results

Depending on the requested steps, py4dpipeline writes preprocessed point clouds
(LAS/LAZ), registered point clouds (LAS/LAZ), transformation matrices (CSV),
optional registration-error products, and point clouds with calculated change
values (LAZ).

```text
<output_dir>/<project_name>/
|-- pipeline_state.json
|-- run_summary.json
|-- 01_epoch_preprocessing/<epoch>/
|-- 02_registration/<epoch>/
|   |-- <cloud>_registered.las-or-laz
|   |-- final_trafo_<reference>_<epoch>.csv
|   `-- optional registration-error products
`-- 03_change_analysis/<changed-epoch>/
    `-- <reference>_<changed-epoch>_<stage>_change.laz
```

Completed outputs are reused when their inputs and settings match. Set
`"recompute": true` to rebuild a step and its dependents. For batch jobs, use
the CLI exit code and `run_summary.json`, which records which work succeeded,
failed, or was skipped. Exit code 0 means all requested work completed.

## Methods and implementation links

### Preprocessing and spatial selection

| Method | Purpose | py4dpipeline usage | py4dgeo |
|---|---|---|---|
| `subsample` | Reduce density to one representative point per occupied voxel. | [`subsample_point_cloud`](src/point_cloud_utils.py#L130) | [`Vapc.reduce_to_feature`](https://py4dgeo.readthedocs.io/en/stable/pythonapi.html#py4dgeo.Vapc)|
| `sor` | Remove statistical nearest-neighbor outliers. | [`remove_outliers`](src/outlier.py#L11) | [`statistical_outlier_removal`](https://py4dgeo.readthedocs.io/en/stable/pythonapi.html#py4dgeo.statistical_outlier_removal) |
| Voxel mask | Keep points that fall inside occupied mask voxels; `buffer_size` can add neighboring voxel layers. | [`mask_point_cloud`](src/point_cloud_utils.py#L224) | [`Vapc.select_by_mask`](https://py4dgeo.readthedocs.io/en/stable/pythonapi.html#py4dgeo.Vapc.select_by_mask)|

### Registration

| Method | Purpose | py4dpipeline usage | py4dgeo |
|---|---|---|---|
| `icp` | General point-to-point refinement for already overlapping clouds. | [`register_point_clouds`](src/registration.py#L39) | [`iterative_closest_point`](https://github.com/3dgeo-heidelberg/py4dgeo/blob/main/src/py4dgeo/registration.py) |
| `point_to_plane_icp` | Fine alignment using distances to local surface planes. | [`register_point_clouds`](src/registration.py#L39) | [`point_to_plane_icp`](https://github.com/3dgeo-heidelberg/py4dgeo/blob/main/src/py4dgeo/registration.py) |
| `icp_with_stable_areas` | Align partially changing terrain using automatically identified stable areas. | [`register_point_clouds`](src/registration.py#L39) | [`icp_with_stable_areas`](https://py4dgeo.readthedocs.io/en/stable/registration.html#icp-algorithm-with-stable-areas) |

### Change analysis

| Method | Purpose | py4dpipeline implementation | py4dgeo implementation/API |
|---|---|---|---|
| `m3c2` | Calculate signed change along local surface normals. | [`run_m3c2`](src/change_analysis.py#L189) | [`M3C2`](https://py4dgeo.readthedocs.io/en/stable/pythonapi.html#py4dgeo.M3C2), [source](https://github.com/3dgeo-heidelberg/py4dgeo/blob/main/src/py4dgeo/m3c2.py) |
| `c2c` | Calculate nearest-neighbor cloud-to-cloud distances. | [`run_c2c`](src/change_analysis.py#L198) | [`C2C`](https://py4dgeo.readthedocs.io/en/stable/pythonapi.html#py4dgeo.C2C) |
| `occupancy` | Calculate voxel occupancy differences: reference-only, changed-only, or shared. `delta_vapc` remains an accepted technical alias. | [`run_occupancy_difference`](src/change_analysis.py#L207) | [`Vapc.delta_vapc`](https://py4dgeo.readthedocs.io/en/stable/pythonapi.html#py4dgeo.Vapc)|

Change analysis method aliases are as follows:
`cloud_to_cloud`, `nn`, `nearest_neighbor`, and `nearest_neighbour` become
`c2c`. For occupancy difference, prefer `occupancy`; `delta_vapc` is also
accepted and names the underlying py4dgeo operation.

## Parameter selection guide

The tables below group every user-facing parameter by pipeline step and method.
`Selected AHK value` shows one extensively tested configuration for the study
site Äußeres Hochebenkar (AHK), a rock glacier in the Austrian Alps. It is not
a universal default. Distance parameters use the point cloud's coordinate unit.

In the recommendations, **point spacing** means a representative nearest-
neighbor spacing in the cloud entering that operation. A voxel size is a useful
proxy, but it does not guarantee a fixed Euclidean point spacing. Rules such as
`4 × point spacing` are tested py4dpipeline starting heuristics unless explicitly
identified as py4dgeo guidance.

### Project and controls shared by processing steps

| Parameter | What it controls and why | How to select it |
|---|---|---|---|
| `project_name` | Names the project folder below `output_dir`. | Use a unique, filesystem-safe name; changing it starts an independent result workspace. |
| `output_dir` | Parent directory for all results. | Use an absolute path on a disk with sufficient free space. |
| `epoch_folder` | Parent whose immediate child folders are epochs. | Use an absolute path; keep masks outside this directory. |
| `parameter_config` | Loads a reusable JSON profile before site-specific overrides. | Omit for a self-contained config; use when several sites share parameter sets. |
| `method` | Selects the algorithm for the named stage. | Use only a value listed in [Methods and implementation links](#methods-and-implementation-links). |
| `settings` | Contains parameters passed to the selected method. | Include parameters explicitly for reproducibility. |
| `recompute` | Rebuilds an existing step output. | Keep `false`; set `true` only for the affected rebuild, then restore `false`. |
| `register_epochs.recompute` | Rebuilds the complete registration pair. | Use when any registration transform must be recalculated. |

### Epoch pairing - registration and change analysis

| Parameter | What it controls and why | How to select it | Selected AHK value |
|---|---|---|---|
| `fixed` | `true` compares every epoch with one reference; `false` compares chronological neighbors. | Use fixed pairing for one stable baseline; consecutive pairing for interval-to-interval change. | Registration `true`; change `false` |
| `reference_epoch_index` | Zero-based fixed-reference index in the sorted epoch-folder list. | Choose the best-quality epoch with stable geometry and common overlap; Commonly `0`. Ignored for consecutive pairing. | `0` |

### Preprocessing - voxel subsampling (`subsample`)

| Parameter | What it controls and why | How to select it | Selected AHK value |
|---|---|---|---|
| `voxel_size` | Voxel edge and resulting density scale; larger values reduce memory and remove more small detail. | Set near the desired output resolution and no larger than the smallest feature that must remain. | `0.05` m |
| `subsampling_method` | Chooses the point or generated position representing each occupied voxel. | Prefer `closest_to_centroids` to retain real measured coordinates and original LAS attributes. Use `centroid` or `voxel_center` only when synthetic positions are intended. | `closest_to_centroids` |
| `subsample_merged_epochs.subsample` | Runs one spatial subsampling step after all files in an epoch are merged. | Enable for multi-file epochs or overlapping scans; disable when the merged cloud must retain full density. | `true` |
| `merge_epochs.recompute` | Recreates epoch merges. | Keep `false`; enable only after an input or upstream preprocessing change. | Omitted / `false` |

### Preprocessing - statistical outlier removal (`sor`)

| Parameter | What it controls and why | How to select it | Recommended start / AHK |
|---|---|---|---|
| `k` | Number of neighbors used for each point's mean-distance statistic. Larger values make the test less local. | Start at `8` on a representative crop. Increase moderately for broad isolated noise; keep it low enough to preserve thin edges and small objects. | `8`; not used by AHK |
| `std_dev_multiplier` | Global rejection threshold: smaller value removes more points, larger value retains more. | Start at `1.0`. Raise it if valid sparse zones or boundaries disappear; lower it if isolated spikes remain. Density gradients require particular care (or prior subsampling). | `1.0`; not used by AHK |
| `tiling.buffer` | Supplies neighbors across tile boundaries. | When SOR is tiled, use at least a high-percentile distance to the `k`th neighbor; there is no universal numeric value. | Not used by AHK |

py4dpipeline always removes the detected SOR outliers; `remove_points` is managed by
the pipeline and is not a configuration parameter.

### Spatial masks - stable and unstable areas

| Parameter | What it controls and why | How to select it | Selected AHK value |
|---|---|---|---|
| `use` | Enables a stable mask for registration or an unstable/AOI mask for change analysis. | Enable only after verifying spatial overlap. Registration error uses the stable path even when stable `use` is `false`. | Both `false`; stable path used for error |
| `path` | LAS/LAZ cloud whose occupied voxels define the selected area. | Use an absolute path, common CRS/units, and keep it outside `epoch_folder`. A stable path is required for registration error. | Stable path set; unstable empty |
| `settings.voxel_size` | Spatial detail and tolerance of mask-to-cloud matching. | Start near the processed cloud spacing; increase only for known mismatch. Set it explicitly. | `0.10` m for a `0.05` m cloud |
| `settings.buffer_size` | Adds this many neighboring voxel layers around the mask. Physical reach per axis is `buffer_size × voxel_size`. | Start at `1`; increase only for a known offset or desired boundary margin. | `0` implicitly |
| `recompute` | Recreates mask-dependent products. | Normally `false`; registration-mask recomputation can trigger complete pair registration. | `false` |

Registration-stage `mask` values recursively override the global stable mask,
which permits a broader coarse mask and a more precise fine mask.

### Registration - shared, point-to-point ICP, and point-to-plane ICP

| Method | Parameter | What it controls and why | How to select it | Selected AHK value |
|---|---|---|---|---|
| All registration methods | `core_point_spacing` | Voxel-reduces both registration clouds before ICP; omitted uses every point. | Start at about `1-2 ×` processed point spacing; enlarge for a coarse stage. Required for tiled registration. | `0.10` m = `2 × 0.05` m |
| `icp`, `point_to_plane_icp` | `max_iterations` | Hard iteration cap; more iterations cannot repair poor initial overlap. | Start at py4dgeo's `50`; increase only when monitored convergence still improves. | Not used |
| `icp`, `point_to_plane_icp` | `tolerance` | Stops when the change in mean nearest-neighbor error falls below this value; it is not final registration accuracy. | Set explicitly near the desired convergence precision, but not below meaningful data precision. py4dgeo default: `0.00001`. | Not used |
| `point_to_plane_icp` | `normal_radius` | Radius for normals on the registration-reduced cloud. | Tested start: about `4 × core_point_spacing`; increase for noisy/sparse surfaces, decrease to avoid crossing corners or unrelated surfaces. | Not used; equivalent tested ratio is `4 ×` |

Standard ICP methods need reasonable initial alignment and overlap; they expose
no correspondence-distance or outlier cutoff in py4dpipeline. Masks and preprocessing
therefore matter more than simply increasing `max_iterations`.

### Registration - ICP with stable areas (`icp_with_stable_areas`)

| Parameter | What it controls and why | How to select it | Selected AHK value |
|---|---|---|---|
| `core_point_spacing` | Registration working density; same shared setting as above. | Start at `1-2 ×` processed spacing. | `0.10` m |
| `normal_radius` | Radius, not diameter, of the neighborhood used to estimate normals. | Tested py4dpipeline start: `4 × core_point_spacing`; validate normal stability and local geometry. | `0.40` m |
| `initial_distance_threshold` | Upper starting correspondence threshold; too high admits false matches. | Set slightly above expected residual misalignment after any coarse alignment and above `level_of_detection`. | `5.5` m |
| `level_of_detection` | Lower stability threshold tied to measurement and registration uncertainty. | Derive from the acquisition. py4dgeo gives illustrative values of about 0.01 m for short-range TLS, 0.04 m for long-range TLS, and 0.08 m for ALS. | `0.05` m |
| `reference_supervoxel_resolution` | Approximate reference supervoxel size. | py4dgeo recommends roughly `10-20 ×` average point spacing and at least `min_svp_num` points per supervoxel. | `1.0` m |
| `supervoxel_resolution` | Equivalent moving-cloud supervoxel size. | Use the same rule, but choose a different value when moving-cloud density differs. | `1.0` m |
| `min_svp_num` | Minimum support per accepted supervoxel. | Keep the upstream default `10`; raise only when better-supported patches are required and enough patches remain. | `10` |

This method controls iteration internally; `max_iterations` and `tolerance`
cannot be configured for it.

### Registration-error estimation (`m3c2` on stable areas)

`registration_error.mask` overrides the final stable-area mask used for error
estimation, independently of the masks used during registration. It accepts the
same `path`, `settings`, and `tiling` fields as a registration-stage mask; omitted
fields inherit the final stage's mask. `settings.buffer_size` counts voxel layers:
at `voxel_size: 0.1`, use `1` for 0.1 m or `10` for 1 m per axis. Set
`registration_error.recompute: true` to rebuild existing stable-area and error
outputs while reusing valid registration results. Reset it to `false` afterwards.

| Parameter | What it controls and why | How to select it | Selected AHK value |
|---|---|---|---|
| `use` | Calculates the standard deviation of stable-area M3C2 distances and injects it into later M3C2 analyses. | Set explicitly to `true` or `false`. If the entire block is omitted, py4dpipeline may derive it from the first M3C2 change stage. | `true` |
| `method` | Selects the error algorithm. | Use `m3c2`; it is the supported registration-error method. | `m3c2` |
| `core_point_spacing` | Controls the density of stable reference points at which error distances are calculated. | Omit for every stable point; add a deliberate output spacing when runtime is excessive. | Omitted |
| `normal_radii` | Normal-estimation scales on the stable analysis cloud. | Start at least around `4 ×` stable-cloud spacing, then check normal stability. | `[0.25]` m |
| `cyl_radius` | Projection-cylinder radius collecting samples from both epochs. | Choose enough samples in the sparser epoch without crossing surface boundaries; a similar scale to `normal_radii` is a useful first test. | `0.25` m |
| `max_distance` | Search distance along the normal. | Set above the largest plausible residual error plus roughness margin, but below unrelated surfaces. | `1.0` m |
| `recompute` | Recalculates error products while reusing valid registration where possible. | Normally `false`. | `false` |

### Change analysis - M3C2 (`m3c2`)

| Parameter | What it controls and why | How to select it | Selected AHK value |
|---|---|---|---|
| `core_point_spacing` | Output/core-point density only; it does not control source sampling or the normal neighborhood. | Set near the desired map resolution, usually no smaller than source spacing. | `0.25` m |
| `normal_radii` | Candidate normal radii; multiple values let py4dgeo select the scale with greatest planarity per core point. | Use radii large enough for stable normals but smaller than important geometry/change boundaries. Tested start: at least `4 ×` analysis-cloud spacing, then validate. | `[1.0]` m |
| `cyl_radius` | Projection-cylinder radius collecting samples from both epochs. | Ensure representative samples in the sparser epoch without mixing surfaces. As a density check target at least about 10-20 and inspect results. | `1.0` m |
| `max_distance` | Search distance along the normal. | Set above the largest expected absolute change plus roughness/alignment margin; excessive values cost more and may reach unrelated surfaces. | `50` m |
| `orientation_vector` | Orients normal sign consistently; it does not force distances into that direction. | Keep `[0, 0, 1]` for an upward-positive terrain convention; change for another dominant positive direction. | Default `[0, 0, 1]` |
| `registration_error` | Adds alignment uncertainty to M3C2's level of detection. | Normally omit; py4dpipeline injects its measured registration error when available. | Injected automatically |

### Change analysis - C2C (`c2c`)

| Parameter | What it controls and why | How to select it | Recommended start / tested example |
|---|---|---|---|
| `core_point_spacing` | Density of reference points receiving one-way unsigned nearest-neighbor distances. | Set near the desired diagnostic output resolution. | Grossglockner: `2.0` m |
| `max_distance` | Returns `NaN` beyond this nearest-neighbor distance; a finite value is required for tiling. | Set just above the largest plausible nearest-neighbor distance. | Grossglockner: `50` m |
| `correspondence_filter` | `mutual_nearest_neighbors` keeps only mutual nearest neighbors; `none` keeps all valid one-way matches. | Use `none` for complete QA/baseline output; mutual matches for stricter diagnostics with expected gaps. | Default `none` |

C2C is useful as a baseline or quick visual diagnostic. Unlike M3C2,
it provides no signed normal change, roughness averaging, or level of detection.

### Change analysis - occupancy difference (`occupancy`)

| Parameter | What it controls and why | How to select it | Tested example |
|---|---|---|---|
| `voxel_size` | Occupancy-change scale; smaller voxels preserve smaller objects but are more sensitive to sampling and occlusion differences. | Set at or below the smallest occupancy-change object to retain, then verify unchanged areas do not become mostly single-epoch voxels. | Grossglockner: `2.0` m |

The output labels are `1` reference-only, `2` changed-only, and `3` shared.
Occupancy difference does not support tiling. The technical method name
`delta_vapc` remains accepted for compatibility.

### Tiling and memory - global controls

| Parameter | What it controls and why | How to select it | Selected AHK value |
|---|---|---|---|
| `enabled` | Global master switch: `false`, `true`, or `"auto"`. | Prefer `"auto"` for varying datasets; use `true` for a deliberately reproduced grid. | `true` |
| `tile_size` | XY tile edge; `"auto"` derives it from RAM and density. | Start with `"auto"`; use a numeric multiple of every tiled voxel/core spacing for reproducibility. | `40.0` m |
| `origin` | Shared `[x, y]` grid origin. | Omit unless matching an external grid; explicit coordinates must align with tiled spacings. | Auto |
| `chunk_size` | Streaming I/O and merge batch, not points per tile. | Start at `1,000,000`; increase when RAM permits and I/O benefits, lower under memory pressure. | `10,000,000` |
| `max_open_tile_files` | Maximum simultaneous tile writers. | Keep `64`; lower only for operating-system handle limits. | `64` |
| `max_memory_fraction` | Fraction of available RAM used by automatic decisions. | Keep `0.6`; lower to reserve more RAM for other work. | Default `0.6` |
| `max_points_in_memory` | Optional hardware-independent cutoff for `"auto"`. | Usually omit; set only when reproducible thresholds across machines matter. | RAM-derived |
| `min_tile_size`, `max_tile_size` | Bounds automatic tile edges. | Keep `2.0` and `1000.0` unless site/grid constraints require narrower bounds. | Defaults |
| `density_safety_factor` | Makes automatic sizing more conservative than header-average density. | Keep `2.0`; raise for strongly uneven density. | Default `2.0` |
| `tile_memory_factor` | Working-memory multiplier used for automatic tile size. | Keep `20.0` unless profiling supports a change. | Default `20.0` |
| `tile_memory_fraction` | Share of the memory budget targeted by one dense tile. | Keep `0.25`; lower for safer, smaller tiles. | Default `0.25` |
| `keep_tiles` | Retains temporary tile products after success. | Keep `false`; enable only for debugging and plan for extra storage. | `false` |

### Tiling and memory - per-step controls

| Parameter | What it controls and why | How to select it | Selected AHK value |
|---|---|---|---|
| `enabled` | Opts the individual step into global tiling: `false`, `true`, or `"auto"`. Both levels must activate. | Tile only operations that do not fit comfortably in memory. | Merged subsampling `true`; registration `false` |
| `memory_factor` | Overrides the operation's automatic RAM estimate. | Keep defaults unless profiling: subsampling/masking `8`, registration `12`, SOR `16`, change `20`. | Defaults |
| `buffer` | Neighborhood overlap around each non-overlapping tile core. | Subsampling: `0`; SOR: at least the `k`-neighbor radius; masks: at least `buffer_size × voxel_size`; C2C: at least `max_distance`; M3C2 defaults conservatively to its largest radius/search value. | Method-dependent |


## Extensively tested workflow: AHK

All AHK values below assume projected coordinates in metres.

[`configuration/ahk.json`](configuration/ahk.json) is the most extensively
tested end-to-end py4dpipeline workflow in this repository, combining TLS, ULS, ALS,
and UAV photogrammetry. It has been exercised repeatedly on the large AHK
dataset and is a known working combination of preprocessing, registration,
registration-error estimation, and change analysis. Its values are a reliable
reference for comparable data, but remain site-specific selections rather than
general defaults.

| Stage | Parameter | Selected value | Why it was selected |
|---|---|---:|---|
| Global tiling | `tile_size` | `40.0` | Reproducible 40 m XY tiles for memory-bounded work. |
| Global tiling | `chunk_size` | `10,000,000` | Large streaming batches on the tested hardware. |
| Merged subsampling | `voxel_size` | `0.05` | Retains centimeter-scale geometry at manageable density. |
| Merged subsampling | `subsampling_method` | `closest_to_centroids` | Retains measured points and their attributes. |
| Masks | `voxel_size` | `0.10` | Twice the processed spacing; stable selection is used for registration error. |
| Registration pairing | `fixed` / `reference_epoch_index` | `true` / `3` | Aligns every moving epoch to the fourth epoch in the sorted list. |
| Stable-area ICP | `core_point_spacing` | `0.10` | Twice the 0.05 m processed spacing. |
| Stable-area ICP | `normal_radius` | `0.40` | Four times the registration spacing. |
| Stable-area ICP | `initial_distance_threshold` | `5.5` | Covers the observed large residual initial offset. |
| Stable-area ICP | `level_of_detection` | `0.05` | Matches the selected uncertainty scale. |
| Stable-area ICP | `reference_supervoxel_resolution` | `1.0` | Ten times registration spacing and twenty times processed spacing. |
| Stable-area ICP | `supervoxel_resolution` | `1.0` | Same tested scale for the moving epochs. |
| Stable-area ICP | `min_svp_num` | `10` | Upstream default and tested support threshold. |
| Registration error M3C2 | `core_point_spacing` | Omitted | Evaluates every stable reference point. |
| Registration error M3C2 | `normal_radii` | `[0.25]` | Five times the 0.05 m stable-cloud spacing. |
| Registration error M3C2 | `cyl_radius` | `0.25` | Same scale as the stable-area normal radius. |
| Registration error M3C2 | `max_distance` | `1.0` | Covers plausible residual error without the 50 m change search. |
| Change pairing | `fixed` / `reference_epoch_index` | `true` / `3` | Measures change relative to the same fourth epoch. |
| Change M3C2 | `core_point_spacing` | `0.25` | Five times processed spacing for useful output density. |
| Change M3C2 | `normal_radii` | `[1.0]` | Tested terrain-normal scale. |
| Change M3C2 | `cyl_radius` | `1.0` | Collects representative samples at the tested density. |
| Change M3C2 | `max_distance` | `50` | Covers the largest expected site change. |

## Detailed reference

Click a dropdown heading to read its section.

<details id="installation-and-operation">
<summary><strong>Installation and operation</strong> — Python, dependencies, input layout, paths, run, outputs, restart, attributes</summary>

### Requirements

| Requirement | Purpose |
|---|---|
| Python 3.12 | Current documented runtime |
| `py4dgeo` | Voxel processing, outlier filtering, registration, and change analysis |
| `numpy`, `numba` | Numerical operations and acceleration |
| `laspy`, `lazrs-python` | LAS/LAZ input and output |
| `psutil` | Available-memory detection for automatic tiling |
| `tqdm` | Progress reporting |

py4dpipeline currently runs directly from this repository; it is not installed as a
Python package. Run commands from the repository root containing `README.md`,
`configuration`, and `src`.

Verify the environment:

```text
python -c "import py4dgeo, numpy, numba, laspy, lazrs, psutil, tqdm; print('py4dpipeline dependencies are available')"
python src/pipeline.py --help
```

### Input rules

- Only `.las` and `.laz` files directly inside an epoch folder are processed.
- One epoch may contain one or many files; multiple files are merged.
- All epochs and masks must use the same CRS and coordinate unit.
- Derived LAS/LAZ files keep the source CRS metadata. Change products use the
  reference cloud's CRS.
- The LAS scale and offset must retain enough coordinate precision.
- At least two epochs are needed for registration or change analysis.
- Scalar additional LAS dimensions are detected and preserved when compatible.
- Initial populated-dimension discovery examines at most the first 1,000,000
  points of each file and is cached using source signatures.
- Relative data/output paths are interpreted from the directory where the
  command is run. Absolute production paths are safer.

### Output and restart behavior

| Situation | Behavior |
|---|---|
| A completed output matches the current inputs and settings | Reuse it unless `recompute` is true. |
| A related step has `recompute: true` | Rebuild that operation and dependent products. |
| Process was interrupted | Restore `pipeline_state.json` and reuse completed products. |
| Source files, masks, or processing settings changed | Rebuild affected products. |
| Tiling inputs/settings changed | Recalculate the shared tile grid. |
| Saved transform is non-finite or not 4×4 | Reject it. |
| Fixed-reference registration fails | Write `REGISTRATION_FAILED.txt`, skip that epoch, continue with independent epochs. |
| Consecutive registration fails | Write the failure note and stop because later registrations depend on it. |

Registration saves only the final registered cloud and cumulative transform.
Setting `recompute: true` on `register_epochs`, the stable mask, or any
registration stage reruns the full pair. Changes to inputs or settings also
retry affected failed pairs. A successful retry removes the failure note.
When a configured operation fails, the traceback reports its
dotted JSON key (for example,
`register_epochs.registration_stages.coarse`). Registration failure notes
also show this key under **Current configuration stage**.

</details>

<details id="configuration-and-pairing">
<summary><strong>Configuration and pairing</strong> — project_name, output_dir, epoch_folder, parameter_config, settings, method, recompute, fixed, reference_epoch_index</summary>

### Configuration shape

```json
{
  "project_name": "my_project",
  "output_dir": "D:\\py4dpipeline\\output",
  "epoch_folder": "D:\\py4dpipeline\\epochs",
  "parameter_config": "optional_profile.json",
  "tiling": {},
  "masks": {
    "stable_area_mask": {},
    "unstable_area_mask": {}
  },
  "preprocess_epochs": {},
  "merge_epochs": {},
  "subsample_merged_epochs": {},
  "register_epochs": {
    "pairing": {},
    "registration_stages": {},
    "registration_error": {}
  },
  "change_analysis": {
    "pairing": {},
    "change_analysis_stages": {}
  }
}
```

### Top-level controls

| Key | Default | How to control it | Suggested use |
|---|---:|---|---|
| `project_name` | required | Set a filesystem-safe project name. | Use a new name for an independent run; AHK uses `AHK_25832_evrf2000_5cm`. |
| `output_dir` | required | Set the parent result directory. | Use an absolute path on a disk with enough free space. |
| `epoch_folder` | required | Set the directory whose direct children are epochs. | Keep masks outside it. |
| `parameter_config` | omitted | Point to another JSON profile. | Use for reusable method settings shared by several sites. |

Profiles are resolved relative to the JSON that refers to them. Nested objects
merge recursively; scalar values and lists replace profile values. Profiles
may inherit profiles; cycles are rejected. Values in the site JSON win.

### Shared step controls

| Key | Default | How to control it |
|---|---:|---|
| `method` | method-specific | Select one implemented pipeline value from the method map. |
| `settings` | `{}` | Place method parameters here. Unknown values are generally passed to py4dgeo and may raise `TypeError`. |
| `tiling` | disabled | Opt this individual operation into the shared tile grid. |
| `recompute` | `false` | Set `true` temporarily to rebuild this step; restore `false` afterward. |

Named entries in `preprocess_epochs` and `registration_stages` run in JSON
order. Preprocessing stages form a chain; registration stages form a
cumulative coarse-to-fine chain. Change stages run independently. Stage names
such as `coarse` or `fine` label outputs but do not select methods.

### Pairing

Registration and change analysis have separate pairing blocks:

```json
"pairing": {
  "fixed": true,
  "reference_epoch_index": 0
}
```

| Parameter | Default | Control and suggested choice |
|---|---:|---|
| `fixed` | `false` | `true`: compare every epoch to one reference. `false`: compare chronological neighbors. AHK uses fixed registration and consecutive change. |
| `reference_epoch_index` | `0` | Zero-based index in the sorted epoch-folder list; used only when `fixed` is true. Choose the best common, stable reference. |

Fixed pairs are `0→1`, `0→2`, `0→3`. Consecutive pairs are `0→1`, `1→2`,
`2→3`. Consecutive registration uses each preceding registered epoch, so all
saved outputs remain in the first epoch's coordinate frame.

</details>

<details id="preprocessing-reference">
<summary><strong>Preprocessing, merge, and subsampling</strong> — subsample, sor, voxel_size, subsampling_method, k, std_dev_multiplier, recompute</summary>

Every `preprocess_epochs` entry is applied to each input file separately before
files from the same epoch are merged.

### Voxel subsampling: `subsample`

```json
"subsample": {
  "method": "subsample",
  "settings": {
    "voxel_size": 0.05,
    "subsampling_method": "closest_to_centroids"
  },
  "tiling": {"enabled": true, "buffer": 0.0},
  "recompute": false
}
```

| Parameter | Unit/default | How it controls the result | Suggested value |
|---|---|---|---|
| `voxel_size` | coordinate unit; required | Larger keeps fewer points and removes smaller detail; smaller preserves detail but costs memory/time. | Selected AHK density: `0.05` m. Start at the smallest feature that must remain. |
| `subsampling_method` | default `closest_to_centroids` | Chooses the retained/generated feature per occupied voxel. | `closest_to_centroids` preserves a measured point and its attributes. |

Valid subsampling methods:

| Value | Result |
|---|---|
| `closest_to_centroids` | Measured point closest to the points' centroid; best general default. |
| `closest_to_voxel_centers` | Measured point closest to the geometric voxel center. |
| `centroid` | Generated centroid of points in the voxel. |
| `voxel_center` | Generated geometric voxel-center coordinate. |

### Statistical outlier removal: `sor`

```json
"remove_outliers": {
  "method": "sor",
  "settings": {"k": 8, "std_dev_multiplier": 1.0},
  "recompute": false
}
```

| Parameter | Unit/default | How it controls the result | Suggested value |
|---|---|---|---|
| `k` | neighbors; `8` | Larger evaluates a broader neighborhood and costs more. | Start at `8`; inspect retained noise and thin features. |
| `std_dev_multiplier` | dimensionless; `1.0` | Smaller rejects more points; larger is more permissive. | Start at `1.0`; validate on representative scans. |

py4dpipeline always passes `remove_points=true`; do not add it to `settings`. Tiled SOR
requires an explicit positive `tiling.buffer` large enough to supply neighbors
across tile edges.

### Merge and merged-epoch subsampling

All processed files in an epoch are streamed into one cloud. This is a merge,
not an intra-epoch registration: py4dpipeline estimates and applies no transforms
between the a single epochs input files. Co-register those scans before processing. The merge
uses top-level `tiling.chunk_size` (`1,000,000` by default) and assigns
`point_source_id` from sorted input order.

```json
"merge_epochs": {"recompute": false},
"subsample_merged_epochs": {
  "subsample": true,
  "settings": {
    "voxel_size": 0.05,
    "subsampling_method": "closest_to_centroids"
  },
  "tiling": {"enabled": true},
  "recompute": false
}
```

| Key | Default | Control and suggested choice |
|---|---:|---|
| `merge_epochs.recompute` | `false` | Set `true` to rebuild epoch merges. |
| `subsample_merged_epochs.subsample` | `false` | Enable to normalize density and remove overlap duplicates after merging. AHK: `true`. |
| `settings.voxel_size` | required when enabled | Same rule as voxel subsampling. AHK: `0.05` m. |
| `settings.subsampling_method` | `closest_to_centroids` | Selected AHK value and general recommendation: `closest_to_centroids`. |
| `recompute` | `false` | Rebuild merged subsampling when `true`. |

For a single-file epoch, py4dpipeline skips merged subsampling when a preceding
file-level stage already used the identical voxel size and method.

</details>

<details id="mask-reference">
<summary><strong>Stable and unstable masks</strong> — use, path, voxel_size, buffer_size, recompute, stage mask override</summary>

Masks are LAS/LAZ point clouds whose occupied voxels select input points:

- `stable_area_mask` selects unchanged areas for registration and registration
  error.
- `unstable_area_mask` restricts change analysis to the area of interest.

```json
"masks": {
  "stable_area_mask": {
    "use": true,
    "path": "D:\\py4dpipeline\\masks\\stable_area.laz",
    "settings": {"voxel_size": 0.10, "buffer_size": 0},
    "recompute": false
  },
  "unstable_area_mask": {
    "use": false,
    "path": "",
    "settings": {"voxel_size": 0.10, "buffer_size": 0},
    "recompute": false
  }
}
```

| Parameter | Unit/default | How it controls the result | Suggested value |
|---|---|---|---|
| `use` | boolean; `false` | Enables spatial masking for its normal stage. | The selected AHK workflow does not mask ICP and disables the unstable mask. Its stable path is nevertheless consumed by enabled registration-error estimation. |
| `path` | LAS/LAZ; required when used | Supplies occupied selection voxels. | Use an absolute path `outside epoch_folder`. Registration error always requires a stable mask path. |
| `settings.voxel_size` | coordinate unit; required by masking | Larger tolerates more positional mismatch but selects less precisely. | Selected AHK value: `0.10` m. Set explicitly. |
| `settings.buffer_size` | whole voxels; `0` | Adds `n` neighboring voxel layers around the mask in every direction. | Start at `0`; increase only to tolerate a known mask/cloud offset. |
| `recompute` | boolean; `false` | Recreates mask-dependent outputs. | Normally `false`. |

Physical reach along each axis is `buffer_size × voxel_size`. For example,
`voxel_size: 0.10` and `buffer_size: 3` add a 0.30 m margin in every direction.
The margin follows voxel cells rather than an exact Euclidean distance.

A registration stage can recursively override the global stable mask:

```json
"mask": {
  "use": true,
  "settings": {"voxel_size": 0.50, "buffer_size": 0}
}
```

Use a coarser mask voxel for a coarse stage that still has residual offset and
a finer voxel for precise final selection. The spatial mask and
`icp_with_stable_areas` are independent mechanisms and may be used together.
Masking that selects zero points stops with a targeted error.

</details>

<details id="registration-reference">
<summary><strong>Registration</strong> — icp, point_to_plane_icp, icp_with_stable_areas, core_point_spacing, normal_radius, max_iterations, tolerance, initial_distance_threshold, level_of_detection, reference_supervoxel_resolution, supervoxel_resolution, min_svp_num</summary>

Registration stages run in JSON order and their transformations accumulate.
Each epoch contributes one cloud to registration; files in a multi-file epoch
have already been merged, and are not registered individually. py4dpipeline centers
both epoch clouds before each calculation for numerical stability and rejects
non-finite transformations.

```json
"register_epochs": {
  "pairing": {"fixed": true, "reference_epoch_index": 0},
  "registration_stages": {
    "single": {
      "method": "icp_with_stable_areas",
      "settings": {},
      "recompute": false
    }
  }
}
```

### Choose a method

| Method | Use when | Main caution |
|---|---|---|
| `icp` | Clouds already overlap reasonably and a general point-to-point refinement is sufficient. | Moving terrain or poor initial alignment can bias correspondences. |
| `point_to_plane_icp` | Fine alignment of well-overlapping surfaces with representative normals. | A flat or poorly oriented geometry can cause the solution to become unstable. |
| `icp_with_stable_areas` | Geomorphic scenes contain both stable and changed terrain. | Scale and thresholds must match density, uncertainty, and residual offset. |

### Shared registration setting

| Parameter | Unit/default | How it controls the result | Suggested value |
|---|---|---|---|
| `core_point_spacing` | coordinate unit; omitted = full cloud | Voxel-reduces both clouds before ICP. Smaller is denser, slower, and more memory-intensive. Required for tiled registration. | Selected AHK value: `0.10` m. Always set explicitly for predictable runtime. |

Tiled registration only tiles this reduction; ICP then runs globally on both
reduced clouds. It is not independent per-tile registration.

### Point-to-point ICP: `icp`

```json
"settings": {
  "core_point_spacing": 0.25,
  "max_iterations": 50,
  "tolerance": 0.00001
}
```

| Parameter | Unit/default | How it controls the result | Suggested value |
|---|---|---|---|
| `max_iterations` | iterations; `50` | Hard iteration cap. | Start at `50`; increase only if convergence is still improving. |
| `tolerance` | coordinate unit; `0.00001` | Stops when the change in mean nearest-neighbor error falls below it; it is not the final registration accuracy. | Start with the default. Increase only to stop earlier after confirming that the transform and residuals are stable. |

### Point-to-plane ICP: `point_to_plane_icp`

Uses `core_point_spacing`, `max_iterations`, and `tolerance` above, plus:

| Parameter | Unit/default | How it controls the result | Suggested value |
|---|---|---|---|
| `normal_radius` | coordinate unit; `1.0` in py4dpipeline | Larger stabilizes normals on noisy/sparse data but smooths small geometry. | Tested start: about `4 × core_point_spacing`; then verify normals do not bridge separate surfaces. Apply primarily as a fine stage. |

### Stable-area ICP: `icp_with_stable_areas`

```json
"settings": {
  "core_point_spacing": 0.10,
  "normal_radius": 0.40,
  "initial_distance_threshold": 5.5,
  "level_of_detection": 0.05,
  "reference_supervoxel_resolution": 1.0,
  "supervoxel_resolution": 1.0,
  "min_svp_num": 10
}
```

| Parameter | Unit/default | How it controls the result | Selected value / selection rule |
|---|---|---|---|
| `normal_radius` | coordinate unit; `1.0` in py4dpipeline | Larger stabilizes surface normals; smaller preserves local shape. | Selected AHK value: `0.40` m, or `4 × core_point_spacing`. Verify it does not cross unrelated surfaces. |
| `initial_distance_threshold` | coordinate unit; required | Upper initial correspondence threshold. Larger tolerates more residual offset but can admit wrong matches. | Selected AHK value: `5.5` m. Set above expected pre-registration error and above `level_of_detection`. |
| `level_of_detection` | coordinate unit; required | Lower threshold used by iterative stable-area selection. | Selected AHK value: `0.05` m. Relate it to measurement and registration uncertainty. |
| `reference_supervoxel_resolution` | coordinate unit; required | Approximate reference supervoxel size. | Selected AHK value: `1.0` m. A useful upstream rule is roughly 10–20× source spacing. |
| `supervoxel_resolution` | coordinate unit; required | Approximate moving-cloud supervoxel size. | Selected AHK value: `1.0` m; use a different value when moving density differs. |
| `min_svp_num` | point count; `10` | Rejects supervoxels containing fewer points. | Selected AHK value and upstream default: `10`; ensure chosen voxels actually contain this many. |

This method controls its iterations internally and does not accept the standard
ICP `max_iterations` or `tolerance` settings. For coarse-to-fine registration,
use larger spacings/radii/supervoxels first and smaller values in the following
stage; see [`configuration/grossglockner.json`](configuration/grossglockner.json).

</details>

<details id="change-reference">
<summary><strong>Registration error and change analysis</strong> — m3c2, c2c, occupancy, core_point_spacing, normal_radii, cyl_radius, max_distance, orientation_vector, registration_error, correspondence_filter, voxel_size</summary>

### Registration error

py4dpipeline runs M3C2 on the final stable-area clouds and stores the standard
deviation of the resulting distances as registration error. That scalar is
then injected into every downstream M3C2 stage.

```json
"registration_error": {
  "use": true,
  "method": "m3c2",
  "settings": {
    "normal_radii": [0.25],
    "cyl_radius": 0.25,
    "max_distance": 1.0
  },
  "recompute": false
}
```

| Key | Default | Control and suggested choice |
|---|---:|---|
| `use` | `false` when written explicitly | Enable to estimate and propagate alignment uncertainty. Selected AHK value: `true`. |
| `method` | `m3c2` | Use `m3c2`; this is the supported registration-error method. |
| `settings` | `{}` | Use M3C2 settings below. AHK uses 0.25 m normal/cylinder radii and 1 m search distance. |
| `recompute` | `false` | Recalculate the error while reusing valid registration when possible. |

Registration error requires a valid stable-area mask path even if the global
stable mask has `use: false`. If registration stages are empty, py4dpipeline measures
the existing input alignment without applying a transform.

Write the `registration_error` block explicitly. If the whole block is omitted
and the first change analysis stage is exactly `m3c2`, py4dpipeline can derive settings
from that stage and enable registration-error estimation automatically.

### Change analysis structure

```json
"change_analysis": {
  "pairing": {"fixed": false, "reference_epoch_index": 0},
  "change_analysis_stages": {
    "change": {
      "method": "m3c2",
      "settings": {},
      "recompute": false
    }
  }
}
```

Every named stage is an independent product. Empty `change_analysis_stages`
skips change analysis.

### M3C2: `m3c2`

| Parameter | Unit/default | How it controls the result | Selected value / selection rule |
|---|---|---|---|
| `core_point_spacing` | coordinate unit; omitted = every reference point | Voxel spacing of output/core points. Smaller produces denser output and more work. | AHK change `0.25`; set explicitly. |
| `normal_radii` | list of coordinate units; no useful numeric default | Candidate scales for estimating normal directions. | Selected AHK value: `[1.0]` m. Tested start: at least `4 ×` actual analysis-cloud spacing, while remaining below the feature scale to preserve. Do not derive this from output `core_point_spacing`. |
| `cyl_radius` | coordinate unit; required | Radius used to collect samples from both epochs around each core point. | Selected AHK value: `1.0` m. Choose enough samples from both epochs. |
| `max_distance` | coordinate unit; `0.0` | Search distance along the normal. | Selected AHK value: `50` m; set above the largest expected absolute change without spanning unrelated surfaces. |
| `orientation_vector` | vector; `[0, 0, 1]` | Orients the sign of calculated normals; it does not force measurements into that direction. | Keep for a consistent upward-positive sign on terrain; change the vector when another sign convention is required. |
| `registration_error` | coordinate unit; `0.0` | Adds alignment uncertainty to the level of detection. | Normally omit: py4dpipeline injects the measured value when available. |

Current M3C2 change outputs contain `distance` and `significant`, where
`significant` is true when `abs(distance)` meets the internally calculated
level of detection. Registration-error outputs additionally return the scalar
standard deviation stored in CSV/state.

### Cloud-to-cloud distance: `c2c`

```json
"settings": {
  "core_point_spacing": 0.25,
  "max_distance": 50.0,
  "correspondence_filter": "none"
}
```

| Parameter | Unit/default | How it controls the result | Suggested value |
|---|---|---|---|
| `core_point_spacing` | coordinate unit; omitted = every reference point | Controls result density exactly as for M3C2. | Match the comparison scale; Grossglockner example uses `2.0`. |
| `max_distance` | coordinate unit; infinity | Unmatched points keep a `NaN` distance, including in tiled C2C. Tiled C2C requires a finite, nonnegative value. | Set just above the largest plausible change. Grossglockner uses `50`. |
| `correspondence_filter` | `none` or `mutual_nearest_neighbors`; `none` | Mutual filtering keeps only mutual nearest-neighbor matches. | Start with `none`; use mutual matches for a stricter diagnostic. |

C2C outputs a one-way, unsigned nearest-neighbor `distance` attribute. Use it
as a quick baseline or QA diagnostic; it does not provide an M3C2 level of
detection.

### Occupancy difference: `occupancy`

```json
"coarse_occupancy": {
  "method": "occupancy",
  "settings": {"voxel_size": 2.0},
  "recompute": false
}
```

Use `"method": "occupancy"` in user configurations. The technical
`"method": "delta_vapc"` spelling remains accepted because the implementation
uses py4dgeo's `Vapc.delta_vapc` operation.

| Parameter | Unit/default | How it controls the result | Suggested value |
|---|---|---|---|
| `voxel_size` | coordinate unit; required | Larger summarizes broader occupancy changes; smaller preserves detail and increases sparsity/work. | Grossglockner coarse example: `2.0`; choose from the minimum occupancy-change scale of interest. |

Occupancy difference cannot run tile-wise because unmatched tiles are part of
the result. Its `change` output uses `1` for reference-only voxels, `2` for
moving-only voxels, and `3` for occupied voxels in both epochs. Leave that
stage's `tiling.enabled` false.

</details>

<details id="tiling-reference">
<summary><strong>Tiling and memory</strong> — enabled, tile_size, origin, chunk_size, max_open_tile_files, max_memory_fraction, max_points_in_memory, min_tile_size, max_tile_size, density_safety_factor, tile_memory_factor, tile_memory_fraction, keep_tiles, buffer, memory_factor</summary>

Tiling is opt-in at two levels:

1. Top-level `tiling.enabled` activates the shared grid.
2. The individual operation must also contain `tiling.enabled`.

An operation without its own opt-in runs directly even when global tiling is
enabled.

```json
"tiling": {
  "enabled": true,
  "tile_size": 40.0,
  "chunk_size": 10000000,
  "max_open_tile_files": 64,
  "keep_tiles": false
}
```

### Global tiling parameters

| Parameter | Unit/default | How it controls processing | Selected value / suggestion |
|---|---|---|---|
| `enabled` | boolean or `"auto"`; `false` | Global master switch. `auto` lets opted-in steps compare point count with a RAM limit. | Selected AHK value: `true`; prefer `auto` when input sizes vary. Do not use other strings such as `"fallback"`. |
| `tile_size` | coordinate unit or `"auto"`; auto when enabled | XY tile edge. Larger creates fewer, heavier tiles. | Selected AHK value: `40.0` m; numeric gives reproducible tiling. |
| `origin` | `[x, y]`; grid-aligned input minimum | Fixes the shared XY grid origin. | Usually omit. |
| `chunk_size` | points; `1,000,000` | Streaming I/O batch, not points per tile. Larger can improve throughput but uses more memory. | Selected AHK value: `10,000,000`; reduce if I/O batches pressure RAM. |
| `max_open_tile_files` | files; `64` | Caps simultaneous tile writers. | Selected AHK value and default: `64`; reduce near OS handle limits. |
| `max_memory_fraction` | available-RAM fraction; `0.6` | Budget for `auto` direct-vs-tiled decisions and tile sizing. | Keep `0.6` unless this process must leave more RAM for others. |
| `max_points_in_memory` | points; RAM-derived | Overrides the automatic point threshold. | Usually omit; set for reproducible hardware-independent decisions. |
| `min_tile_size` | coordinate unit; `2.0` | Lower bound for automatic tile size. | Usually omit. |
| `max_tile_size` | coordinate unit; `1000.0` | Upper bound for automatic tile size. | Usually omit. |
| `density_safety_factor` | factor; `2.0` | Inflates header-derived density for conservative automatic sizing. | Increase for very uneven density. |
| `tile_memory_factor` | factor; `20.0` | Estimated working-memory multiplier per tile. | Keep default unless profiling supports a change. |
| `tile_memory_fraction` | fraction; `0.25` | Portion of the global memory budget targeted by one dense tile. | Keep default; lower for safer/smaller tiles. |
| `keep_tiles` | boolean; `false` | Preserves temporary tile products after success. | Selected AHK value: `false`; enable only for debugging because storage use is large. |

Automatic tile size is aligned to all configured `voxel_size` and
`core_point_spacing` values. Numeric tile size and origin must also be exact
multiples of voxel spacings used by tiled voxel operations.

### Per-step tiling parameters

```json
"tiling": {
  "enabled": "auto",
  "buffer": 2.0,
  "memory_factor": 20.0
}
```

| Parameter | Unit/default | How it controls processing | Suggested choice |
|---|---|---|---|
| `enabled` | boolean or `"auto"`; `false` | Opts this operation into the global grid. | Enable only for operations that cannot fit comfortably in memory. |
| `buffer` | coordinate unit; method-dependent | Adds neighborhood overlap around each non-overlapping tile core. | Follow the method rules below. |
| `memory_factor` | factor; operation-specific | Overrides the RAM estimate: subsampling/masking `8`, registration `12`, outlier removal `16`, change `20`. | Keep defaults unless measured memory use justifies an override. |

| Operation | Buffer rule |
|---|---|
| Voxel subsampling | `0.0` is sufficient on the shared aligned grid. |
| SOR | An explicit positive buffer covering its neighbor search is required. |
| Masking | At least `buffer_size × voxel_size` is applied automatically; a larger explicit value is allowed. |
| M3C2 / registration error | Defaults to the maximum of `cyl_radius`, `max_distance`, and `normal_radii`; an explicit audited value is clearer. |
| C2C | Uses at least `max_distance`. Mutual matching uses at least twice that distance plus the core-point spacing, if configured. |
| Occupancy difference | Tiling is not supported. |
| Registration | Buffer is not used for registration; tiling only voxel-reduces the clouds before global registration. |

For AHK, begin by tiling merged 5 cm subsampling and leave already-reduced
registration/change stages direct unless memory measurements show a need.

</details>

<details id="troubleshooting-reference">
<summary><strong>Troubleshooting and selection checklist</strong> — no epochs, zero-point mask, ICP failure, stale outputs, memory, pairing, units</summary>

### First diagnostics

| Symptom | Check |
|---|---|
| No epochs found | `epoch_folder` exists and each direct child contains LAS/LAZ files. |
| Mask selects zero points | CRS/units, overlap, `voxel_size`, `buffer_size`, and preceding transform. |
| Stable-area ICP finds no stable supervoxels | Increase appropriate supervoxel/threshold scales, confirm overlap, and verify at least `min_svp_num` points per supervoxel. |
| ICP gives non-finite/singular transform | Initial alignment, overlap, stable geometry, normal radius, and method choice. |
| Changed configuration appears ignored | Set `recompute: true` on the affected stage or use a new `project_name`. |
| Memory error | Opt that step into tiling, reduce `chunk_size`, increase reduction spacing, or lower automatic memory fractions. |
| Unexpected epoch pairs | Check alphabetical folder order and the separate registration/change `pairing` blocks. |
| Unexpected distance scale | Confirm coordinate units; py4dpipeline performs no conversion. |
| Tiled voxel-grid error | Make numeric `tile_size` and `origin` exact multiples of all tiled voxel/core-point spacings. |
| Occupancy-difference tiling error | Disable tiling for that stage. |

### Parameter-selection checklist

1. Confirm the CRS and coordinate unit for every epoch and mask.
2. Estimate source point spacing and the smallest feature/change to preserve.
3. Choose file-level and merged `voxel_size`; for current AHK, start at 0.05 m.
4. Choose fixed or consecutive pairing separately for registration and change.
5. Set registration reduction, normal, threshold, and supervoxel scales from
   density and expected initial error; use coarse-to-fine stages if needed.
6. Set M3C2 radii from density and roughness, and `max_distance` above the
   largest expected change.
7. Verify stable/change masks spatially before enabling them.
8. Enable tiling only on steps that need memory bounding.
9. Run a representative subset, inspect outputs, then process the full site.
10. Return every temporary `recompute: true` to `false` after rebuilding.

</details>

## Extended pipeline flowchart

<details>
<summary><strong>Show the extended flowchart</strong> — optional branches and intermediate products</summary>

```mermaid
flowchart TD
    A[Epoch folders<br/>LAS / LAZ] --> B[Preprocess<br/>each input file]
    B --> C[Merge files<br/>by epoch]
    C --> D{Subsample<br/>merged epochs?}
    D -->|yes| E[Reduced epoch clouds]
    D -->|no| F[Full epoch clouds]
    E --> G{Register epochs?}
    F --> G
    G -->|yes| H[Pair epochs and run<br/>registration stages]
    G -->|already aligned| I[Aligned epoch clouds]
    H --> J[Registered epoch clouds<br/>and transformations]
    J --> K{Estimate<br/>registration error?}
    K -->|yes| L[M3C2 on stable areas]
    K -->|no| M[Change analysis input]
    L --> M
    I --> M
    M --> N{Run change analysis?}
    N -->|yes| O[M3C2 / C2C / occupancy difference]
    N -->|no| P[Finish after preparation<br/>or registration]
```

*Figure 2. Extended py4dpipeline data flow. Registration, registration-error
estimation, and change analysis are optional; configured preprocessing and
registration stages run in their JSON order.*

</details>

## Repository layout

```text
configuration/    Ready-to-adapt and study-specific JSON configurations
src/              Pipeline implementation
```

## Contributing

Testing, bug reports, usage examples, documentation, and code contributions
are welcome. For substantial changes, open an issue first to discuss the
approach. See [Acknowledgments](ACKNOWLEDGMENTS.md) for people who have helped
improve the pipeline.

## Citation

If you use py4dpipeline in your research, cite the software using the metadata
in [CITATION.cff](CITATION.cff). Include the release version or commit you used.

## Related

[3DGeo Research Group, Heidelberg University](https://github.com/3dgeo-heidelberg) - Focuses on the development of methods for the geographic analysis of 3D/4D point clouds.

## License

py4dpipeline is released under the [MIT License](LICENSE.md). Copyright holders
are listed in [COPYING.md](COPYING.md).

# 
> [Homepage](https://www.geog.uni-heidelberg.de/en/3dgeo) &nbsp;&middot;&nbsp; E-Mail [ronald.tabernig@uni-heidelberg.de](ronald.tabernig@uni-heidelberg.de)
