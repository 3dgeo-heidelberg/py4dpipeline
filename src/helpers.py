from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
from uuid import uuid4
import laspy
import numpy as np
from laspy.vlrs.vlrlist import VLRList


def add_configuration_stage(error, stage_key):
    """Attach the JSON key for a configured operation to its exception."""

    # Keep the original exception type and traceback while exposing the
    # configuration location in both the console traceback and reports.
    if not getattr(error, "configuration_stage", None):
        error.add_note(f"Current configuration stage: {stage_key}")
        try:
            error.configuration_stage = stage_key
        except AttributeError:
            pass
    return error


def run_configured_stage(stage_key, operation, *args, **kwargs):
    """Run one configured operation and attach its JSON key to any error."""

    try:
        return operation(*args, **kwargs)
    except (Exception, KeyboardInterrupt) as error:
        add_configuration_stage(error, stage_key)
        raise


@contextmanager
def atomic_output(output_file, *, point_count=None):
    """Publish a closed output after a successful write."""
    output_file = Path(output_file)
    temporary = output_file.with_name(f".{uuid4().hex}{output_file.suffix}")
    try:
        yield temporary
        if point_count is not None:
            with laspy.open(temporary) as cloud:
                actual = cloud.header.point_count
            if actual != point_count:
                raise ValueError(
                    f"{output_file}: expected {point_count} points, wrote {actual}."
                )
        temporary.replace(output_file)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass
class PipelineTracker:
    """Share intermediate objects and recorded results between pipeline stages."""

    output_dir: Path
    # DEFAULT PARAMETER: No state file means that saving is disabled.
    state_file: Path = None
    # DEFAULT PARAMETER: A tracker starts with empty objects and results.
    objects: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)

    def __post_init__(self):
        # Convert input paths to Path objects.
        self.output_dir = Path(self.output_dir)
        if self.state_file is not None:
            self.state_file = Path(self.state_file)
            self.load()

    @staticmethod
    def _encode(value):
        # Type labels allow us to restore paths, tuples, and arrays.
        if isinstance(value, Path):
            return {"__type__": "path", "value": str(value)}
        if isinstance(value, tuple):
            return {"__type__": "tuple", "value": [PipelineTracker._encode(item) for item in value]}
        if isinstance(value, np.ndarray):
            return {"__type__": "ndarray", "dtype": str(value.dtype), "value": value.tolist()}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {str(key): PipelineTracker._encode(item) for key, item in value.items()}
        if isinstance(value, list):
            return [PipelineTracker._encode(item) for item in value]
        return value

    @staticmethod
    def _decode(value):
        # Also restore values inside lists and dictionaries.
        if isinstance(value, list):
            return [PipelineTracker._decode(item) for item in value]
        if not isinstance(value, dict):
            return value
        if value.get("__type__") == "path":
            return Path(value["value"])
        if value.get("__type__") == "tuple":
            return tuple(PipelineTracker._decode(item) for item in value["value"])
        if value.get("__type__") == "ndarray":
            return np.asarray(value["value"], dtype=value["dtype"])
        return {key: PipelineTracker._decode(item) for key, item in value.items()}

    def load(self):
        """Restore the last written tracker checkpoint."""

        if not self.state_file.exists():
            return
        # Restore both intermediate objects and results.
        with self.state_file.open("r") as file:
            state = json.load(file)
        self.objects = self._decode(state.get("objects", {}))
        self.results = self._decode(state.get("results", {}))
        print(f"Restored pipeline state from {self.state_file}")

    def save(self):
        """Persist paths, precomputations, and results."""

        if self.state_file is None:
            return
        # First write a temporary file to protect the previous state.
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        temporary_file = self.state_file.with_suffix(self.state_file.suffix + ".tmp")
        state = {
            "objects": self._encode(self.objects),
            "results": self._encode(self.results),
        }
        with temporary_file.open("w") as file:
            json.dump(state, file, indent=2)
        temporary_file.replace(self.state_file)

    def put(self, name, obj):
        """Store intermediate object or path under a stable name."""

        self.objects[name] = obj
        self.save()

    def get(self, name):
        """Return previously stored object, or ``None`` if it is unknown."""
        return self.objects.get(name)

    def record(self, name, result):
        """Record final or numerical result produced by a pipeline stage."""

        self.results[name] = result
        self.save()


def _projection_records(records):
    return VLRList(record for record in records or () if record.user_id == "LASF_Projection")


def write_projection_evlrs(writer):
    """Finish a streaming LAS writer with its projection records."""
    if isinstance(writer, laspy.LasWriter):
        records = _projection_records(writer.header.evlrs)
        if records:
            writer.write_evlrs(records)


def _write_vapc_points(vapc, output_file, las_point_format):
    point_count = len(vapc.epoch.cloud)
    if point_count == 0:
        # DEFAULT PARAMETER: Empty clouds use LAS point format 7.
        empty_point_format = 7 if las_point_format is None else las_point_format
        laspy.LasData(laspy.LasHeader(point_format=empty_point_format, version="1.4")).write(output_file)
        return
    # Handle additional attributes of a single point separately.
    if point_count == 1 and vapc.extra_dims is not None:
        for name in vapc.extra_dims.dtype.names or ():
            vapc.out.setdefault(name, vapc.extra_dims[name].reshape(-1))
        vapc.extra_dims = None
    if las_point_format is None:
        vapc.save_as_las(output_file)
    else:
        vapc.save_as_las(output_file, las_point_format=las_point_format)


def save_vapc(vapc, output_file, las_point_format=None, *, source_header=None):
    """Write a derived cloud with its source LAS point format and CRS."""
    if source_header is not None and las_point_format is None:
        las_point_format = source_header.point_format.id
    vlrs = _projection_records(source_header.vlrs if source_header is not None else None)
    evlrs = _projection_records(source_header.evlrs if source_header is not None else None)
    wkt = source_header is not None and source_header.global_encoding.wkt
    point_count = len(vapc.epoch.cloud)

    with atomic_output(output_file, point_count=point_count) as temporary:
        if not (vlrs or evlrs or wkt):
            _write_vapc_points(vapc, temporary, las_point_format)
            return

        # Vapc creates a new header. Stream its points with the original CRS.
        generated = temporary.with_suffix(".points.las")
        try:
            _write_vapc_points(vapc, generated, las_point_format)
            with laspy.open(generated) as reader:
                header = reader.header
                header.vlrs.extend(vlrs)
                header.evlrs = evlrs
                if header.global_encoding.wkt != wkt:
                    header.global_encoding.wkt = wkt
                with laspy.open(temporary, "w", header=header) as writer:
                    for points in reader.chunk_iterator(1_000_000):
                        writer.write_points(points)
                    write_projection_evlrs(writer)
        finally:
            generated.unlink(missing_ok=True)
