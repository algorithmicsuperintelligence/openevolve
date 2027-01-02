"""
Utilities for exporting evolution traces to various formats
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

logger = logging.getLogger(__name__)

# Number of serialized JSONL lines batched per TextIOWrapper/GzipFile write.
_JSONL_WRITE_BATCH_SIZE = 128


def _resolve_jsonl_path(output_path: Union[str, Path], compress: bool) -> Path:
    """Return the target JSONL path, appending ``.gz`` when compressing."""
    path = Path(output_path)
    if compress and path.suffix != ".gz":
        path = path.with_suffix(path.suffix + ".gz")
    return path


def _write_jsonl_stream(
    traces: Iterable[Any], output_path: Path, mode: str, compress: bool
) -> None:
    """Serialize traces with C ``json.dumps`` and write in batched chunks."""
    batch: List[str] = []
    batch_size = _JSONL_WRITE_BATCH_SIZE

    if compress:
        import gzip

        open_func: Any = gzip.open
        open_mode = mode + "t"
    else:
        open_func = open
        open_mode = mode

    with open_func(output_path, open_mode, encoding="utf-8") as f:
        write = f.write
        for trace in traces:
            trace_dict = trace.to_dict() if hasattr(trace, "to_dict") else trace
            batch.append(json.dumps(trace_dict))
            if len(batch) >= batch_size:
                write("\n".join(batch) + "\n")
                batch.clear()
        if batch:
            write("\n".join(batch) + "\n")


def export_traces_jsonl(
    traces: Iterable[Any], output_path: Union[str, Path], compress: bool = False
) -> int:
    """
    Export traces to JSONL format (one JSON object per line)

    Args:
        traces: Iterable of trace objects with to_dict() method or dicts
        output_path: Path to save the JSONL file
        compress: Whether to compress the output with gzip

    Returns:
        Number of traces written
    """
    resolved_path = _resolve_jsonl_path(output_path, compress)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(traces, (list, tuple)):
        trace_list = traces
        _write_jsonl_stream(trace_list, resolved_path, "w", compress)
        count = len(trace_list)
    else:
        count = 0

        def _counting_iter():
            nonlocal count
            for item in traces:
                count += 1
                yield item

        _write_jsonl_stream(_counting_iter(), resolved_path, "w", compress)

    logger.info(f"Exported {count} traces to {resolved_path}")
    return count


def export_traces_json(
    traces: List[Any], output_path: Union[str, Path], metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Export traces to JSON format with metadata

    Args:
        traces: List of trace objects with to_dict() method
        output_path: Path to save the JSON file
        metadata: Optional metadata to include in the output, without modifying the caller's dict
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert traces to dictionaries
    trace_dicts = []
    for trace in traces:
        if hasattr(trace, "to_dict"):
            trace_dicts.append(trace.to_dict())
        else:
            trace_dicts.append(trace)

    # Build output structure
    output_data = {"metadata": dict(metadata or {}), "traces": trace_dicts}

    # Add default metadata
    output_data["metadata"].setdefault("total_traces", len(trace_dicts))
    output_data["metadata"].setdefault("exported_at", time.time())

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(output_data, indent=2))

    logger.info(f"Exported {len(traces)} traces to {output_path}")


# Names the metadata attributes that were JSON-encoded, so a list or dict can be told apart
# from a string that merely looks like JSON
_HDF5_JSON_KEYS_ATTR = "__json_encoded_keys__"


def export_traces_hdf5(
    traces: List[Any], output_path: Union[str, Path], metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Export traces to HDF5 format

    Args:
        traces: List of trace objects with to_dict() method
        output_path: Path to save the HDF5 file
        metadata: Optional metadata to include in the output
    """
    try:
        import h5py
        import numpy as np
    except ImportError:
        logger.error("h5py is required for HDF5 export. Install with: pip install h5py")
        raise ImportError("h5py not installed")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_path, "w") as f:
        # Create groups
        traces_group = f.create_group("traces")
        meta_group = f.create_group("metadata")

        # Add metadata
        json_encoded_keys = []
        if metadata:
            for key, value in metadata.items():
                if isinstance(value, (str, int, float, bool)):
                    meta_group.attrs[key] = value
                else:
                    meta_group.attrs[key] = json.dumps(value)
                    json_encoded_keys.append(key)
        meta_group.attrs[_HDF5_JSON_KEYS_ATTR] = json.dumps(json_encoded_keys)

        meta_group.attrs["total_traces"] = len(traces)
        meta_group.attrs["exported_at"] = time.time()

        # Add traces
        for i, trace in enumerate(traces):
            trace_dict = trace.to_dict() if hasattr(trace, "to_dict") else trace
            trace_group = traces_group.create_group(f"trace_{i:06d}")
            trace_json_keys = []

            for key, value in trace_dict.items():
                if value is None:
                    continue

                if isinstance(value, dict):
                    # Store dictionaries as JSON strings in attributes
                    trace_group.attrs[key] = json.dumps(value)
                    trace_json_keys.append(key)
                elif isinstance(value, list):
                    # Convert lists to numpy arrays if possible
                    try:
                        arr = np.array(value)
                        trace_group.create_dataset(key, data=arr)
                    except (ValueError, TypeError):
                        # Fall back to JSON for complex lists
                        trace_group.attrs[key] = json.dumps(value)
                        trace_json_keys.append(key)
                elif isinstance(value, str):
                    # Store strings as attributes
                    trace_group.attrs[key] = value
                elif isinstance(value, (int, float, bool)):
                    # Store scalars as attributes
                    trace_group.attrs[key] = value
                else:
                    # Store other types as JSON
                    trace_group.attrs[key] = json.dumps(value)
                    trace_json_keys.append(key)

            # Record which attributes hold JSON so plain strings that happen
            # to start with "{" or "[" load back unchanged
            trace_group.attrs[_HDF5_JSON_KEYS_ATTR] = json.dumps(trace_json_keys)

    logger.info(f"Exported {len(traces)} traces to {output_path}")


def append_traces_jsonl(
    traces: Iterable[Any], output_path: Union[str, Path], compress: bool = False
) -> int:
    """
    Append a batch of traces to a JSONL file in a single file open and gzip stream.

    Args:
        traces: Iterable of trace objects with to_dict() method or dicts
        output_path: Path to the JSONL file
        compress: Whether the file is compressed with gzip

    Returns:
        Number of traces appended
    """
    if isinstance(traces, (list, tuple)):
        trace_list = traces
        if not trace_list:
            return 0
        resolved_path = _resolve_jsonl_path(output_path, compress)
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        _write_jsonl_stream(trace_list, resolved_path, "a", compress)
        return len(trace_list)

    resolved_path = _resolve_jsonl_path(output_path, compress)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    def _counting_iter():
        nonlocal count
        for item in traces:
            count += 1
            yield item

    _write_jsonl_stream(_counting_iter(), resolved_path, "a", compress)
    return count


def append_trace_jsonl(trace: Any, output_path: Union[str, Path], compress: bool = False) -> None:
    """
    Append a single trace to a JSONL file

    Args:
        trace: Trace object with to_dict() method
        output_path: Path to the JSONL file
        compress: Whether the file is compressed with gzip
    """
    append_traces_jsonl((trace,), output_path, compress=compress)


def load_traces_jsonl(input_path: Union[str, Path], compress: bool = False) -> List[Dict[str, Any]]:
    """
    Load traces from a JSONL file

    Args:
        input_path: Path to the JSONL file
        compress: Whether the file is compressed with gzip

    Returns:
        List of trace dictionaries
    """
    input_path = Path(input_path)

    if compress or input_path.suffix == ".gz":
        import gzip

        open_func = gzip.open
        mode = "rt"
    else:
        open_func = open
        mode = "r"

    loads = json.loads
    traces: List[Dict[str, Any]] = []
    append = traces.append
    with open_func(input_path, mode, encoding="utf-8") as f:
        for line in f:
            if line and not line.isspace():
                append(loads(line))

    return traces


def load_traces_json(input_path: Union[str, Path]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Load traces from a JSON file

    Args:
        input_path: Path to the JSON file

    Returns:
        Tuple of (traces list, metadata dict)
    """
    with open(input_path, "r") as f:
        data = json.load(f)

    traces = data.get("traces", [])
    metadata = data.get("metadata", {})

    return traces, metadata


def load_traces_hdf5(input_path: Union[str, Path]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Load traces from an HDF5 file

    Args:
        input_path: Path to the HDF5 file

    Returns:
        Tuple of (traces list, metadata dict)
    """
    try:
        import h5py
    except ImportError:
        logger.error("h5py is required for HDF5 loading. Install with: pip install h5py")
        raise ImportError("h5py not installed")

    traces = []
    metadata = {}

    with h5py.File(input_path, "r") as f:
        # Load metadata
        if "metadata" in f:
            meta_group = f["metadata"]
            json_encoded_keys = meta_group.attrs.get(_HDF5_JSON_KEYS_ATTR)
            if json_encoded_keys is not None:
                json_encoded_keys = set(json.loads(json_encoded_keys))
            for key in meta_group.attrs:
                if key == _HDF5_JSON_KEYS_ATTR:
                    continue
                value = meta_group.attrs[key]
                if json_encoded_keys is not None:
                    metadata[key] = json.loads(value) if key in json_encoded_keys else value
                # Files without the key list can't tell JSON from a string that looks like it
                elif isinstance(value, str) and value.startswith("{"):
                    try:
                        metadata[key] = json.loads(value)
                    except json.JSONDecodeError:
                        metadata[key] = value
                else:
                    metadata[key] = value

        # Load traces
        if "traces" in f:
            traces_group = f["traces"]
            for trace_name in sorted(traces_group.keys()):
                trace_group = traces_group[trace_name]
                trace_dict = {}

                trace_json_keys = trace_group.attrs.get(_HDF5_JSON_KEYS_ATTR)
                if trace_json_keys is not None:
                    trace_json_keys = set(json.loads(trace_json_keys))

                # Load attributes
                for key in trace_group.attrs:
                    if key == _HDF5_JSON_KEYS_ATTR:
                        continue
                    value = trace_group.attrs[key]
                    if trace_json_keys is not None:
                        trace_dict[key] = json.loads(value) if key in trace_json_keys else value
                    # Files without the key list can't tell JSON from a string that looks like it
                    elif isinstance(value, str) and (
                        value.startswith("{") or value.startswith("[")
                    ):
                        try:
                            trace_dict[key] = json.loads(value)
                        except json.JSONDecodeError:
                            trace_dict[key] = value
                    else:
                        trace_dict[key] = value

                # Load datasets
                for key in trace_group.keys():
                    dataset = trace_group[key]
                    trace_dict[key] = dataset[...].tolist()

                traces.append(trace_dict)

    return traces, metadata


def export_traces(
    traces: List[Any],
    output_path: Union[str, Path],
    format: str = "jsonl",
    compress: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Export traces to specified format

    Args:
        traces: List of trace objects
        output_path: Path to save the file
        format: Output format ('jsonl', 'json', 'hdf5')
        compress: Whether to compress output (jsonl only)
        metadata: Optional metadata (json and hdf5 only)
    """
    format = format.lower()

    if format == "jsonl":
        export_traces_jsonl(traces, output_path, compress=compress)
    elif format == "json":
        export_traces_json(traces, output_path, metadata=metadata)
    elif format == "hdf5":
        export_traces_hdf5(traces, output_path, metadata=metadata)
    else:
        raise ValueError(f"Unsupported format: {format}. Use 'jsonl', 'json', or 'hdf5'")


def load_traces(
    input_path: Union[str, Path], format: Optional[str] = None
) -> Union[List[Dict[str, Any]], tuple[List[Dict[str, Any]], Dict[str, Any]]]:
    """
    Load traces from file, auto-detecting format if not specified

    Args:
        input_path: Path to the file
        format: Optional format ('jsonl', 'json', 'hdf5'). Auto-detected if None.

    Returns:
        For JSONL: List of trace dictionaries
        For JSON/HDF5: Tuple of (traces list, metadata dict)
    """
    input_path = Path(input_path)

    # Auto-detect format from extension
    if format is None:
        if input_path.suffix in [".jsonl", ".gz"]:
            format = "jsonl"
        elif input_path.suffix == ".json":
            format = "json"
        elif input_path.suffix in [".h5", ".hdf5"]:
            format = "hdf5"
        else:
            # Try to detect from content
            with open(input_path, "rb") as f:
                first_bytes = f.read(10)
                if first_bytes.startswith(b"\x89HDF"):
                    format = "hdf5"
                elif first_bytes.startswith(b"{"):
                    # JSONL: every line is a complete JSON value. A JSON
                    # export is indented, so its first line alone won't parse.
                    f.seek(0)
                    first_line = f.readline()
                    try:
                        first = json.loads(first_line)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        format = "json"
                    else:
                        only_line = not f.read(4096).strip()
                        # A compact single-line JSON export still has "traces"
                        if only_line and isinstance(first, dict) and "traces" in first:
                            format = "json"
                        else:
                            format = "jsonl"
                else:
                    format = "jsonl"  # Default assumption

    format = format.lower()

    if format == "jsonl":
        return load_traces_jsonl(input_path, compress=input_path.suffix == ".gz")
    elif format == "json":
        return load_traces_json(input_path)
    elif format == "hdf5":
        return load_traces_hdf5(input_path)
    else:
        raise ValueError(f"Unsupported format: {format}")
