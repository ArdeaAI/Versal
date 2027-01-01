"""
Standard NPZ numeric arrays with separately readable JSON application metadata.

Schema 3 references named NPY members using $array and a Python container hint.
Large arrays can be shared by immutable, checksummed NPZ files.
Only schema 1 reading retains the historical embedded-manifest record codec.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import time
import zipfile
from array import array as python_array
from pathlib import Path
from typing import Any, Callable

import numpy as np

VERSION = 3
SHARED_ARRAY_MIN_BYTES = 1024 * 1024


def _record_array(rows: list[dict[str, Any]], check_stop: Callable[[], None]) -> np.ndarray | None:
    """
    Encode scalar record fields as an ordinary, named NumPy structured array.

    Presence and validity columns distinguish absent keys from nulls. Coordinate
    vectors carry their original length; no Python objects or pickle are required.
    """
    names = sorted({key for row in rows for key in row})
    if not names or any(not isinstance(key, str) or key.startswith("__") for key in names):
        return None
    dtype: list[Any] = []
    for name in names:
        check_stop()
        values = [row[name] for row in rows if row.get(name) is not None]
        kinds = {type(value) for value in values}
        if not kinds or kinds <= {bool}:
            field_type: Any = "?"
        elif kinds <= {int}:
            if any(value < -(2**63) or value >= 2**63 for value in values):
                return None
            field_type = "<i8"
        elif kinds <= {float}:
            field_type = "<f8"
        elif kinds <= {str}:
            field_type = f"U{max(1, max(map(len, values)))}"
        elif kinds <= {list} and all(all(type(cell) is float for cell in value) for value in values):
            field_type = ("<f8", (max(1, max(map(len, values))),))
            dtype.append(("__length_" + name, "<i8"))
        else:
            return None
        dtype.extend([(name, field_type), ("__present_" + name, "?"), ("__valid_" + name, "?")])
    result = np.zeros(len(rows), dtype=dtype)
    for index, row in enumerate(rows):
        if index % 1024 == 0:
            check_stop()
        for name, value in row.items():
            result["__present_" + name][index] = True
            if value is None:
                continue
            result["__valid_" + name][index] = True
            if "__length_" + name in (result.dtype.names or ()):
                result["__length_" + name][index] = len(value)
                result[name][index, : len(value)] = value
            else:
                result[name][index] = value
    return result


def _restore_records(values: np.ndarray) -> list[dict[str, Any]]:
    names = values.dtype.names or ()
    rows = []
    for row in values:
        restored = {}
        for name in names:
            if name.startswith("__") or not row["__present_" + name]:
                continue
            if not row["__valid_" + name]:
                restored[name] = None
            elif "__length_" + name in names:
                restored[name] = row[name][: int(row["__length_" + name])].tolist()
            else:
                restored[name] = row[name].item()
        rows.append(restored)
    return rows


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_legacy_archive(path: Path) -> Any:
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["storage_version"] != 1:
            raise ValueError("unsupported typed-array state version")

        def unpack(item: Any) -> Any:
            if isinstance(item, dict):
                if set(item) == {"$array"}:
                    return np.load(io.BytesIO(archive.read(item["$array"])), allow_pickle=False).tolist()
                if set(item) == {"$sparse_records", "$length"}:
                    rows = [{} for _ in range(item["$length"])]
                    for key, column in item["$sparse_records"].items():
                        for index, value in zip(unpack(column["indices"]), unpack(column["values"])):
                            rows[index][key] = value
                    return rows
                if set(item) == {"$records", "$length"}:
                    columns = {key: unpack(value) for key, value in item["$records"].items()}
                    return [{key: value[index] for key, value in columns.items()} for index in range(item["$length"])]
                return {key: unpack(value) for key, value in item.items()}
            return [unpack(value) for value in item] if isinstance(item, list) else item

        return unpack(manifest["data"])


def write_document(
    path: Path,
    value: dict[str, Any],
    bulk_fields: tuple[str, ...],
    *,
    shared_arrays: bool = False,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, float]:
    """
    Publish the immutable array sidecar before atomically replacing its JSON owner.
    """
    temporary_arrays = path.with_suffix(".arrays.tmp")
    previous = json.loads(path.read_text()).get("typed_state", {}).get("file") if path.exists() else None
    count = 0
    saved: dict[str, dict[str, str]] = {}
    stats = {"array_bytes": 0.0, "written_array_bytes": 0.0, "reused_array_bytes": 0.0, "record_rows": 0.0}
    started = time.perf_counter()

    def check_stop() -> None:
        if should_stop is not None and should_stop():
            raise TimeoutError("state publication cancelled before commit")

    with zipfile.ZipFile(temporary_arrays, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:

        def save(values: np.ndarray, container: str) -> dict[str, str]:
            nonlocal count
            if values.dtype.hasobject:
                raise ValueError("checkpoint arrays cannot contain Python objects")
            check_stop()
            values = np.ascontiguousarray(values) if not values.flags.c_contiguous else values
            digest = hashlib.sha256(repr((values.dtype.descr, values.shape)).encode())
            raw = memoryview(values).cast("B")
            for offset in range(0, len(raw), 1024 * 1024):
                check_stop()
                digest.update(raw[offset : offset + 1024 * 1024])
            identity = digest.hexdigest()
            stats["array_bytes"] += values.nbytes
            if identity in saved:
                stats["reused_array_bytes"] += values.nbytes
                return {**saved[identity], "container": container}
            if shared_arrays and values.nbytes >= SHARED_ARRAY_MIN_BYTES:
                directory = path.parent / "arrays"
                directory.mkdir(exist_ok=True)
                blob = directory / f"{identity}.npz"
                if blob.exists():
                    stats["reused_array_bytes"] += values.nbytes
                else:
                    temporary_blob = blob.with_suffix(".tmp")
                    with temporary_blob.open("wb") as stream:
                        np.savez_compressed(stream, values=values)
                        stream.flush()
                        os.fsync(stream.fileno())
                    check_stop()
                    os.replace(temporary_blob, blob)
                    stats["written_array_bytes"] += blob.stat().st_size
                reference = {"$array": "values", "file": blob.name, "sha256": file_digest(blob)}
                saved[identity] = reference
                return {**reference, "container": container}
            name = f"array_{count:06d}"
            count += 1
            info = zipfile.ZipInfo(name + ".npy")
            info.compress_type = zipfile.ZIP_DEFLATED
            with archive.open(info, "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, values, allow_pickle=False)
            saved[identity] = {"$array": name}
            return {"$array": name, "container": container}

        def pack(item: Any, numeric_lists: bool = True) -> Any:
            if isinstance(item, float) and not math.isfinite(item):
                return save(np.asarray(item), "scalar")
            if isinstance(item, np.ndarray):
                return save(item, "ndarray")
            if isinstance(item, python_array):
                return save(np.asarray(item), "array:" + item.typecode)
            if isinstance(item, bytes):
                return save(np.frombuffer(item, dtype=np.uint8), "bytes")
            if isinstance(item, dict):
                # Legacy application dictionaries remain accepted; new state producers pass
                # buffers directly, avoiding a base64 expansion even before persistence.
                if {"dtype", "shape", "bytes"} <= item.keys():
                    raw = item["bytes"]
                    encoded = isinstance(raw, str)
                    values = np.frombuffer(base64.b64decode(raw) if encoded else raw, dtype=np.dtype(item["dtype"])).reshape(item["shape"])
                    return {**item, "bytes": save(values, "base64" if encoded else "bytes")}
                return {
                    key: save(np.frombuffer(base64.b64decode(str(child)), dtype=np.float32), "base64") if key == "glue_f32_b64" else pack(child, numeric_lists)
                    for key, child in sorted(item.items(), key=lambda pair: str(pair[0]))
                }
            if isinstance(item, (list, tuple)):
                if numeric_lists and len(item) >= 32 and all(isinstance(child, dict) for child in item):
                    records = _record_array(list(item), check_stop)
                    if records is not None:
                        stats["record_rows"] += len(item)
                        return save(records, "records")
                if numeric_lists and len(item) >= 32 and type(item[0]) in {bool, int, float} and all(type(child) is type(item[0]) for child in item):
                    try:
                        values = np.asarray(item, dtype={bool: "?", int: "<i8", float: "<f8"}[type(item[0])])
                    except OverflowError:
                        pass
                    else:
                        return save(values, "list")
                return [pack(child, numeric_lists) for child in item]
            return item

        metadata = {key: pack(item, key in bulk_fields) for key, item in value.items()}
    with temporary_arrays.open("rb") as stream:
        os.fsync(stream.fileno())
    digest = file_digest(temporary_arrays)
    stats["written_array_bytes"] += temporary_arrays.stat().st_size
    destination = path.with_name(f"{path.stem}.{digest[:20]}.npz")
    if destination.exists():
        temporary_arrays.unlink()
    else:
        os.replace(temporary_arrays, destination)
    metadata["typed_state"] = {"version": VERSION, "file": destination.name, "sha256": digest, "statistics": stats}
    temporary_json = path.with_suffix(".json.tmp")
    with temporary_json.open("w") as stream:
        for chunk in json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False).iterencode(metadata):
            check_stop()
            stream.write(chunk)
        stream.flush()
        os.fsync(stream.fileno())
    check_stop()
    os.replace(temporary_json, path)
    if previous and previous != destination.name and Path(previous).name == previous:
        path.with_name(previous).unlink(missing_ok=True)
    return {**stats, "metadata_bytes": float(path.stat().st_size), "seconds": time.perf_counter() - started}


def read_document(path: Path) -> dict[str, Any]:
    """
    Read schema 2/3 JSON/NPZ or an unchanged historical JSON/schema 1 document.
    """
    value = json.loads(path.read_text())
    record = value.pop("typed_state", None)
    if record is None:
        return value
    if record["version"] not in {1, 2, VERSION} or Path(record["file"]).name != record["file"]:
        raise ValueError("invalid typed state reference")
    source = path.with_name(record["file"])
    if file_digest(source) != record["sha256"]:
        raise ValueError("typed state checksum mismatch")
    if record["version"] == 1:
        value.update(_read_legacy_archive(source))
        return value
    with np.load(source, allow_pickle=False) as arrays:

        def unpack(item: Any) -> Any:
            if isinstance(item, dict):
                if "$array" in item and "container" in item:
                    if "file" in item:
                        if Path(item["file"]).name != item["file"]:
                            raise ValueError("invalid shared array reference")
                        blob = path.parent / "arrays" / item["file"]
                        if file_digest(blob) != item["sha256"]:
                            raise ValueError("shared array checksum mismatch")
                        with np.load(blob, allow_pickle=False) as shared:
                            values = shared[item["$array"]]
                    else:
                        values = arrays[item["$array"]]
                    container = item["container"]
                    if container == "records":
                        return _restore_records(values)
                    if container == "list":
                        return values.tolist()
                    if container == "scalar":
                        return values.item()
                    if container == "ndarray":
                        return values
                    if container == "bytes":
                        return values.astype(values.dtype.newbyteorder("="), copy=False).tobytes()
                    if container == "base64":
                        return base64.b64encode(values.astype(values.dtype.newbyteorder("="), copy=False).tobytes()).decode("ascii")
                    if container.startswith("array:"):
                        result = python_array(container.removeprefix("array:"))
                        result.frombytes(values.astype(values.dtype.newbyteorder("="), copy=False).tobytes())
                        return result
                    raise ValueError(f"unsupported array container: {container}")
                return {key: unpack(child) for key, child in item.items()}
            return [unpack(child) for child in item] if isinstance(item, list) else item

        return unpack(value)


def write_archive(path: Path, value: dict[str, Any]) -> dict[str, float]:
    """
    Write a search snapshot as a JSON owner and standard NPZ sidecar.
    """
    return write_document(path, value, tuple(value), shared_arrays=True)


def read_archive(path: Path) -> dict[str, Any]:
    """
    Accept historical single-file ZIP archives and current JSON-owned snapshots.
    """
    return _read_legacy_archive(path) if zipfile.is_zipfile(path) else read_document(path)
