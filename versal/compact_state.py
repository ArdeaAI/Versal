"""
Standard NPZ numeric arrays with separately readable JSON application metadata.

Schema 2 references named NPY members using $array and a Python container hint.
Only schema 1 reading retains the historical embedded-manifest record codec.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import zipfile
from array import array as python_array
from pathlib import Path
from typing import Any

import numpy as np

VERSION = 2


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


def write_document(path: Path, value: dict[str, Any], bulk_fields: tuple[str, ...]) -> None:
    """
    Publish the immutable array sidecar before atomically replacing its JSON owner.
    """
    temporary_arrays = path.with_suffix(".arrays.tmp")
    previous = json.loads(path.read_text()).get("typed_state", {}).get("file") if path.exists() else None
    count = 0
    with zipfile.ZipFile(temporary_arrays, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:

        def save(values: np.ndarray, container: str) -> dict[str, str]:
            nonlocal count
            if values.dtype.hasobject:
                raise ValueError("checkpoint arrays cannot contain Python objects")
            name = f"array_{count:06d}"
            count += 1
            info = zipfile.ZipInfo(name + ".npy")
            info.compress_type = zipfile.ZIP_DEFLATED
            with archive.open(info, "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, values, allow_pickle=False)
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
    destination = path.with_name(f"{path.stem}.{digest[:20]}.npz")
    if destination.exists():
        temporary_arrays.unlink()
    else:
        os.replace(temporary_arrays, destination)
    metadata["typed_state"] = {"version": VERSION, "file": destination.name, "sha256": digest}
    temporary_json = path.with_suffix(".json.tmp")
    with temporary_json.open("w") as stream:
        json.dump(metadata, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary_json, path)
    if previous and previous != destination.name and Path(previous).name == previous:
        path.with_name(previous).unlink(missing_ok=True)


def read_document(path: Path) -> dict[str, Any]:
    """
    Read schema 2 JSON/NPZ or an unchanged historical JSON/schema 1 document.
    """
    value = json.loads(path.read_text())
    record = value.pop("typed_state", None)
    if record is None:
        return value
    if record["version"] not in {1, VERSION} or Path(record["file"]).name != record["file"]:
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
                if set(item) == {"$array", "container"}:
                    values = arrays[item["$array"]]
                    container = item["container"]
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


def write_archive(path: Path, value: dict[str, Any]) -> None:
    """
    Write a search snapshot as a JSON owner and standard NPZ sidecar.
    """
    write_document(path, value, tuple(value))


def read_archive(path: Path) -> dict[str, Any]:
    """
    Accept historical single-file ZIP archives and current JSON-owned snapshots.
    """
    return _read_legacy_archive(path) if zipfile.is_zipfile(path) else read_document(path)
