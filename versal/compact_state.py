"""
Versioned JSON metadata plus lossless typed arrays, without pickle or float narrowing.

Record columns preserve Python integer/float/bool distinctions. Old JSON documents
and gzip search snapshots stay readable; only newly written state uses this codec.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

VERSION = 1


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_archive(path: Path, value: Any) -> None:
    arrays = 0
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:

        def write(name: str, data: bytes | str) -> None:
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)

        def pack(item: Any) -> Any:
            nonlocal arrays
            if isinstance(item, dict):
                return {key: pack(item[key]) for key in sorted(item, key=str)}
            if isinstance(item, (list, tuple)):
                if len(item) >= 32 and type(item[0]) in {bool, int, float} and all(type(value) is type(item[0]) for value in item):
                    dtype = {bool: "?", int: "<i8", float: "<f8"}[type(item[0])]
                    try:
                        array = np.asarray(item, dtype=dtype)
                    except OverflowError:
                        return list(item)
                    name = f"arrays/{arrays}.npy"
                    arrays += 1
                    buffer = io.BytesIO()
                    np.save(buffer, array, allow_pickle=False)
                    write(name, buffer.getvalue())
                    return {"$array": name}
                if len(item) >= 16 and all(isinstance(value, dict) for value in item):
                    keys = sorted(set().union(*(value.keys() for value in item)), key=str)
                    if all(value.keys() == item[0].keys() for value in item):
                        return {"$records": {key: pack([value[key] for value in item]) for key in keys}, "$length": len(item)}
                    return {
                        "$sparse_records": {
                            key: {"indices": pack([index for index, value in enumerate(item) if key in value]), "values": pack([value[key] for value in item if key in value])}
                            for key in keys
                        },
                        "$length": len(item),
                    }
                return [pack(value) for value in item]
            return item

        manifest = {"storage_version": VERSION, "data": pack(value)}
        write("manifest.json", json.dumps(manifest, separators=(",", ":")))


def read_archive(path: Path) -> Any:
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["storage_version"] != VERSION:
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
    fields = {key: value[key] for key in bulk_fields if key in value}
    temporary = path.with_suffix(".arrays.tmp")
    write_archive(temporary, fields)
    digest = file_digest(temporary)
    destination = path.with_name(f"{path.stem}.{digest[:20]}.npz")
    if destination.exists():
        temporary.unlink()
    else:
        os.replace(temporary, destination)
    metadata = {key: item for key, item in value.items() if key not in fields}
    metadata["typed_state"] = {"version": VERSION, "file": destination.name, "sha256": digest}
    previous = json.loads(path.read_text()).get("typed_state", {}).get("file") if path.exists() else None
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2))
    os.replace(temporary, path)
    if previous and previous != destination.name:
        path.with_name(previous).unlink(missing_ok=True)


def read_document(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    record = value.pop("typed_state", None)
    if record is not None:
        if record["version"] != VERSION or Path(record["file"]).name != record["file"]:
            raise ValueError("invalid typed state reference")
        source = path.with_name(record["file"])
        if file_digest(source) != record["sha256"]:
            raise ValueError("typed state checksum mismatch")
        value.update(read_archive(source))
    return value
