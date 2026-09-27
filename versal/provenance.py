"""
Content provenance and private dependency copies for support-fold fitting.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from typing import Any

from versal.dataset.icarus import Field
from versal.library import COMPOSITION, MODULE, LibraryEntry, ModuleLibrary, payload_refs


def example_fingerprint(pair: tuple[Field, Field]) -> str:
    digest = hashlib.sha256()
    for value in pair:
        digest.update(
            json.dumps(
                {"axes": [axis.value for axis in value.axes], "type": value.value_type.value, "classes": value.n_classes, "range": value.value_range}, sort_keys=True
            ).encode()
        )
        for tensor in (value.data, value.mask):
            if tensor is None:
                digest.update(b"null")
            else:
                tensor = tensor.detach().cpu().contiguous()
                digest.update(str(tensor.dtype).encode())
                digest.update(str(tuple(tensor.shape)).encode())
                digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def training_fingerprints(pairs: list[tuple[Field, Field]]) -> list[str]:
    return sorted({example_fingerprint(pair) for pair in pairs})


class FoldLibrary(ModuleLibrary):
    """
    In-memory overlay: never writes, resets exposed or unknown nested dependencies.
    """

    def __init__(self, source: ModuleLibrary, held_out: list[tuple[Field, Field]], seed: int) -> None:
        self.source = source
        self.root = source.root
        self.held_out = set(training_fingerprints(held_out))
        self.seed = seed
        self.copies: dict[str, LibraryEntry] = {}
        self.decisions: dict[str, bool] = {}

    def needs_refit(self, key: str, visiting: frozenset[str] = frozenset()) -> bool:
        if key in visiting:
            raise ValueError("cyclic validation dependency")
        if key not in self.decisions:
            entry = self.source.load(key)
            fingerprints, complete = self.source.training_exposure(entry.provenance)
            own = not complete or bool(self.held_out.intersection(fingerprints))
            nested = any(self.needs_refit(child, visiting | {key}) for child in payload_refs(entry.entry_type, entry.payload))
            self.decisions[key] = own or nested
        return self.decisions[key]

    def genome(self, genome: Any, seed: int) -> Any:
        from versal.cross_validation import fresh_genome_weights

        fresh = fresh_genome_weights(genome, seed)
        fresh.macros = [replace(macro, trainable=self.needs_refit(macro.ref.removeprefix("library:"))) for macro in fresh.macros]
        return fresh

    def composition(self, comp: Any, seed: int) -> Any:
        from versal.cross_validation import fresh_composition_glue

        fresh = fresh_composition_glue(comp, seed)
        fresh.nodes = {
            identity: replace(node, trainable=self.needs_refit(node.ref.removeprefix("library:"))) if node.ref.startswith("library:") else node
            for identity, node in fresh.nodes.items()
        }
        return fresh

    def load(self, key: str) -> LibraryEntry:
        if key not in self.copies:
            from versal.evolution.composition import comp_from_dict, comp_to_dict
            from versal.evolution.genome import genome_from_dict, genome_to_dict

            entry = copy.deepcopy(self.source.load(key))
            if self.needs_refit(key):
                seed = int.from_bytes(hashlib.sha256(f"{self.seed}:{key}".encode()).digest()[:8], "big")
                if entry.entry_type == MODULE:
                    entry.payload = genome_to_dict(self.genome(genome_from_dict(entry.payload), seed))
                elif entry.entry_type == COMPOSITION:
                    entry.payload = comp_to_dict(self.composition(comp_from_dict(entry.payload), seed))
                entry.weights_frozen = False
            self.copies[key] = entry
        return self.copies[key]
