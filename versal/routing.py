"""Sparse routing over frozen library experts.

Experts communicate through a shared residual bus for a bounded number of steps. Routed wins are
admissible only after their dominant pathway distills to a verified ``CompositionGenome``; router
state alone remains report-only unless distillation is disabled explicitly.
"""

import copy
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from versal.dataset.icarus import Task
from versal.evolution.composition import (
    BIAS_REF,
    AssemblyContext,
    CompEdgeGene,
    CompNodeGene,
    CompNodeKind,
    CompositionAssemblyError,
    _glue_for,
    assemble,
    comp_from_dict,
    comp_to_dict,
    glue_value_count,
    minimal_composition,
)
from versal.evolution.genome import genome_from_dict
from versal.evolution.loop import AssessedComposition, CompositionGenome, CompTaskSpec
from versal.library import COMPOSITION, MODULE, LibraryEntry, ModuleLibrary, macro_resolver, structural_fingerprint, task_io
from versal.reference_depth import DEFAULT_MAX_INLINE_DEPTH, configured_max_inline_depth
from versal.substrate import SubstrateModule, decode_module
from versal.utils.files import file_sha256
from versal.utils.logging import Logger
from versal.utils.resources import format_bytes

logger = Logger.get_logger()

ROUTER_FORMAT_VERSION = 2
_TRAIN_HISTORY_CAP = 200


def migrate_router_library(source: Path | str, output: Path | str) -> dict[str, Any]:
    """Copy a library and convert its router v1 state to verified v2 shards."""

    source_path, output_path = Path(source).resolve(), Path(output).resolve()
    if output_path.exists():
        raise FileExistsError(f"migration output already exists: {output_path}")
    router = source_path / "router"
    meta_path, state_path = router / "router_meta.json", router / "router_state.pt"
    meta = json.loads(meta_path.read_text())
    if int(meta.get("format_version", 0)) != 1:
        raise ValueError("router migration requires a format-v1 source")
    source_hashes = {path.name: file_sha256(path) for path in (meta_path, state_path)}
    shutil.copytree(source_path, output_path)
    target_router = output_path / "router"
    state = torch.load(state_path, weights_only=True)
    shard_root = target_router / "shards"
    for kind in ("vertices", "inputs", "outputs"):
        (shard_root / kind).mkdir(parents=True, exist_ok=True)

    large_prefixes = ("vertex_in_adapters.", "vertex_out_adapters.", "input_adapters.", "output_heads.")
    core = {name: tensor for name, tensor in state.items() if not name.startswith(large_prefixes)}
    temporary = target_router / ".router_state.pt.tmp"
    torch.save(core, temporary)
    os.replace(temporary, target_router / "router_state.pt")

    def substate(prefix: str, key: str) -> dict[str, torch.Tensor]:
        marker = f"{prefix}.{key}."
        return {name.removeprefix(marker): tensor for name, tensor in state.items() if name.startswith(marker)}

    sanitized = [sanitize_key(str(key)) for key in meta.get("vertex_keys", [])]
    for key in sanitized:
        payload = {"input": substate("vertex_in_adapters", key), "output": substate("vertex_out_adapters", key)}
        torch.save(payload, shard_root / "vertices" / f"{key}.pt")
    for item in meta.get("input_adapter_keys", []):
        key = str(item["key"])
        torch.save(substate("input_adapters", key), shard_root / "inputs" / f"{key}.pt")
    for item in meta.get("output_head_keys", []):
        key = str(item["key"])
        torch.save(substate("output_heads", key), shard_root / "outputs" / f"{key}.pt")

    accounted = set(core)
    for prefix, keys in (
        ("vertex_in_adapters", sanitized),
        ("vertex_out_adapters", sanitized),
        ("input_adapters", [str(item["key"]) for item in meta.get("input_adapter_keys", [])]),
        ("output_heads", [str(item["key"]) for item in meta.get("output_head_keys", [])]),
    ):
        for key in keys:
            accounted.update(name for name in state if name.startswith(f"{prefix}.{key}."))
    if accounted != set(state):
        shutil.rmtree(output_path)
        missing = sorted(set(state) - accounted)
        raise ValueError(f"router migration did not account for state keys: {missing[:5]}")
    migrated = dict(meta)
    migrated["format_version"] = ROUTER_FORMAT_VERSION
    migrated["migrated_from_format"] = 1
    migrated["source_state_sha256"] = source_hashes["router_state.pt"]
    meta_tmp = target_router / ".router_meta.json.tmp"
    meta_tmp.write_text(json.dumps(migrated, indent=2) + "\n")
    os.replace(meta_tmp, target_router / "router_meta.json")
    if source_hashes != {path.name: file_sha256(path) for path in (meta_path, state_path)}:
        shutil.rmtree(output_path)
        raise RuntimeError("source router changed during migration")
    return {
        "format_version": ROUTER_FORMAT_VERSION,
        "source": str(source_path),
        "output": str(output_path),
        "core_tensors": len(core),
        "vertex_shards": len(sanitized),
        "input_shards": len(meta.get("input_adapter_keys", [])),
        "output_shards": len(meta.get("output_head_keys", [])),
        "source_hashes": source_hashes,
    }


def sanitize_key(raw: str) -> str:
    """nn.ModuleDict / nn.ParameterDict keys must be attribute-safe; keep a reverse map in meta."""
    return re.sub(r"[^0-9A-Za-z_]", "_", raw)


def _is_temporal_signature(signature: str) -> bool:
    return "|" in signature and "T" in signature.split("|", 1)[1].split(",")


def _entry_widths(entry: LibraryEntry) -> tuple[int, int]:
    in_width = sum(int(item["width"]) for item in entry.io["inputs"])
    out_width = int(entry.io["output"]["width"])
    return in_width, out_width


def _bottleneck_linear(in_features: int, out_features: int, rank: int) -> nn.Module:
    """A rank-limited adapter (the anti-bypass lever): rank > 0 forces the direct path through a
    narrow bottleneck so the adapters alone cannot absorb the task and routing must earn its keep.
    rank 0 (or a rank that would not actually shrink the map) stays a plain dense Linear."""
    if 0 < rank < min(in_features, out_features):
        return nn.Sequential(nn.Linear(in_features, rank, bias=False), nn.Linear(rank, out_features))
    return nn.Linear(in_features, out_features)


@dataclass
class RouterVertex:
    """One expert descriptor; lazy services decode its frozen module only when selected."""

    original_key: str
    sanitized_key: str
    in_width: int
    out_width: int
    module: SubstrateModule | None


def build_vertex(entry: LibraryEntry, library: ModuleLibrary, *, max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH) -> RouterVertex | None:
    """Decode an entry into a frozen expert, returning ``None`` when it is incompatible."""
    if entry.payload.get("representation") != "spatial" and _is_temporal_signature(entry.io["inputs"][0].get("signature", "")):
        return None
    in_width, out_width = _entry_widths(entry)
    try:
        if entry.entry_type == MODULE and "field_template" in entry.payload:
            from versal.field import decode_field_payload, field_feature_width

            module, contract = decode_field_payload(entry.payload, library=library, max_inline_depth=max_inline_depth)
            in_width = field_feature_width(contract.input_channels)
            out_width = len(genome_from_dict(entry.payload).output_ids)
        elif entry.entry_type == MODULE:
            module: SubstrateModule = decode_module(
                genome_from_dict(entry.payload),
                in_width,
                out_width,
                macro_resolver=macro_resolver(library),
                max_inline_depth=max_inline_depth,
                _reference_stack=(entry.key,),
            )
        elif entry.entry_type == COMPOSITION:
            comp = comp_from_dict(entry.payload)
            # Positional bank columns: consecutive ranges per non-bias INPUT node in id order, the
            # exact `_nested_context` convention a referenced composition reads its input by.
            columns: dict[str, Sequence[int]] = {}
            cursor = 0
            for node_id in comp.input_ids:
                node = comp.nodes[node_id]
                if node.ref == BIAS_REF:
                    continue
                columns[node.ref] = range(cursor, cursor + node.out_width)
                cursor += node.out_width
            ctx = AssemblyContext(bank_columns=columns, library=library, max_inline_depth=max_inline_depth, expansion_stack=[entry.key])
            module = assemble(comp, ctx, in_width)
        else:
            return None
    except (ValueError, CompositionAssemblyError, KeyError) as error:
        logger.debug("library entry %s not routable: %s", entry.key, error)
        return None
    for parameter in module.parameters():
        parameter.requires_grad_(False)  # experts are frozen; only adapters/gate/heads learn
    return RouterVertex(original_key=entry.key, sanitized_key=sanitize_key(entry.key), in_width=in_width, out_width=out_width, module=module)


class RoutedNet(nn.Module):
    """The shared-bus MoE. Persistent state is everything trainable (vertex adapters + embeddings,
    signature input adapters, output heads, gate, norm); experts are rebuilt from the library.

    Growth is append-only by construction: the gate scores vertices by an embedding dot product
    (never a Linear onto V outputs), and every dict is keyed by sanitized library key or signature,
    so a grown state_dict is a superset of the old one and old rows stay byte-identical.
    """

    def __init__(
        self,
        *,
        d_model: int,
        top_k: int,
        max_steps: int,
        adapter_rank: int = 0,
        expert_ablation: str = "none",
        halting: bool = False,
        ponder_epsilon: float = 0.01,
        ponder_cost: float = 0.001,
        edge_bias: bool = False,
        edge_dim: int = 8,
        lazy_residency: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.top_k = top_k
        self.max_steps = max_steps
        self.adapter_rank = adapter_rank
        self.expert_ablation = expert_ablation
        self.halting = halting
        self.ponder_epsilon = ponder_epsilon
        self.ponder_cost = ponder_cost
        self.edge_bias = edge_bias
        self.edge_dim = edge_dim
        self.lazy_residency = lazy_residency
        self.shard_loader: Any | None = None
        self._report_directory: tempfile.TemporaryDirectory[str] | None = None
        self.expert_loader: Any | None = None
        self.vertex_in_adapters = nn.ModuleDict()
        self.vertex_out_adapters = nn.ModuleDict()
        self.vertex_embeddings = nn.ParameterDict()
        # Explicit pathway structure (Stage C): edge_bias[i, j] = edge_out[i] . edge_in[j], a
        # factorized form of the V x V bias matrix that keeps growth append-only (a raw [V, V]
        # Parameter would need a resize on every new vertex, breaking the persistence invariant).
        self.vertex_edge_out = nn.ParameterDict()
        self.vertex_edge_in = nn.ParameterDict()
        self.input_adapters = nn.ModuleDict()
        self.output_heads = nn.ModuleDict()
        self.output_signature_embeddings = nn.ParameterDict()
        self.task_condition = nn.Linear(2 * d_model, d_model)
        self.gate_projection = nn.Linear(2 * d_model, d_model)
        self.bus_norm = nn.LayerNorm(d_model)
        self.halt_head = nn.Linear(d_model, 1) if halting else None
        self._vertices: dict[str, RouterVertex] = {}  # sanitized key -> expert (rebuilt, not persisted)
        self._vertex_order: list[str] = []  # sanitized keys, insertion order = persisted row order
        self._retired: set[str] = set()
        self.input_adapter_widths: dict[str, int] = {}  # sanitized key -> raw width (for meta/rebuild)
        self.output_head_widths: dict[str, int] = {}
        self.last_aux_loss: torch.Tensor = torch.zeros(())
        self.last_gate_stats: dict[str, float] = {}
        self.last_vertex_names: list[str] = []
        self.last_selections: list[torch.Tensor] = []  # per step: [batch, k] selected vertex positions
        self.last_probs: list[torch.Tensor] = []  # per step: [batch, k] gate probs (each row sums to 1)
        self.last_trace: torch.Tensor | None = None  # [batch, steps_run, out_width] when collected
        self.last_expected_steps: float = 0.0  # halting: mean expected steps (the ponder diagnostic)

    # vertex table

    def register_vertex(self, vertex: RouterVertex, *, embedding: torch.Tensor | None = None, lazy: bool = False) -> None:
        key = vertex.sanitized_key
        if key in self.vertex_embeddings:
            self._vertices[key] = vertex  # adapters/embedding already exist (e.g. rebuilt after load)
            return
        if embedding is not None:
            # A distilled vertex is BORN where the task that produced it lives in latent space,
            # so the gate finds it for that task family from the first step.
            embedding = embedding.detach().clone()
        elif len(self.vertex_embeddings) == 0:
            embedding = torch.randn(self.d_model) * 0.02
        else:
            # A newcomer starts "roughly average" until evidence arrives: mean of peers plus noise.
            mean = torch.stack([self.vertex_embeddings[name].detach() for name in self._vertex_order]).mean(0)
            embedding = mean + torch.randn(self.d_model) * 0.02
        self.vertex_embeddings[key] = nn.Parameter(embedding)
        if not lazy:
            self.vertex_in_adapters[key] = _bottleneck_linear(self.d_model, vertex.in_width, self.adapter_rank)
            self.vertex_out_adapters[key] = _bottleneck_linear(vertex.out_width, self.d_model, self.adapter_rank)
        if self.edge_bias:
            self.vertex_edge_out[key] = nn.Parameter(torch.randn(self.edge_dim) * 0.02)
            self.vertex_edge_in[key] = nn.Parameter(torch.randn(self.edge_dim) * 0.02)
        if lazy:
            vertex.module = None
        self._vertices[key] = vertex
        self._vertex_order.append(key)

    def sync_with_library(
        self,
        library: ModuleLibrary,
        *,
        include_compositions: bool = True,
        exclude_temporal: bool = True,
        pending_embeddings: dict[str, torch.Tensor] | None = None,
        max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
        lazy_residency: bool = False,
        excluded_keys: set[str] | None = None,
    ) -> int:
        """Append vertices for library keys not yet in the table; refresh the retired mask. Returns
        the number of new vertices. The vertex set only grows (entries tombstone, never delete).
        `pending_embeddings` maps a structural fingerprint to the task embedding that produced a
        distilled entry; a matching newcomer is born at that latent position (consumed on use)."""
        added = 0
        known = {vertex.original_key for vertex in self._vertices.values()}
        for summary in library.summaries(include_retired=True):
            key = summary["key"]
            if excluded_keys and key in excluded_keys:
                continue
            sanitized = sanitize_key(key)
            if summary.get("retired", False):
                if sanitized in self.vertex_embeddings:
                    self._retired.add(sanitized)
                continue
            if key in known:
                self._retired.discard(sanitized)
                continue
            entry = library.load(key)
            if entry.entry_type == COMPOSITION and not include_compositions:
                continue
            if exclude_temporal and entry.payload.get("representation") != "spatial" and _is_temporal_signature(entry.io["inputs"][0].get("signature", "")):
                continue
            vertex = build_vertex(entry, library, max_inline_depth=max_inline_depth)
            if vertex is None:
                continue
            embedding = pending_embeddings.pop(structural_fingerprint(entry.entry_type, entry.payload), None) if pending_embeddings else None
            self.register_vertex(vertex, embedding=embedding)
            added += 1
        return added

    def remove_vertex(self, key: str) -> bool:
        """Remove one expert from the complete routing candidate set at a task boundary."""

        if key not in self._vertices:
            return False
        for container in (self.vertex_embeddings, self.vertex_in_adapters, self.vertex_out_adapters, self.vertex_edge_out, self.vertex_edge_in):
            if key in container:
                del container[key]
        self._vertices.pop(key, None)
        self._vertex_order = [name for name in self._vertex_order if name != key]
        self._retired.discard(key)
        self.last_gate_stats.pop(key, None)
        return True

    # lazy per-signature surfaces

    def ensure_input_adapter(self, signature: str, width: int) -> str:
        key = sanitize_key(f"{signature}:{width}")
        if key not in self.input_adapters:
            if key in self.input_adapter_widths and self.shard_loader is not None:
                self.shard_loader("input", key)
            else:
                self.input_adapters[key] = _bottleneck_linear(width, self.d_model, self.adapter_rank)
                self.input_adapter_widths[key] = width
        return key

    def ensure_output_head(self, signature: str, width: int) -> str:
        key = sanitize_key(f"{signature}:{width}")
        if key not in self.output_heads:
            if key in self.output_head_widths and self.shard_loader is not None:
                self.shard_loader("output", key)
            else:
                self.output_heads[key] = nn.Linear(self.d_model, width)  # heads stay dense: they must express the output
                self.output_head_widths[key] = width
                self.output_signature_embeddings[key] = nn.Parameter(torch.randn(self.d_model) * 0.02)
        return key

    def task_embedding(self, support_input: torch.Tensor, input_key: str, head_key: str) -> torch.Tensor:
        self._ensure_signature_resident(input_key, head_key)
        pooled = self.input_adapters[input_key](support_input).mean(dim=0)
        return torch.tanh(self.task_condition(torch.cat([pooled, self.output_signature_embeddings[head_key]])))

    def _ensure_signature_resident(self, input_key: str, head_key: str) -> None:
        if input_key not in self.input_adapters and input_key in self.input_adapter_widths and self.shard_loader is not None:
            self.shard_loader("input", input_key)
        if head_key not in self.output_heads and head_key in self.output_head_widths and self.shard_loader is not None:
            self.shard_loader("output", head_key)

    def route(self, x: torch.Tensor, *, input_key: str, head_key: str, task_embed: torch.Tensor, collect_trace: bool = False) -> torch.Tensor:
        """Bounded bus updates, then the head readout. Cycles in the module graph are legal (A at
        step 1 can feed B at step 2 which feeds A at step 3); every pass executes at most
        `max_steps` finite updates, so it cannot loop forever. With `halting` on, a learned
        geometric halting head weights per-step readouts (stop mass p_t times the survival product)
        and execution EXITS EARLY once every sample has spent its halting mass: halting only ever
        shortens the unroll under the same hard cap."""
        self._ensure_signature_resident(input_key, head_key)
        input_inject = self.input_adapters[input_key](x)
        h = input_inject
        aux_terms: list[torch.Tensor] = []
        usage: dict[str, float] = {}
        self.last_selections = []
        self.last_probs = []
        step_readouts: list[torch.Tensor] = []
        halt_weights: list[torch.Tensor] = []
        survival = torch.ones(x.shape[0], 1, dtype=x.dtype)
        live_names = [name for name in self._vertex_order if name not in self._retired]
        self.last_vertex_names = list(live_names)
        previous_selection: torch.Tensor | None = None
        for step in range(self.max_steps):
            if live_names:
                moe, aux, step_usage, previous_selection = self._moe_step(h, task_embed, live_names, previous_selection)
                aux_terms.append(aux)
                for name, value in step_usage.items():
                    usage[name] = usage.get(name, 0.0) + value
            else:
                moe = torch.zeros_like(h)
            h = self.bus_norm(h + input_inject + moe)
            if collect_trace or self.halting:
                step_readouts.append(self.output_heads[head_key](h))
            if self.halting and self.halt_head is not None:
                last = step == self.max_steps - 1
                stop_mass = survival if last else torch.sigmoid(self.halt_head(h)) * survival  # the cap absorbs leftover mass
                halt_weights.append(stop_mass)
                survival = survival - stop_mass
                if bool((survival <= self.ponder_epsilon).all()):
                    break  # every sample has halted: the unroll genuinely shortens
        self.last_aux_loss = torch.stack(aux_terms).mean() if aux_terms else torch.zeros(())
        if self.halting and halt_weights:
            weights = torch.stack(halt_weights, dim=1)  # [B, steps_run, 1]
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            expected_steps = (weights.squeeze(-1) * torch.arange(1, weights.shape[1] + 1, dtype=x.dtype)).sum(dim=1).mean()
            self.last_aux_loss = self.last_aux_loss + self.ponder_cost * expected_steps
            self.last_expected_steps = float(expected_steps.detach())
            output = (torch.stack(step_readouts, dim=1) * weights).sum(dim=1)
        else:
            output = self.output_heads[head_key](h)
        self.last_trace = torch.stack(step_readouts, dim=1) if step_readouts else None
        total = sum(usage.values()) or 1.0
        self.last_gate_stats = {name: value / total for name, value in usage.items()}
        return output

    def routing_trace(self, x: torch.Tensor, *, input_key: str, head_key: str, task_embed: torch.Tensor) -> torch.Tensor:
        """Per-step head readouts, [batch, steps_run, output_width]: the `refine_trace` analogue for
        deep supervision (a `support_loss_deep`-shaped loss over routing steps)."""
        self.route(x, input_key=input_key, head_key=head_key, task_embed=task_embed, collect_trace=True)
        assert self.last_trace is not None
        return self.last_trace

    def _moe_step(
        self, h: torch.Tensor, task_embed: torch.Tensor, live_names: list[str], previous_selection: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float], torch.Tensor]:
        batch = h.shape[0]
        embeddings = torch.stack([self.vertex_embeddings[name] for name in live_names])  # [V, d]
        query = self.gate_projection(torch.cat([h, task_embed.expand(batch, -1)], dim=1))  # [B, d]
        logits = query @ embeddings.T  # [B, V]
        if self.edge_bias and previous_selection is not None:
            # Pathway prior: experts that fired last step bias which experts fire next.
            edge_out = torch.stack([self.vertex_edge_out[name] for name in live_names])  # [V, e]
            edge_in = torch.stack([self.vertex_edge_in[name] for name in live_names])  # [V, e]
            fired = edge_out[previous_selection].mean(dim=1)  # [B, e]
            logits = logits + fired @ edge_in.T
        k = min(self.top_k, len(live_names))
        top_values, top_indices = logits.topk(k, dim=1)
        top_probs = torch.softmax(top_values, dim=1)  # [B, k]
        self.last_selections.append(top_indices.detach())
        self.last_probs.append(top_probs.detach())
        # Switch-style load balance: importance (mean softmax mass) x load (fraction of selections).
        full_probs = torch.softmax(logits, dim=1)
        selection_counts = torch.zeros(len(live_names), dtype=h.dtype).scatter_add_(0, top_indices.reshape(-1), torch.ones(batch * k, dtype=h.dtype))
        load = selection_counts / (batch * k)
        aux = len(live_names) * (full_probs.mean(dim=0) * load).sum()

        moe = torch.zeros_like(h)
        usage: dict[str, float] = {}
        for vertex_position in torch.unique(top_indices):
            index = int(vertex_position)
            name = live_names[index]
            if name not in self.vertex_in_adapters and self.shard_loader is not None:
                self.shard_loader("vertex", name)
            selected = top_indices == index  # [B, k]
            weight = (top_probs * selected).sum(dim=1, keepdim=True)  # [B, 1], zero for non-selectors
            vertex = self._vertices[name]
            if vertex.module is None and self.expert_loader is not None:
                self.expert_loader(name)
            if vertex.module is None:
                raise RuntimeError(f"router expert {name!r} is not resident and has no loader")
            expert_in = self.vertex_in_adapters[name](h)
            expert_out = torch.zeros(batch, vertex.out_width, dtype=h.dtype) if self.expert_ablation == "zero" else vertex.module(expert_in)
            moe = moe + weight * self.vertex_out_adapters[name](expert_out)
            usage[name] = float(weight.detach().sum())
        return moe, aux, usage, top_indices


class RoutedTaskView(nn.Module):
    """Binds the router to ONE task's keys and support tensor, exposing a plain `forward(x)`, so the
    unchanged `evaluate` / `support_loss` machinery scores the router like any substrate."""

    def __init__(self, net: RoutedNet, *, input_key: str, head_key: str, support_input: torch.Tensor) -> None:
        super().__init__()
        self.net = net
        self.input_key = input_key
        self.head_key = head_key
        self.support_input = support_input

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Task conditioning recomputes from the support set each pass, so it tracks adapter training.
        task_embed = self.net.task_embedding(self.support_input, self.input_key, self.head_key)
        return self.net.route(x, input_key=self.input_key, head_key=self.head_key, task_embed=task_embed)


@dataclass(frozen=True)
class RoutedSolution:
    """
    A routed candidate with an optional frozen executable snapshot for held-out reporting.
    """

    router_version: int
    input_key: str
    head_key: str
    zero_shot: bool
    zero_shot_metric: float
    trained_metric: float
    steps_used: int
    expert_usage: dict[str, float] = field(default_factory=dict)
    snapshot: Any = field(default=None, repr=False, compare=False)
    identity: str | None = None


def frozen_router(net: RoutedNet) -> RoutedNet:
    """
    Copy trained parameters and freeze lazy shards for later held-out reporting.
    """
    memo: dict[int, Any] = {}
    visited: set[int] = set()

    def detach(value: Any) -> None:
        if id(value) in visited:
            return
        visited.add(id(value))
        if isinstance(value, torch.Tensor) and not isinstance(value, nn.Parameter):
            memo[id(value)] = value.detach().clone()
        elif isinstance(value, dict):
            for item in value.values():
                detach(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                detach(item)
        elif isinstance(value, nn.Module):
            detach(value.__dict__)

    detach(net)
    owner = getattr(net.shard_loader, "__self__", None)
    if owner is not None:
        # Expert payloads are immutable library entries; copying the whole library cache would
        # duplicate unrelated populations. The mutable routing service itself is copied.
        memo[id(owner.library)] = owner.library
    snapshot = copy.deepcopy(net, memo)
    copied_owner = getattr(snapshot.shard_loader, "__self__", None)
    if copied_owner is not None:
        if copied_owner.persist_dir is not None and copied_owner.persist_dir.exists():
            directory = tempfile.TemporaryDirectory(prefix="versal-router-report-")
            destination = Path(directory.name)
            for source in copied_owner.persist_dir.rglob("*.pt"):
                target = destination / source.relative_to(copied_owner.persist_dir)
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(source, target)  # live saves atomically replace shards, preserving this inode
                except OSError:
                    shutil.copy2(source, target)
            copied_owner.persist_dir = destination
            snapshot._report_directory = directory
        loader = snapshot.shard_loader
        assert loader is not None
        random_state = torch.get_rng_state().numpy().tobytes()

        def load_frozen(kind: str, key: str) -> None:
            seed = int.from_bytes(hashlib.sha256(random_state + f"{kind}:{key}".encode()).digest()[:8], "big")
            with torch.random.fork_rng(devices=[]):
                # Lazy adapters initialize on CPU. Global manual_seed would also reset
                # CUDA/MPS streams during held-out reporting, outside this CPU RNG guard.
                torch.random.default_generator.manual_seed(seed)
                loader(kind, key)

        snapshot.shard_loader = load_frozen
    return snapshot


def mean_firing_step(step_masses: list[float]) -> float | None:
    """The mass-weighted mean unroll step at which a vertex fires; None when it never has."""
    total = sum(step_masses)
    if total <= 0.0:
        return None
    return sum(index * mass for index, mass in enumerate(step_masses)) / total


def overmind_vertex_order(embedding_ordered: list[str], retired: set[str], step_usage: dict[str, list[float]]) -> list[str]:
    """The portrait's row order: live vertices that have actually fired sort by mean firing step
    (early experts land near the input band, late ones near the output band), zero-traffic live
    vertices follow in latent order, retired vertices last."""
    mean_steps = {name: mean_firing_step(step_usage.get(name, [])) for name in embedding_ordered}
    rank = {name: index for index, name in enumerate(embedding_ordered)}
    live = [name for name in embedding_ordered if name not in retired]
    trafficked = sorted((name for name in live if mean_steps[name] is not None), key=lambda name: (float(mean_steps[name] or 0.0), rank[name]))
    untrafficked = [name for name in live if mean_steps[name] is None]
    tail = [name for name in embedding_ordered if name in retired]
    return trafficked + untrafficked + tail


class RouterService:
    """Owns the persistent RoutedNet, its growth against the library, and the disk round-trip."""

    def __init__(
        self,
        library: ModuleLibrary,
        *,
        d_model: int,
        top_k: int,
        max_steps: int,
        adapter_rank: int = 0,
        expert_ablation: str = "none",
        halting: bool = False,
        ponder_epsilon: float = 0.01,
        ponder_cost: float = 0.001,
        edge_bias: bool = False,
        persist_dir: Path | None = None,
        persist_strict: bool = False,
        image_dir: Path | None = None,
        max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
        lazy_residency: bool = False,
        lifecycle_enabled: bool = False,
        route_patience_tasks: int = 24,
        route_activity_floor: float = 0.01,
        route_traffic_decay: float = 0.95,
        sync_on_load: bool = True,
    ) -> None:
        self.library = library
        self.persist_dir = persist_dir
        self.persist_strict = persist_strict
        self.image_dir = image_dir  # <library_dir>/images; where full + pruned overmind portraits land
        self.adapter_rank = adapter_rank
        self.max_inline_depth = max_inline_depth
        self.lazy_residency = lazy_residency
        self.lifecycle_enabled = lifecycle_enabled
        self.route_patience_tasks = max(1, int(route_patience_tasks))
        self.route_activity_floor = max(0.0, float(route_activity_floor))
        self.route_traffic_decay = min(1.0, max(0.0, float(route_traffic_decay)))
        self.route_epoch = 0
        self.route_life: dict[str, int] = {}
        self.evicted: dict[str, dict[str, int]] = {}
        self.last_lifecycle_metrics: dict[str, float] = {}
        self.version = 0
        self.train_history: list[dict[str, Any]] = []
        # fingerprint -> task embedding for freshly distilled entries awaiting their vertex; in-memory
        # only (a cross-run newcomer just gets the mean+noise init, which is fine).
        self.pending_embeddings: dict[str, torch.Tensor] = {}
        # Lifetime routing TRAFFIC (persisted in meta): summed gate mass per vertex, observed
        # step-to-step co-firing between vertices, and per-unroll-step gate mass (which experts fire
        # EARLY vs LATE; the overmind's top-down flow order and its input/output feed widths). This
        # is what makes the overmind's edges REAL observed routing, not just the learned prior, and
        # it survives offline renders.
        self.usage_totals: dict[str, float] = {}
        self.transition_totals: dict[str, dict[str, float]] = {}
        self.step_usage_totals: dict[str, list[float]] = {}
        self._rendered_signature: tuple[Any, ...] | None = None
        self.net = RoutedNet(
            d_model=d_model,
            top_k=top_k,
            max_steps=max_steps,
            adapter_rank=adapter_rank,
            expert_ablation=expert_ablation,
            halting=halting,
            ponder_epsilon=ponder_epsilon,
            ponder_cost=ponder_cost,
            edge_bias=edge_bias,
            lazy_residency=lazy_residency,
        )
        self.net.shard_loader = self._load_shard
        self.net.expert_loader = self._load_expert
        if persist_dir is not None and (persist_dir / "router_meta.json").exists():
            self._load(persist_dir, sync=sync_on_load)

    def sync(self, *, include_compositions: bool = True, exclude_temporal: bool = True, render: bool = True) -> int:
        revived = 0
        for key, record in list(self.evicted.items()):
            summary = self.library.summary(key)
            if summary is None or summary.get("retired", False):
                continue
            stats = summary.get("stats") or {}
            if int(stats.get("last_reuse_epoch", 0)) > int(record.get("reuse_epoch", 0)):
                self.evicted.pop(key, None)
                revived += 1
        added = self.net.sync_with_library(
            self.library,
            include_compositions=include_compositions,
            exclude_temporal=exclude_temporal,
            pending_embeddings=self.pending_embeddings,
            max_inline_depth=self.max_inline_depth,
            lazy_residency=self.lazy_residency,
            excluded_keys=set(self.evicted),
        )
        for name in self.net._vertex_order:
            self.route_life.setdefault(name, self.route_patience_tasks)
        self.last_lifecycle_metrics = {"router_vertices_revived": float(revived)} if revived else {}
        if render:
            self.render_overmind()  # the signature guard catches additions, revival, and retirement
        return added

    def note_pending_embedding(self, fingerprint: str, embedding: torch.Tensor) -> None:
        self.pending_embeddings[fingerprint] = embedding.detach().clone()

    def record_traffic(self) -> dict[str, float]:
        """Fold the LAST route()'s gate decisions into the lifetime traffic ledgers: per-vertex gate
        mass (usage_totals) and consecutive-step co-firing (transition_totals, directed). Called once
        per routed task after its final evaluation, so the ledgers reflect what the router actually
        did, batch-averaged, across its whole life."""
        net = self.net
        if not net.last_selections:
            return dict(self.last_lifecycle_metrics)
        live_names = list(net.last_vertex_names)
        if not live_names:
            return dict(self.last_lifecycle_metrics)
        expired_edges = 0
        if self.lifecycle_enabled:
            self.route_epoch += 1
            for name in list(self.usage_totals):
                self.usage_totals[name] *= self.route_traffic_decay
                if self.usage_totals[name] < 1e-4:
                    self.usage_totals.pop(name, None)
            for name, values in list(self.step_usage_totals.items()):
                decayed = [value * self.route_traffic_decay for value in values]
                if max(decayed, default=0.0) < 1e-4:
                    self.step_usage_totals.pop(name, None)
                else:
                    self.step_usage_totals[name] = decayed
            for source, row in list(self.transition_totals.items()):
                for target in list(row):
                    row[target] *= self.route_traffic_decay
                    if row[target] < 1e-4:
                        row.pop(target, None)
                        expired_edges += 1
                if not row:
                    self.transition_totals.pop(source, None)
        step_weights: list[torch.Tensor] = []
        for selections, probs in zip(net.last_selections, net.last_probs):
            weights = torch.zeros(len(live_names)).scatter_add_(0, selections.reshape(-1), probs.reshape(-1).to(torch.float32)) / selections.shape[0]
            step_weights.append(weights)
        for step_index, weights in enumerate(step_weights):
            for name, weight in zip(live_names, weights.tolist()):
                if weight > 1e-4:
                    self.usage_totals[name] = self.usage_totals.get(name, 0.0) + weight
                    # Ragged per-step lists are fine: halting (default off) can shorten a run, which
                    # makes "last element" a slightly biased exit estimate; accepted.
                    steps = self.step_usage_totals.setdefault(name, [])
                    while len(steps) <= step_index:
                        steps.append(0.0)
                    steps[step_index] += weight
        for earlier, later in zip(step_weights, step_weights[1:]):
            for source, source_weight in zip(live_names, earlier.tolist()):
                if source_weight <= 1e-3:
                    continue
                row = self.transition_totals.setdefault(source, {})
                for target, target_weight in zip(live_names, later.tolist()):
                    if target_weight <= 1e-3:
                        continue
                    row[target] = row.get(target, 0.0) + source_weight * target_weight

        expired: list[str] = []
        if self.lifecycle_enabled:
            active = {name for name, mass in net.last_gate_stats.items() if mass >= self.route_activity_floor}
            for name in live_names:
                vertex = net._vertices.get(name)
                if vertex is None:
                    continue
                if name in active:
                    self.route_life[name] = self.route_patience_tasks
                    self.library.note_reuse(vertex.original_key, channel="route")
                else:
                    self.route_life[name] = self.route_life.get(name, self.route_patience_tasks) - 1
                    if self.route_life[name] <= 0:
                        expired.append(name)
            for name in expired:
                vertex = net._vertices.get(name)
                if vertex is None:
                    continue
                original_key = vertex.original_key
                self.library.mark_route_evicted(original_key)
                summary = self.library.summary(original_key) or {}
                reuse_epoch = int((summary.get("stats") or {}).get("last_reuse_epoch", self.library.task_epoch + 1))
                self.evicted[original_key] = {"route_epoch": self.route_epoch, "reuse_epoch": reuse_epoch}
                self._remove_vertex(name)
        metrics = dict(self.last_lifecycle_metrics)
        if expired:
            metrics["router_vertices_expired"] = float(len(expired))
        if expired_edges:
            metrics["router_edges_expired"] = float(expired_edges)
        self.last_lifecycle_metrics = metrics
        # The portrait visualizes adapters, gate mass, firing steps, and transitions, not merely
        # vertex membership. Refresh at this task boundary even when no lifecycle event occurred;
        # the snapshot signature below suppresses a truly unchanged redraw.
        self.render_overmind()
        return dict(metrics)

    def _remove_vertex(self, name: str) -> None:
        self.route_life.pop(name, None)
        self.usage_totals.pop(name, None)
        self.step_usage_totals.pop(name, None)
        self.transition_totals.pop(name, None)
        for row in self.transition_totals.values():
            row.pop(name, None)
        self.net.remove_vertex(name)
        if self.persist_dir is not None:
            (self.persist_dir / "shards" / "vertices" / f"{name}.pt").unlink(missing_ok=True)

    def _pathways(self, ordered_names: list[str], *, per_vertex: int = 3, floor: float = 1e-3) -> list[tuple[int, int, float]]:
        """Directed (source, target, weight) pathway edges over `ordered_names` indices: observed
        transition traffic when any exists, else the edge_bias prior (positive entries only), both
        normalized so the strongest edge is 1.0. Capped per source vertex to stay readable."""
        index_of = {name: index for index, name in enumerate(ordered_names)}
        raw: dict[tuple[int, int], float] = {}
        if self.transition_totals:
            for source, row in self.transition_totals.items():
                if source not in index_of:
                    continue
                for target, weight in row.items():
                    if target in index_of and weight > 0.0:
                        raw[(index_of[source], index_of[target])] = weight
        elif self.net.edge_bias and len(self.net.vertex_edge_out) > 0:
            with torch.no_grad():
                for source in ordered_names:
                    if source not in self.net.vertex_edge_out:
                        continue
                    for target in ordered_names:
                        # A diagonal prior is not evidence of recurrent routing. It otherwise draws
                        # a card-local anchor/output line merely because one expert owns both the
                        # entry and exit traffic. Observed diagonal transitions above remain intact.
                        if source == target:
                            continue
                        if target not in self.net.vertex_edge_in:
                            continue
                        bias = float(self.net.vertex_edge_out[source] @ self.net.vertex_edge_in[target])
                        if bias > 0.0:
                            raw[(index_of[source], index_of[target])] = bias
        if not raw:
            return []
        peak = max(raw.values())
        by_source: dict[int, list[tuple[int, int, float]]] = {}
        for (source, target), weight in raw.items():
            normalized = weight / peak
            if normalized >= floor:
                by_source.setdefault(source, []).append((source, target, normalized))
        pathways: list[tuple[int, int, float]] = []
        for edges in by_source.values():
            pathways.extend(sorted(edges, key=lambda edge: -edge[2])[:per_vertex])
        return pathways

    def _embedding_order(self) -> list[str]:
        """Vertex names ordered by the 1D principal projection of their gate embeddings, so experts
        the gate treats as similar sit ADJACENT in the portrait (the latent locality made visible)."""
        names = list(self.net._vertex_order)
        if len(names) < 3:
            return names
        with torch.no_grad():
            stacked = torch.stack([self.net.vertex_embeddings[name].detach() for name in names])
            centered = stacked - stacked.mean(dim=0)
            _u, _s, v = torch.linalg.svd(centered, full_matrices=False)
            projection = (centered @ v[0]).tolist()
        return [name for _value, name in sorted(zip(projection, names), key=lambda pair: pair[0])]

    def render_overmind(self) -> None:
        """
        Draw historical and current-only eight-column overmind portraits.

        Route-evicted experts remain in the full image as retired historical cards while the
        pruned companion omits them. Refreshed on structural, adapter, or observed-traffic
        changes; never raises.
        """
        if self.image_dir is None:
            return
        from versal.rendering_solutions import collect_solution_paths

        try:
            solution_paths = collect_solution_paths(self.library)
        except Exception as error:
            logger.debug("overmind solution evidence unavailable: %s", error)
            solution_paths = ()
        current_keys = {self.net._vertices[name].original_key for name in self.net._vertex_order}
        vertices = tuple((self.net._vertices[name].original_key, name in self.net._retired) for name in self.net._vertex_order) + tuple(
            (key, True) for key in sorted(self.evicted) if key not in current_keys
        )
        signature: tuple[Any, ...] = (
            vertices,
            tuple(sorted(self.net.input_adapter_widths.items())),
            tuple(sorted(self.net.output_head_widths.items())),
            tuple(sorted((name, round(value, 12)) for name, value in self.usage_totals.items())),
            tuple(sorted((name, tuple(round(value, 12) for value in values)) for name, values in self.step_usage_totals.items())),
            tuple(sorted((source, tuple(sorted((target, round(value, 12)) for target, value in row.items()))) for source, row in self.transition_totals.items())),
            solution_paths,
        )
        if not vertices and not solution_paths:
            self._rendered_signature = signature
            return
        if signature == self._rendered_signature:
            return
        try:
            from versal.rendering import OvermindVertex, OvermindView, overmind_vertex_label, render_overmind, submit_render

            embedding_ordered = self._embedding_order()
            rank = {name: index for index, name in enumerate(embedding_ordered)}
            ordered_names = overmind_vertex_order(embedding_ordered, self.net._retired, self.step_usage_totals)
            total_usage = sum(self.usage_totals.values()) or 1.0
            # Feed widths: step-0 / final-step gate mass, peak-normalized like _pathways. Pre-ledger
            # meta (or a fresh library) falls back to lifetime usage for both; else zeros and the
            # renderer draws its uniform thin feeds.
            entry_raw = {name: steps[0] for name, steps in self.step_usage_totals.items() if steps}
            exit_raw = {name: steps[-1] for name, steps in self.step_usage_totals.items() if steps}
            if not entry_raw:
                entry_raw = dict(self.usage_totals)
                exit_raw = dict(self.usage_totals)
            entry_peak = max(entry_raw.values(), default=0.0) or 1.0
            exit_peak = max(exit_raw.values(), default=0.0) or 1.0
            vertices = []
            for name in ordered_names:
                vertex = self.net._vertices[name]
                retired = name in self.net._retired
                share = self.usage_totals.get(name, 0.0) / total_usage
                try:
                    stone = bool(self.library.load(vertex.original_key).provenance.get("stepping_stone", False))
                except KeyError:
                    stone = False
                vertices.append(
                    OvermindVertex(
                        key=vertex.original_key,
                        label=overmind_vertex_label(vertex.original_key, usage=share, stepping_stone=stone, retired=retired),
                        retired=retired,
                        usage=share,
                        entry_share=entry_raw.get(name, 0.0) / entry_peak,
                        exit_share=exit_raw.get(name, 0.0) / exit_peak,
                        mean_step=mean_firing_step(self.step_usage_totals.get(name, [])),
                        embedding_rank=rank[name],
                        stepping_stone=stone,
                    )
                )
            # Route decay removes parameters from the active model, but its library payload still
            # exists until ordinary library GC. Keep that history visible only in the full image.
            for offset, key in enumerate(sorted(self.evicted)):
                if key in current_keys:
                    continue
                summary = self.library.summary(key)
                if summary is None:
                    continue
                try:
                    stone = bool(self.library.load(key).provenance.get("stepping_stone", False))
                except KeyError:
                    stone = False
                vertices.append(
                    OvermindVertex(
                        key=key,
                        label=overmind_vertex_label(key, stepping_stone=stone, retired=bool(summary.get("retired", False)), route_evicted=True),
                        retired=True,
                        embedding_rank=len(rank) + offset,
                        stepping_stone=stone,
                    )
                )
            view = OvermindView(
                vertices=vertices,
                input_signatures=list(self.net.input_adapter_widths),
                output_signatures=list(self.net.output_head_widths),
                d_model=self.net.d_model,
                top_k=self.net.top_k,
                max_steps=self.net.max_steps,
                pathways=self._pathways(ordered_names),
                traffic_observed=bool(self.step_usage_totals or self.transition_totals),
                solution_paths=solution_paths,
            )
            # The view is a full snapshot; only the matplotlib draw rides the shared render thread.
            submit_render(render_overmind, self.image_dir / "overmind.png", view, library=self.library, max_inline_depth=self.max_inline_depth)
            self._rendered_signature = signature
        except Exception as error:  # a render must never break a run
            logger.debug("overmind render skipped: %s", error)

    def record_task(self, row: dict[str, Any]) -> None:
        self.train_history.append(row)
        del self.train_history[:-_TRAIN_HISTORY_CAP]

    # persistence

    def _meta(self) -> dict[str, Any]:
        vertex_keys = [self.net._vertices[name].original_key for name in self.net._vertex_order]
        known = set(self.net._vertex_order)
        return {
            "format_version": ROUTER_FORMAT_VERSION,
            "d_model": self.net.d_model,
            "top_k": self.net.top_k,
            "max_steps": self.net.max_steps,
            "adapter_rank": self.adapter_rank,
            "halting": self.net.halting,
            "edge_bias": self.net.edge_bias,
            "version": self.version,
            "vertex_keys": vertex_keys,
            "sanitized_key_map": {sanitize_key(key): key for key in vertex_keys},
            "input_adapter_keys": [{"key": key, "width": width} for key, width in self.net.input_adapter_widths.items()],
            "output_head_keys": [{"key": key, "width": width} for key, width in self.net.output_head_widths.items()],
            "train_history": self.train_history,
            # Lifetime routing traffic, pruned to current vertices (a GC'd vertex takes its traffic with it).
            "usage_totals": {name: value for name, value in self.usage_totals.items() if name in known},
            "transition_totals": {source: {target: value for target, value in row.items() if target in known} for source, row in self.transition_totals.items() if source in known},
            "step_usage_totals": {name: values for name, values in self.step_usage_totals.items() if name in known},
            "route_epoch": self.route_epoch,
            "route_life": {name: value for name, value in self.route_life.items() if name in known},
            "evicted": self.evicted,
        }

    def save(self) -> None:
        """Persist format v2: a small complete gate core plus independently replaceable shards."""

        if self.persist_dir is None:
            return
        self.version += 1
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        shard_root = self.persist_dir / "shards"
        for kind in ("vertices", "inputs", "outputs"):
            (shard_root / kind).mkdir(parents=True, exist_ok=True)

        state = self.net.state_dict()
        large_prefixes = ("vertex_in_adapters.", "vertex_out_adapters.", "input_adapters.", "output_heads.")
        core = {name: tensor for name, tensor in state.items() if not name.startswith(large_prefixes)}
        state_tmp = self.persist_dir / "router_state.pt.tmp"
        torch.save(core, state_tmp)
        os.replace(state_tmp, self.persist_dir / "router_state.pt")

        for key in self.net.vertex_in_adapters:
            temporary = shard_root / "vertices" / f".{key}.pt.tmp"
            torch.save({"input": self.net.vertex_in_adapters[key].state_dict(), "output": self.net.vertex_out_adapters[key].state_dict()}, temporary)
            os.replace(temporary, shard_root / "vertices" / f"{key}.pt")
        for key, module in self.net.input_adapters.items():
            temporary = shard_root / "inputs" / f".{key}.pt.tmp"
            torch.save(module.state_dict(), temporary)
            os.replace(temporary, shard_root / "inputs" / f"{key}.pt")
        for key, module in self.net.output_heads.items():
            temporary = shard_root / "outputs" / f".{key}.pt.tmp"
            torch.save(module.state_dict(), temporary)
            os.replace(temporary, shard_root / "outputs" / f"{key}.pt")
        meta_tmp = self.persist_dir / "router_meta.json.tmp"
        meta_tmp.write_text(json.dumps(self._meta(), indent=2))
        os.replace(meta_tmp, self.persist_dir / "router_meta.json")

    def evict_shards(self) -> None:
        """Drop wide task/expert state after a durable boundary, never during an optimizer step."""

        if not self.lazy_residency or self.persist_dir is None:
            return
        for key in list(self.net.vertex_in_adapters):
            del self.net.vertex_in_adapters[key]
            del self.net.vertex_out_adapters[key]
        for key in list(self.net.input_adapters):
            del self.net.input_adapters[key]
        for key in list(self.net.output_heads):
            del self.net.output_heads[key]
        for vertex in self.net._vertices.values():
            vertex.module = None

    def checkpoint_and_evict(self) -> None:
        """Persist resident shards/core, then evict at the between-task optimizer boundary."""

        self.save()
        self.evict_shards()

    def _load_expert(self, key: str) -> None:
        vertex = self.net._vertices[key]
        entry = self.library.load(vertex.original_key)
        # Reconstructing frozen weights must not move a task's training random stream.
        with torch.random.fork_rng(devices=[]):
            loaded = build_vertex(entry, self.library, max_inline_depth=self.max_inline_depth)
        if loaded is None or (loaded.in_width, loaded.out_width) != (vertex.in_width, vertex.out_width):
            raise KeyError(f"library expert {vertex.original_key!r} no longer matches its router descriptor")
        vertex.module = loaded.module

    def _load_shard(self, kind: str, key: str) -> None:
        """
        Rehydrate saved weights without consuming random initialization draws.
        """
        folder = {"vertex": "vertices", "input": "inputs", "output": "outputs"}.get(kind, kind)
        path = self.persist_dir / "shards" / folder / f"{key}.pt" if self.persist_dir is not None else None
        if path is not None and path.is_file():
            with torch.random.fork_rng(devices=[]):
                self._materialize_shard(kind, key)
        else:
            self._materialize_shard(kind, key)

    def _materialize_shard(self, kind: str, key: str) -> None:
        if kind == "vertex":
            vertex = self.net._vertices[key]
            input_adapter = _bottleneck_linear(self.net.d_model, vertex.in_width, self.net.adapter_rank)
            output_adapter = _bottleneck_linear(vertex.out_width, self.net.d_model, self.net.adapter_rank)
            path = self.persist_dir / "shards" / "vertices" / f"{key}.pt" if self.persist_dir is not None else None
            if path is not None and path.is_file():
                payload = torch.load(path, weights_only=True)
                input_adapter.load_state_dict(payload["input"], strict=True)
                output_adapter.load_state_dict(payload["output"], strict=True)
            self.net.vertex_in_adapters[key] = input_adapter
            self.net.vertex_out_adapters[key] = output_adapter
            self._load_expert(key)
            return
        if kind == "input":
            module = _bottleneck_linear(self.net.input_adapter_widths[key], self.net.d_model, self.net.adapter_rank)
            path = self.persist_dir / "shards" / "inputs" / f"{key}.pt" if self.persist_dir is not None else None
            if path is not None and path.is_file():
                module.load_state_dict(torch.load(path, weights_only=True), strict=True)
            self.net.input_adapters[key] = module
            return
        if kind == "output":
            module = nn.Linear(self.net.d_model, self.net.output_head_widths[key])
            path = self.persist_dir / "shards" / "outputs" / f"{key}.pt" if self.persist_dir is not None else None
            if path is not None and path.is_file():
                module.load_state_dict(torch.load(path, weights_only=True), strict=True)
            self.net.output_heads[key] = module
            return
        raise KeyError(f"unknown router shard kind {kind!r}")

    def _load(self, directory: Path, *, sync: bool = True) -> None:
        meta = json.loads((directory / "router_meta.json").read_text())
        expected = {
            "d_model": self.net.d_model,
            "top_k": self.net.top_k,
            "max_steps": self.net.max_steps,
            "adapter_rank": self.adapter_rank,
            "halting": self.net.halting,
            "edge_bias": self.net.edge_bias,
        }
        format_version = int(meta.get("format_version", 0))
        if format_version == 1:
            raise ValueError(f"router state at {directory} uses format v1; migrate a copy with `uv run router_migrate --library <source> --output <copy>`")
        mismatched = [name for name, value in expected.items() if int(meta.get(name, -1)) != int(value)]
        if format_version != ROUTER_FORMAT_VERSION or mismatched:
            message = f"router state at {directory} does not match config (format/{','.join(mismatched) or 'version'})"
            if self.persist_strict:
                raise ValueError(message)
            stale = directory.parent / f"router_stale_{int(time.time())}"
            logger.warning("%s; starting fresh (old state moved to %s)", message, stale)
            os.replace(directory, stale)
            return
        # Rebuild the skeleton exactly as saved (rows in order, lazy surfaces recreated), THEN load.
        # TOLERANT of vanished vertices: a garbage-collected entry (tombstone physically deleted)
        # simply drops out, taking its state rows and traffic with it; the next save() persists the
        # pruned skeleton. Everything that DID survive still loads strict.
        dropped: set[str] = set()
        for key in meta["vertex_keys"]:
            sanitized = sanitize_key(key)
            try:
                entry = self.library.load(key)  # tombstoned entries still load unless GC removed them
            except KeyError:
                logger.warning("persisted router vertex %s no longer exists (garbage-collected); dropping its rows", key)
                dropped.add(sanitized)
                continue
            vertex = build_vertex(entry, self.library, max_inline_depth=self.max_inline_depth)
            if vertex is None:
                logger.warning("persisted router vertex %s no longer decodes; dropping its rows", key)
                dropped.add(sanitized)
                continue
            self.net.register_vertex(vertex, lazy=self.lazy_residency)
        for item in meta["input_adapter_keys"]:
            self.net.input_adapter_widths[item["key"]] = int(item["width"])
        for item in meta["output_head_keys"]:
            self.net.output_head_widths[item["key"]] = int(item["width"])
            self.net.output_signature_embeddings[item["key"]] = nn.Parameter(torch.zeros(self.net.d_model))
        state = torch.load(directory / "router_state.pt", weights_only=True)
        if dropped:
            vertex_dicts = ("vertex_embeddings", "vertex_in_adapters", "vertex_out_adapters", "vertex_edge_out", "vertex_edge_in")
            state = {name: tensor for name, tensor in state.items() if not (name.split(".")[0] in vertex_dicts and len(name.split(".")) > 1 and name.split(".")[1] in dropped)}
        incompatible = self.net.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(f"unexpected router core keys: {incompatible.unexpected_keys}")
        if not self.lazy_residency:
            for name in self.net._vertex_order:
                self._load_shard("vertex", name)
            for key in self.net.input_adapter_widths:
                self._load_shard("input", key)
            for key in self.net.output_head_widths:
                self._load_shard("output", key)
        self.version = int(meta.get("version", 0))
        self.train_history = list(meta.get("train_history", []))
        known = set(self.net._vertex_order)
        self.usage_totals = {name: float(value) for name, value in (meta.get("usage_totals") or {}).items() if name in known}
        self.transition_totals = {
            source: {target: float(value) for target, value in row.items() if target in known} for source, row in (meta.get("transition_totals") or {}).items() if source in known
        }
        # Optional key so pre-ledger meta files load clean; no format bump (a bump stales every router dir).
        self.step_usage_totals = {name: [float(value) for value in values] for name, values in (meta.get("step_usage_totals") or {}).items() if name in known}
        self.route_epoch = int(meta.get("route_epoch", 0))
        self.route_life = {name: int(value) for name, value in (meta.get("route_life") or {}).items() if name in known}
        for name in known:
            self.route_life.setdefault(name, self.route_patience_tasks)
        self.evicted = {str(key): {str(name): int(value) for name, value in record.items()} for key, record in (meta.get("evicted") or {}).items()}
        if sync:
            self.sync()  # append admissions and revive entries with newer external-use evidence


@dataclass
class RoutedStrategy:
    """The "routed" EVOLVE_STRATEGY: zero-shot first (the router's library-hit analogue), then a
    bounded gradient fit of adapters/gate/heads on the support set. Experts never train."""

    library_dir: str
    d_model: int = 64
    top_k: int = 2
    max_steps: int = 4
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH
    train_steps: int = 200
    lr: float = 0.003
    weight_decay: float = 0.0001
    adapter_rank: int = 0
    load_balance_weight: float = 0.01
    zero_shot_accept: bool = True
    generation_cost: int = 10
    # The DSL contract: a win only counts when its pathway distills into a verified composition
    # (see the module docstring). usage_floor is the mean gate weight an expert needs at some step
    # to make the pathway; max_nodes caps the distilled composition's size.
    distill: bool = True
    distill_usage_floor: float = 0.1
    distill_max_nodes: int = 6
    replay_tasks: int = 8
    replay_every: int = 4
    include_compositions: bool = True
    exclude_temporal: bool = True
    persist: bool = True
    persist_strict: bool = False
    expert_ablation: str = "none"
    halting: bool = False
    ponder_epsilon: float = 0.01
    ponder_cost: float = 0.001
    edge_bias: bool = False
    lazy_residency: bool = True
    lifecycle_enabled: bool = False
    route_patience_tasks: int = 24
    route_activity_floor: float = 0.01
    route_traffic_decay: float = 0.95
    render: bool = True
    name: str = "routed"
    service: RouterService | None = None
    _replay: list[tuple[Any, str, str, torch.Tensor]] = field(default_factory=list)
    _last_distill_resource_metrics: dict[str, float] = field(default_factory=dict)

    def _service(self, library: ModuleLibrary, *, sync_on_load: bool = True) -> RouterService:
        if self.service is None:
            self.service = RouterService(
                library,
                d_model=self.d_model,
                top_k=self.top_k,
                max_steps=self.max_steps,
                max_inline_depth=self.max_inline_depth,
                adapter_rank=self.adapter_rank,
                expert_ablation=self.expert_ablation,
                halting=self.halting,
                ponder_epsilon=self.ponder_epsilon,
                ponder_cost=self.ponder_cost,
                edge_bias=self.edge_bias,
                persist_dir=(Path(self.library_dir) / "router") if self.persist else None,
                persist_strict=self.persist_strict,
                # The runtime may supply an isolated library despite a default config path.
                image_dir=(library.root / "images") if self.render else None,
                lazy_residency=self.lazy_residency,
                lifecycle_enabled=self.lifecycle_enabled,
                route_patience_tasks=self.route_patience_tasks,
                route_activity_floor=self.route_activity_floor,
                route_traffic_decay=self.route_traffic_decay,
                sync_on_load=sync_on_load,
            )
        return self.service

    @staticmethod
    def _metrics_view(metrics: dict[str, float]) -> AssessedComposition:
        # StrategyRuntime reads the common ``metrics`` attribute from this lightweight view.
        return AssessedComposition(comp=CompositionGenome(), metrics=metrics, fitness=metrics.get("support_accuracy", 0.0), net=None)

    @staticmethod
    def _report_candidate(
        service: RouterService,
        view: RoutedTaskView,
        *,
        metric: float,
        zero_shot: bool,
        steps_used: int,
        metrics: dict[str, float],
    ) -> RoutedSolution:
        digest = hashlib.sha256()
        digest.update(str(service.version).encode())
        digest.update(view.support_input.detach().cpu().contiguous().numpy().tobytes())
        digest.update(json.dumps([view.input_key, view.head_key, view.net._vertex_order, sorted(view.net._retired)]).encode())
        for name, tensor in sorted(view.net.state_dict().items()):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return RoutedSolution(
            router_version=service.version,
            input_key=view.input_key,
            head_key=view.head_key,
            zero_shot=zero_shot,
            zero_shot_metric=float(metrics.get("routed_zero_shot_metric", metric if zero_shot else 0.0)),
            trained_metric=float(metric),
            steps_used=steps_used,
            expert_usage=dict(view.net.last_gate_stats),
            snapshot=frozen_router(view.net),
            identity=f"router:{digest.hexdigest()[:20]}",
        )

    def evaluate_report(self, candidate: RoutedSolution, task: Task, spec: CompTaskSpec, library: ModuleLibrary) -> dict[str, float]:
        """Evaluate one frozen-by-checkpoint routed state on the full task without training."""

        from versal.evaluation import evaluate

        net = candidate.snapshot if candidate.snapshot is not None else self._service(library).net
        support_input, _descriptor = spec.encoded.support_input
        view = RoutedTaskView(net, input_key=candidate.input_key, head_key=candidate.head_key, support_input=support_input)
        with torch.no_grad():
            return dict(evaluate(view, spec.encoded, spec.encoder))

    def __call__(
        self,
        task: Task,
        spec: CompTaskSpec,
        runtime: Any,
        *,
        budget: int,
        seed_comps: list | None = None,
        seed_entries: list | None = None,
    ) -> Any:
        from versal.evaluation import evaluate
        from versal.strategy import StrategyResult

        service = self._service(runtime.library)
        service.sync(include_compositions=self.include_compositions, exclude_temporal=self.exclude_temporal)
        net = service.net
        if self.distill and not any(name not in net._retired for name in net._vertex_order):
            # Nothing to route over: a "solve" here would be pure adapter memorization that leaves
            # no trace in the DSL. Fall straight through to the evolutionary strategies, which is
            # what populates the vertex set in the first place.
            return StrategyResult(
                strategy=self.name,
                metric=0.0,
                generations_used=0,
                champion_metrics={"routed_no_experts": 1.0},
                strategy_metrics=dict(service.last_lifecycle_metrics),
            )
        io = task_io(task)
        input_key = net.ensure_input_adapter(io["inputs"][0]["signature"], io["inputs"][0]["width"])
        head_key = net.ensure_output_head(io["output"]["signature"], io["output"]["width"])
        support_input, _descriptor = spec.encoded.support_input
        view = RoutedTaskView(net, input_key=input_key, head_key=head_key, support_input=support_input)

        zero_shot_metrics = evaluate(view, spec.encoded, spec.encoder)
        zero_shot_metric = runtime.metric_of(self._metrics_view(zero_shot_metrics))
        if self.zero_shot_accept and runtime.accepted(self._metrics_view(zero_shot_metrics)) and not runtime.should_shutdown():
            service.record_traffic()  # once per task, from its final evaluation's gate decisions
            return self._resolve_win(task, spec, runtime, service, view, zero_shot_metrics, zero_shot_metric, zero_shot=True, steps_used=0, generations_used=0)

        allocated_generations = max(0, min(int(budget), max(0, self.generation_cost)))
        step_cap = self._step_cap(allocated_generations)
        steps_used = self._train(view, spec, runtime, step_cap=step_cap) if step_cap > 0 else 0
        metrics = evaluate(view, spec.encoded, spec.encoder) if steps_used > 0 else dict(zero_shot_metrics)
        metric = runtime.metric_of(self._metrics_view(metrics))
        service.record_traffic()  # once per task, from its final evaluation's gate decisions
        metrics["routed_zero_shot_metric"] = zero_shot_metric
        self._remember_for_replay(spec, input_key, head_key, support_input)
        accepted = runtime.accepted(self._metrics_view(metrics))
        generations_used = self._generations_for_steps(steps_used, allocated_generations)
        if accepted and not runtime.should_shutdown():
            return self._resolve_win(task, spec, runtime, service, view, metrics, metric, zero_shot=False, steps_used=steps_used, generations_used=generations_used)
        return self._result(task, service, view, metrics, metric, zero_shot=False, steps_used=steps_used, generations_used=generations_used, runtime=runtime)

    def _step_cap(self, allocated_generations: int) -> int:
        if allocated_generations <= 0 or self.train_steps <= 0 or self.generation_cost <= 0:
            return 0
        return min(self.train_steps, math.ceil(self.train_steps * allocated_generations / self.generation_cost))

    def _generations_for_steps(self, steps_used: int, allocated_generations: int) -> int:
        if steps_used <= 0 or self.train_steps <= 0 or self.generation_cost <= 0:
            return 0
        return min(allocated_generations, math.ceil(steps_used * self.generation_cost / self.train_steps))

    def _train(self, view: RoutedTaskView, spec: CompTaskSpec, runtime: Any, *, step_cap: int) -> int:
        from versal.evaluation import evaluate, support_loss

        trainable = [parameter for parameter in view.net.parameters() if parameter.requires_grad]
        if not trainable:
            return 0
        optimizer = torch.optim.Adam(trainable, lr=self.lr, weight_decay=self.weight_decay)
        milestone = max(1, step_cap // 4)
        steps_run = 0
        for step in range(step_cap):
            if runtime.should_stop():
                break
            optimizer.zero_grad()
            loss = support_loss(view, spec.encoded) + self.load_balance_weight * view.net.last_aux_loss
            if not torch.isfinite(loss):
                break  # the `gradient` op's non-finite bail: keep the last finite state
            self._sync_optimizer_parameters(optimizer, view.net)
            loss.backward()
            optimizer.step()
            steps_run = step + 1
            if self._replay and step % self.replay_every == self.replay_every - 1:
                self._replay_step(optimizer)
            if runtime.on_generation is not None and steps_run % milestone == 0:
                metrics = evaluate(view, spec.encoded, spec.encoder)
                holder = self._metrics_view(metrics)
                runtime.on_generation(self.name, steps_run // milestone, holder, float(-loss.detach()))
        return steps_run

    def _replay_step(self, optimizer: torch.optim.Optimizer, *, prepare_optimizer: Any = None) -> int:
        from versal.evaluation import support_loss

        encoded, input_key, head_key, support_input = self._replay[int(torch.randint(len(self._replay), (1,)))]
        net = self.service.net if self.service is not None else None
        if net is None:
            return 0
        replay_view = RoutedTaskView(net, input_key=input_key, head_key=head_key, support_input=support_input)
        optimizer.zero_grad()
        loss = support_loss(replay_view, encoded)
        if torch.isfinite(loss):
            if prepare_optimizer is not None:
                prepare_optimizer()
            self._sync_optimizer_parameters(optimizer, net)
            loss.backward()
            optimizer.step()
            return 1
        return 0

    @staticmethod
    def _sync_optimizer_parameters(optimizer: torch.optim.Optimizer, net: RoutedNet) -> None:
        """Add parameters materialized by the just-finished lazy forward before its backward."""

        known = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
        activated = [parameter for parameter in net.parameters() if parameter.requires_grad and id(parameter) not in known]
        if activated:
            optimizer.add_param_group({"params": activated})

    def _remember_for_replay(self, spec: CompTaskSpec, input_key: str, head_key: str, support_input: torch.Tensor) -> None:
        if self.replay_tasks <= 0:
            return
        self._replay.append((spec.encoded, input_key, head_key, support_input))
        del self._replay[: -self.replay_tasks]

    # distillation: the DSL contract

    def _resolve_win(
        self,
        task: Task,
        spec: CompTaskSpec,
        runtime: Any,
        service: RouterService,
        view: RoutedTaskView,
        metrics: dict[str, float],
        metric: float,
        *,
        zero_shot: bool,
        steps_used: int,
        generations_used: int,
    ) -> Any:
        """A router-space win becomes a real win only if its pathway survives as a composition."""
        from versal.strategy import StrategyResult, comp_size_metrics

        report_candidate = self._report_candidate(service, view, metric=metric, zero_shot=zero_shot, steps_used=steps_used, metrics=metrics)

        if not self.distill:
            return self._result(task, service, view, metrics, metric, zero_shot=zero_shot, steps_used=steps_used, generations_used=generations_used, runtime=runtime)

        pathway = self._dominant_pathway(view)
        self._last_distill_resource_metrics = {}
        assessed = self._verify_distilled(pathway, spec, runtime) if pathway else None
        distilled_metric = runtime.metric_of(assessed) if assessed is not None else 0.0
        if assessed is not None and runtime.accepted(assessed):
            fingerprint = structural_fingerprint(COMPOSITION, comp_to_dict(assessed.comp))
            task_embed = view.net.task_embedding(view.support_input, view.input_key, view.head_key)
            service.note_pending_embedding(fingerprint, task_embed)
            stamped = dict(assessed.metrics)
            stamped.update(self._last_distill_resource_metrics)
            stamped["routed_metric"] = float(metric)
            stamped["routed_zero_shot_metric"] = float(metrics.get("routed_zero_shot_metric", metric if zero_shot else 0.0))
            stamped["routed_steps_used"] = float(steps_used)
            if zero_shot:
                stamped["routed_zero_shot"] = 1.0
            service.record_task(
                {"task": task.meta.name, "rung": task.meta.rung, "zero_shot": zero_shot, "metric": float(metric), "distilled_metric": float(distilled_metric), "kept": True}
            )
            service.checkpoint_and_evict()
            return StrategyResult(
                strategy=self.name,
                metric=float(distilled_metric),
                generations_used=generations_used,
                champion_comp=assessed,
                report_candidate_routed=report_candidate,
                report_candidate_metrics=dict(metrics),
                champion_metrics=stamped,
                size_metrics=comp_size_metrics(assessed.comp),
                resource_metrics=dict(self._last_distill_resource_metrics),
                strategy_metrics={
                    **service.last_lifecycle_metrics,
                    "router_score": float(metric),
                    "distilled_score": float(distilled_metric),
                    "distillation_gap": float(metric - distilled_metric),
                    "handoff_count": 0.0,
                },
                representation="routed",
            )

        # Adapter bypass or a pathway below the solve bar: what the system can KEEP is the metric
        # that counts, so this reports as a miss and the ladder escalates. If assembly succeeded,
        # retain that real below-bar composition for loser ranking and the wall ledger; never expose
        # the router adapter's winning support metrics as if they belonged to the distilled payload.
        stamped = dict(assessed.metrics) if assessed is not None else {}
        stamped.update(self._last_distill_resource_metrics)
        stamped["routed_undistillable"] = 1.0
        stamped["routed_metric"] = float(metric)
        stamped["routed_distilled_metric"] = float(distilled_metric)
        stamped["routed_zero_shot_metric"] = float(metrics.get("routed_zero_shot_metric", metric if zero_shot else 0.0))
        stamped["routed_steps_used"] = float(steps_used)
        service.record_task(
            {"task": task.meta.name, "rung": task.meta.rung, "zero_shot": zero_shot, "metric": float(metric), "distilled_metric": float(distilled_metric), "kept": False}
        )
        service.checkpoint_and_evict()
        logger.debug("routed win on %s did not distill (router %.3f, distilled %.3f); escalating", task.meta.name, metric, distilled_metric)
        return StrategyResult(
            strategy=self.name,
            metric=float(distilled_metric),
            generations_used=generations_used,
            champion_comp=assessed,
            report_candidate_routed=report_candidate,
            report_candidate_metrics=dict(metrics),
            champion_metrics=stamped,
            size_metrics=comp_size_metrics(assessed.comp) if assessed is not None else {},
            resource_metrics=dict(self._last_distill_resource_metrics),
            strategy_metrics={
                **service.last_lifecycle_metrics,
                "router_score": float(metric),
                "distilled_score": float(distilled_metric),
                "distillation_gap": float(metric - distilled_metric),
                "handoff_count": 0.0,
            },
            representation="routed",
        )

    def _dominant_pathway(self, view: RoutedTaskView) -> list[list[str]]:
        """Per routing step, the ORIGINAL library keys whose mean gate weight over the support batch
        clears the usage floor, capped at distill_max_nodes across all steps."""
        net = view.net
        with torch.no_grad():
            view.forward(view.support_input)  # populates last_selections / last_probs per step
        live_names = [name for name in net._vertex_order if name not in net._retired]
        pathway: list[list[str]] = []
        total = 0
        for selections, probs in zip(net.last_selections, net.last_probs):
            step_weight = torch.zeros(len(live_names)).scatter_add_(0, selections.reshape(-1), probs.reshape(-1).to(torch.float32)) / selections.shape[0]
            ranked = sorted(((float(weight), name) for name, weight in zip(live_names, step_weight.tolist())), reverse=True)
            step_keys = []
            for weight, name in ranked:
                if weight < self.distill_usage_floor or total >= self.distill_max_nodes:
                    break
                step_keys.append(net._vertices[name].original_key)
                total += 1
            if step_keys:
                pathway.append(step_keys)
        return pathway

    def _verify_distilled(self, pathway: list[list[str]], spec: CompTaskSpec, runtime: Any) -> AssessedComposition | None:
        """Build the pathway as a CompositionGenome (INPUT -> step layers -> OUTPUT, dense between
        consecutive layers, a repeated expert unrolled into separate nodes) and glue-fit it through
        the ordinary assess_composition rail. The returned assessment is the admittable artifact."""
        net = self._service(runtime.library).net
        widths = {vertex.original_key: (vertex.in_width, vertex.out_width) for vertex in net._vertices.values()}
        loop = runtime.loop
        previous_widths = [width for _signature, width in spec.input_specs]
        glue_values = spec.output_width + sum(
            glue_value_count(width, spec.output_width, glue_rank=loop.glue_rank, glue_rank_threshold=loop.glue_rank_threshold) for width in previous_widths
        )
        for step_keys in pathway:
            layer_widths: list[int] = []
            for key in step_keys:
                in_width, out_width = widths[key]
                glue_values += sum(
                    glue_value_count(source_width, in_width, glue_rank=loop.glue_rank, glue_rank_threshold=loop.glue_rank_threshold) for source_width in previous_widths
                )
                layer_widths.append(out_width)
            previous_widths = layer_widths
        glue_values += sum(glue_value_count(width, spec.output_width, glue_rank=loop.glue_rank, glue_rank_threshold=loop.glue_rank_threshold) for width in previous_widths)
        estimate = loop.assess_glue_resources(
            glue_values,
            stage="routed_distillation",
            population_multiplicity=1,
            concurrent_trainers=1,
            device="cpu",
        )
        self._last_distill_resource_metrics = estimate.metrics("routed_distill_resource")
        if not estimate.accepted:
            logger.warning(
                "routed distillation declined before allocation: candidate needs %s glue values (%s host, %s device; limit %s)",
                f"{glue_values:,}",
                format_bytes(estimate.host_required_bytes),
                format_bytes(estimate.device_required_bytes),
                f"{estimate.limit_values:,}",
            )
            self._last_distill_resource_metrics["routed_resource_declined"] = 1.0
            return None

        tracker = runtime.state.comp_innovations
        rng = runtime.state.rng
        comp = minimal_composition(
            spec.input_specs,
            spec.output_ref,
            spec.output_width,
            tracker,
            rng,
            glue_scale=loop.glue_scale,
            glue_rank=loop.glue_rank,
            glue_rank_threshold=loop.glue_rank_threshold,
            glue_storage=loop.glue_storage,
        )
        previous = [node_id for node_id in comp.input_ids if comp.nodes[node_id].ref != BIAS_REF]
        output_id = comp.output_ids[0]
        for step_keys in pathway:
            layer: list[int] = []
            for key in step_keys:
                in_width, out_width = widths[key]
                node_id = tracker.new_node_id()
                comp.nodes[node_id] = CompNodeGene(node_id, CompNodeKind.MODULE, f"library:{key}", in_width, out_width)
                for source in previous:
                    glue, rank = _glue_for(
                        comp.nodes[source].out_width,
                        in_width,
                        rng,
                        glue_rank=loop.glue_rank,
                        glue_rank_threshold=loop.glue_rank_threshold,
                        glue_scale=loop.glue_scale,
                        glue_storage=loop.glue_storage,
                    )
                    comp.edges.append(CompEdgeGene(source, node_id, True, tracker.innovation(source, node_id), glue, rank))
                layer.append(node_id)
            previous = layer
        for source in previous:
            glue, rank = _glue_for(
                comp.nodes[source].out_width,
                spec.output_width,
                rng,
                glue_rank=loop.glue_rank,
                glue_rank_threshold=loop.glue_rank_threshold,
                glue_scale=loop.glue_scale,
                glue_storage=loop.glue_storage,
            )
            comp.edges.append(CompEdgeGene(source, output_id, True, tracker.innovation(source, output_id), glue, rank))
        assessed = loop.assess_composition(comp, spec, runtime.state, train=True)
        return assessed if assessed.net is not None else None  # assembly failure floors with net=None

    def _result(
        self,
        task: Task,
        service: RouterService,
        view: RoutedTaskView,
        metrics: dict[str, float],
        metric: float,
        *,
        zero_shot: bool,
        steps_used: int,
        generations_used: int,
        runtime: Any,
    ) -> Any:
        from versal.strategy import StrategyResult

        solution = self._report_candidate(service, view, metric=metric, zero_shot=zero_shot, steps_used=steps_used, metrics=metrics)
        accepted = runtime.accepted(self._metrics_view(metrics))
        service.record_task(
            {
                "task": task.meta.name,
                "rung": task.meta.rung,
                "zero_shot": zero_shot,
                "zero_shot_metric": solution.zero_shot_metric,
                "metric": float(metric),
                "steps": steps_used,
                "kept": accepted,
            }
        )
        service.checkpoint_and_evict()
        stamped = dict(metrics)
        stamped["routed_steps_used"] = float(steps_used)
        return StrategyResult(
            strategy=self.name,
            metric=float(metric),
            generations_used=generations_used,
            champion_routed=solution if (accepted or not self.distill) else None,
            report_candidate_routed=solution,
            report_candidate_metrics=dict(metrics),
            champion_metrics=stamped,
            strategy_metrics={**service.last_lifecycle_metrics, "router_score": float(metric), "handoff_count": 0.0},
            representation="routed",
        )


def build_routed_strategy(config: dict[str, Any]) -> RoutedStrategy:
    table = config.get("orchestrator", {}).get("routed", {}) or {}
    lifecycle = table.get("lifecycle", {}) or {}
    return RoutedStrategy(
        library_dir=str(config.get("orchestrator", {}).get("library_dir", "library")),
        d_model=int(table.get("d_model", 64)),
        top_k=int(table.get("top_k", 2)),
        max_steps=int(table.get("max_steps", 4)),
        max_inline_depth=configured_max_inline_depth(config),
        train_steps=int(table.get("train_steps", 200)),
        lr=float(table.get("lr", 0.003)),
        weight_decay=float(table.get("weight_decay", 0.0001)),
        adapter_rank=int(table.get("adapter_rank", 0)),
        load_balance_weight=float(table.get("load_balance_weight", 0.01)),
        zero_shot_accept=bool(table.get("zero_shot_accept", True)),
        generation_cost=int(table.get("generation_cost", 10)),
        distill=bool(table.get("distill", True)),
        distill_usage_floor=float(table.get("distill_usage_floor", 0.1)),
        distill_max_nodes=int(table.get("distill_max_nodes", 6)),
        replay_tasks=int(table.get("replay_tasks", 8)),
        replay_every=int(table.get("replay_every", 4)),
        include_compositions=bool(table.get("include_compositions", True)),
        exclude_temporal=bool(table.get("exclude_temporal", True)),
        persist=bool(table.get("persist", True)),
        persist_strict=bool(table.get("persist_strict", False)),
        expert_ablation=str(table.get("expert_ablation", "none")),
        halting=bool(table.get("halting", False)),
        ponder_epsilon=float(table.get("ponder_epsilon", 0.01)),
        ponder_cost=float(table.get("ponder_cost", 0.001)),
        edge_bias=bool(table.get("edge_bias", False)),
        lazy_residency=bool(table.get("lazy_residency", True)),
        lifecycle_enabled=bool(lifecycle.get("enabled", False)),
        route_patience_tasks=max(1, int(lifecycle.get("route_patience_tasks", 24))),
        route_activity_floor=max(0.0, float(lifecycle.get("activity_floor", 0.01))),
        route_traffic_decay=min(1.0, max(0.0, float(lifecycle.get("traffic_decay", 0.95)))),
        render=bool(table.get("render", True)),
    )
