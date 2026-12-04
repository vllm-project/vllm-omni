# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Learn an uneven head split from native denoising layers and agree once per layout."""

import math
import statistics
import time
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import cast
from weakref import WeakSet

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from vllm_omni.diffusion.cuda_graph import kwargs_signature

from ..ulysses_ce_overlap import CEOverlapUlysses, PreparationError, prepare_local
from .head_candidates import candidates, eligible


def canonical_strides(value):
    strides = list(value.stride())
    # Batch-one attention never addresses another batch. Prefix-cache clone()
    # can preserve this unused pitch whereas graph input clones canonicalize it.
    # Keep all sequence/head strides, including fused V's threefold row pitch.
    if len(value.shape) == 4 and value.shape[0] == 1:
        strides[0] = 0
    return tuple(strides)


def tensor_spec(value):
    return tuple(value.shape), canonical_strides(value), str(value.dtype), value.device.type


def layout_family(signature):
    """A dense layer group's structure, independent of Q/KV lengths and grid size."""
    world, qkv, joint, placement, grid, scale, borrowed, packing = signature

    def family(spec):
        shape, strides, dtype, device = spec
        return (shape[0], *shape[2:]), strides, dtype, device

    return (
        world,
        tuple(map(family, qkv)),
        tuple(map(family, joint)),
        placement,
        grid is not None,
        scale,
        borrowed,
        packing is not None,
    )


def choose(samples, *, minimum=6, absolute_margin_us=5.0):
    """Use position-paired observations and an explicit noise margin."""
    baseline = samples[0]
    if len(baseline) < minimum:
        return 0
    best, saving = 0, 0.0
    for index, values in enumerate(samples[1:], 1):
        count = min(len(baseline), len(values))
        if count < minimum:
            continue
        differences = [a - b for a, b in zip(baseline[:count], values[:count])]
        gain = statistics.median(differences)
        mad = statistics.median(abs(value - gain) for value in differences)
        # A percentage of the compute-dominated core rejects useful video
        # overlap even when it hides half the communication. Use measured
        # paired noise and a launch-scale absolute floor instead.
        margin = max(absolute_margin_us, 2 * mad)
        if gain > margin and gain > saving and sum(d > 0 for d in differences) >= math.ceil(0.8 * count):
            best, saving = index, gain
    return best


def candidate_index(index, count):
    """Rotate and reverse complete native/candidate cycles across real layers."""
    cycle, position = divmod(index, count)
    position = (position + cycle // 2) % count
    return count - 1 - position if cycle % 2 else position


def sample_choice(index, count, *, reverse=False):
    """Pair each candidate with an adjacent native layer, reversing the order."""
    candidates = count - 1
    cycle, position = divmod(index, 2 * candidates)
    choice = candidate_index(cycle * candidates + position // 2, candidates) + 1
    return 0 if position % 2 == (cycle % 2) ^ reverse else choice


def choose_pairs(samples, *, minimum=6, allowed=None):
    """Compare each partition with its own adjacent native observations."""
    best, saving = 0, 0.0
    for index, (native, candidate) in enumerate(samples, 1):
        if allowed is not None and not allowed[index - 1]:
            continue
        if choose([native, candidate], minimum=minimum):
            gain = statistics.median(a - b for a, b in zip(native, candidate))
            if gain > saving:
                best, saving = index, gain
    return best


def promising_pair(samples, *, minimum=6, allowed=None):
    """Nominate one noisy candidate for a bounded second batch, never commit it."""
    best, saving = 0, 5.0
    for index, (native, candidate) in enumerate(samples, 1):
        if allowed is not None and not allowed[index - 1]:
            continue
        differences = [a - b for a, b in zip(native, candidate)]
        if len(differences) < minimum:
            continue
        gain = statistics.median(differences)
        if gain > saving and sum(value > 0 for value in differences) >= math.ceil(0.8 * len(differences)):
            best, saving = index, gain
    return best


def submission_gains(samples, host_samples, window):
    """Predict a resource bottleneck from one shared real-layer window.

    Only paired complete-core deltas differ between treatments. The surrounding
    work is a common context, never a comparison of different layers' FFNs.
    CPU submission and GPU execution overlap: compare their maximum, not sum.
    This conservative throughput model cannot guarantee end-to-end latency.
    """
    gpu, host, count = window
    values = [*window, *(x for pair in samples + host_samples for row in pair for x in row)]
    if count <= 0 or not all(math.isfinite(x) for x in values):
        return [-math.inf] * len(samples)
    gpu_gains = [statistics.median(a - b for a, b in zip(*pair)) for pair in samples]
    host_costs = [statistics.median(b - a for a, b in zip(*pair)) for pair in host_samples]
    gpu += sum(len(pair[0]) * gain for pair, gain in zip(samples, gpu_gains))
    host -= sum(len(pair[0]) * cost for pair, cost in zip(host_samples, host_costs))
    native = max(gpu, host)
    return [
        (native - max(gpu - count * gain, host + count * cost)) / count for gain, cost in zip(gpu_gains, host_costs)
    ]


# Six complete native/candidate rotations, using only real layer calls.
# Whole rotations stay within a component when its layer count permits it.
# Native lead calls build launch lead; weak evidence retains native attention.
# Three samples force unanimity at the 80% guard and let one cold/contended
# native call dominate the paired MAD. Six admit one outlier without lowering
# the paired-noise or positive-pair guards. No extra forward is executed.
_ROTATIONS = 6
_MAX_LAYOUTS = 16


def candidate_limit(layers):
    # Prefer enough spare native calls for one whole cycle of launch lead.
    # Rare layouts still make progress across their natural later visits.
    return max(1, min(4, layers // (2 * (_ROTATIONS + 1))))


logger = init_logger(__name__)
_OWNERS: WeakSet["HeadPolicy"] = WeakSet()


def clear():
    for policy in list(_OWNERS):
        if policy.layouts:
            torch.accelerator.synchronize()
        policy.layouts.clear()
        policy.pending.clear()
        policy.component_layouts.clear()
        policy.routes.clear()
        policy.discovered.clear()
        policy.visits.clear()
        policy.slots.clear()
        policy.workspace = None
        policy.layer_group = None
        policy.probe_name = None


_PREPARING_GRAPH = ContextVar("ulysses_preparing_graph", default=False)


@contextmanager
def frozen_graph_policy(original_context):
    """Warmup and capture can only consume a previously measured decision."""
    token = _PREPARING_GRAPH.set(True)
    try:
        with original_context():
            yield
    finally:
        _PREPARING_GRAPH.reset(token)


@dataclass
class Trial:
    widths: tuple
    signature: tuple = ()
    alternatives: tuple = ()
    example: tuple = ()
    observations: dict = field(default_factory=dict)
    host_samples: dict = field(default_factory=dict)
    timers: list = field(default_factory=list)
    plan: CEOverlapUlysses | None = None
    plans: tuple = ()
    report: torch.Tensor | None = None
    work: object = None
    commit_at: int | None = None
    seen: int = -1  # Unassigned: leave spare real layers native before sampling.
    selected: bool | None = None
    valid_rotations: int = 0
    retries: int = 0
    confirmation: tuple[list[float], list[float]] | None = None


class HeadPolicy:
    """Owned by one DiT component and shared by its eligible Ulysses layers."""

    def __init__(self, group, sms, sample_group=None):
        _OWNERS.add(self)
        self.group = group
        self.sample_group = sample_group if sample_group is not None else group
        self.sms = sms
        self.layouts = {}
        self.pending = set()
        self.component_layouts = {}
        self.component_key = None
        self.discovery = None
        self.discovered = {}
        self.enabled_for_call = False
        self.generation = 0
        self.routes = {}
        self.visits = {}
        self.slots = {}
        self.sample_window = None
        self.step = 0
        self.request_scoped = True
        self.workspace = None
        self.layer_group = None  # Validated layer names/structure, never a choice or samples.
        self.probe_name = None
        self.active = False

    def begin_request(self):
        """Reuse agreed geometry and completed choices across real requests."""
        self.active = True
        # Growth drains the previous allocation. Retire its cached views
        # together before another component can use them.
        stale = (
            set()
            if self.workspace is None
            else {
                key
                for key, trial in self.layouts.items()
                if any(
                    plan.alloc is not self.workspace.alloc
                    for plan in ((trial.plan,) if trial.plan is not None else trial.plans)
                )
            }
        )
        for key in stale:
            del self.layouts[key]
            self.pending.discard(key)
        for component, keys in tuple(self.component_layouts.items()):
            if any(key in stale for key in keys):
                del self.component_layouts[component]
                self.visits.pop(component, None)
        for key, trial in self.layouts.items():
            if trial.selected is None and trial.commit_at is not None:
                trial.commit_at = 1
        self.routes = {}
        self.discovered.clear()
        self.slots.clear()
        self.discovery = None
        self.probe_name = None
        self.step = 0

    def end_request(self):
        # A rank may have submitted an asynchronous reduction before its peer.
        # Drain complete sample batches on every rank before another request;
        # never leave an unmatched collective behind. Partial batches submit none.
        self.resolve_pending(force=True)
        for trial in self.layouts.values():
            if trial.work is not None:
                trial.work.wait()
                trial.work = None
        self.active = False

    def begin_component(self, module, args, kwargs):
        # Component inputs precede sequence sharding. All SP peers enter a new
        # shape's discovery pass even if a local core is ineligible.
        if not self.active:
            self.enabled_for_call = False
            self.discovery = None
            self.routes = {}
            self.probe_name = None
            return
        self.step += 1
        self.resolve_pending(commit=True)
        # Models may declare output-head selectors that cannot change the
        # attention layout or layer order. Keep all other values, especially
        # packed lengths and mask metadata, in this routing key.
        ignored = getattr(module, "_ulysses_head_layout_ignored_kwargs", ())
        if ignored:
            kwargs = {name: value for name, value in kwargs.items() if name not in ignored}
        self.component_key = kwargs_signature((args, kwargs))
        keys = self.component_layouts.get(self.component_key)
        frozen = _PREPARING_GRAPH.get() or torch.cuda.is_current_stream_capturing()
        if not frozen:
            if keys is None:
                self._make_room()
            else:
                self.component_layouts[self.component_key] = self.component_layouts.pop(self.component_key)
        discover = keys is None and not frozen and len(self.component_layouts) < _MAX_LAYOUTS
        self.discovered.clear()
        self.discovery = [] if discover else None
        self.probe_name = self.layer_group[1][0] if discover and self.layer_group is not None else None
        self.routes = self.visits.get(self.component_key, {})
        self.enabled_for_call = discover or any(
            self.layouts[key].selected or (not frozen and key in self.pending) for key in keys or ()
        )

        self._assign_slots(frozen)

    def _make_room(self):
        """Recycle completed request-scoped layouts using only agreed policy state."""
        # Graph policies retain their existing fixed resource lifetime. Never
        # base an eviction on a rank-local capture result or event readiness.
        if not self.request_scoped:
            return
        if len(self.component_layouts) < _MAX_LAYOUTS and len(self.layouts) < _MAX_LAYOUTS:
            return
        evictable = {
            key for key, trial in self.layouts.items() if key not in self.pending and trial.selected is not None
        }
        referenced = {key for values in self.component_layouts.values() for key in values}
        for key in evictable - referenced:
            del self.layouts[key]
        for component, keys in tuple(self.component_layouts.items()):
            if len(self.component_layouts) < _MAX_LAYOUTS and len(self.layouts) < _MAX_LAYOUTS:
                return
            if not set(keys) <= evictable:
                continue
            del self.component_layouts[component]
            self.visits.pop(component, None)
            referenced = {key for values in self.component_layouts.values() for key in values}
            for key in keys:
                if key not in referenced:
                    del self.layouts[key]

    def _assign_slots(self, frozen=False):
        self.slots = {}
        if self.pending and not frozen:
            # Step numbers restart per request. An ephemeral identity keeps
            # partial trials from timing across two different real forwards.
            self.sample_window = object()
            visits = Counter(id(trial) for trial in self.routes.values())
            lead = {}
            budgets = {}
            for trial in self.routes.values():
                identity = id(trial)
                if trial.selected is not None or identity in budgets:
                    continue
                first_visit = trial.seen < 0
                trial.seen = max(0, trial.seen)
                count = visits[identity]
                remaining = len(trial.timers) - trial.seen
                cycle = len(trial.timers) // _ROTATIONS
                if count > cycle:
                    # Do not spill the last few observations into the next
                    # step's unqueued first layers. Leave spare native calls
                    # before complete rotations, with no added forward.
                    finish = -trial.seen % cycle
                    take = min(remaining, finish + (count - 1 - finish) // cycle * cycle)
                    lead[identity] = count - take
                else:
                    # Rare layouts with fewer layers than one cycle must
                    # continue across actual calls/requests to finish at all.
                    lead[identity] = int(first_visit)
                    take = min(remaining, count - lead[identity])
                budgets[identity] = take
            for name, trial in self.routes.items():
                if lead.get(id(trial), 0):
                    lead[id(trial)] -= 1
                    continue
                if budgets.get(id(trial), 0):
                    index = trial.seen
                    trial.seen += 1
                    budgets[id(trial)] -= 1
                    self.slots[name] = index

    def try_run(self, strategy, layer, q, k, v, md):
        """First visit confirms a learned group; subsequent visits can sample now."""
        result = self._try_run(strategy, layer, q, k, v, md)
        if self.probe_name == strategy.head_layer_name:
            # Every peer visits this agreed layer, even if its actual metadata
            # is ineligible. Do not put the collective behind local eligibility.
            self._probe_group(strategy.head_layer_name)
        return result

    def _probe_group(self, name):
        self.probe_name = None
        assert self.discovery is not None and self.layer_group is not None
        signature = next((key for visit, key in self.discovery if visit == name), None)
        family, names = self.layer_group
        actual_family = layout_family(signature) if signature is not None else None
        if actual_family is not None and actual_family != family:
            # Prefix prefill and cached steps can alternate layout families.
            # Reuse an already agreed homogeneous group of the same layers;
            # geometry and the current proposal still need a fresh peer vote.
            for visits in self.visits.values():
                if tuple(visits) != names:
                    continue
                previous = visits[name]
                if (
                    all(value is previous for value in visits.values())
                    and layout_family(previous.signature) == actual_family
                ):
                    family = actual_family
                    break
        proposal = None
        if signature is not None and actual_family == family:
            trial = self.layouts.get(signature) or self.discovered[signature]
            if trial.selected is not False:
                proposal = signature, trial.widths, trial.alternatives, names
        peers = [None] * dist.get_world_size(self.group)
        dist.all_gather_object(peers, proposal, group=self.group)
        if signature is None or proposal is None or any(peer != proposal for peer in peers):
            return  # Whole-component discovery remains native on every rank.
        trial = self.layouts.setdefault(signature, trial)
        self.routes = self.visits[self.component_key] = {visit: trial for visit in names}
        self.component_layouts[self.component_key] = (signature,)
        self.discovery = None
        self.discovered.clear()
        self._prepare_trial(signature, trial)
        if not self.active:
            return
        self._assign_slots()
        logger.info("Ulysses inline preparation: step=%d layers=%d Q=%s", self.step, len(names), signature[1][0][0])

    def _try_run(self, strategy, layer, q, k, v, md):
        """Return None to execute the normal attention path, including native CE."""
        name = strategy.head_layer_name
        trial = self.routes.get(name)
        if self.discovery is None and (
            trial is None or trial.plan is None or (trial.selected is None and name not in self.slots)
        ):
            return None
        if q.ndim != 4 or q.shape[0] != 1 or not q.is_cuda or q.dtype != torch.bfloat16:
            return None
        world = strategy._sp_group.ulysses_world_size
        if (
            world < 2
            or q.shape[1] == 0
            or q.shape[2] % world
            or q.shape != k.shape
            or q.shape != v.shape
            or any(
                x.dtype != q.dtype
                or x.device != q.device
                or x.stride(3) != 1
                or x.stride(2) != x.shape[3]
                or x.stride(1) < x.shape[2] * x.shape[3]
                for x in (q, k, v)
            )
        ):
            return None
        md = layer._with_kv_cache_dtype(md)
        if not eligible(layer._run_local_attention, md, q.shape[1] * world):
            return None
        joint: tuple = ()
        if md is not None and any(x is not None for x in (md.joint_query, md.joint_key, md.joint_value)):
            joint = md.joint_query, md.joint_key, md.joint_value
            if (
                any(
                    x is None
                    or x.ndim != 4
                    or x.shape[0] != 1
                    or x.shape[2:] != q.shape[2:]
                    or x.dtype != q.dtype
                    or x.device != q.device
                    or x.stride(3) != 1
                    or x.stride(2) != q.shape[3]
                    for x in joint
                )
                or joint[1].shape != joint[2].shape
                or md.joint_strategy not in ("front", "rear")
            ):
                return None
        # Each owner is bound to one device, process group and installed BF16 FA3 backend.
        # A cached signature describes every participating Q/K/V layout, including the prefix KV.
        placement = md.joint_strategy if joint else None
        grid = md.video_layout.latent_grid if md is not None and md.video_layout else None
        packed = md.packed_padding if md is not None else None
        packing = (packed.q_length, packed.kv_length) if packed is not None else None
        if md is not None and md.full_attn_spans is not None:
            packing = ("piecewise", tuple(tuple(tuple(span) for span in row) for row in md.full_attn_spans))
        if self.discovery is not None:
            signature = (
                world,
                tuple(tensor_spec(x) for x in (q, k, v)),
                tuple(tensor_spec(x) for x in joint),
                placement,
                grid,
                layer.softmax_scale,
                layer.borrow_ulysses_output,
                packing,
            )
            trial = self.layouts.get(signature) or self.discovered.get(signature)
            if trial is None and len(self.layouts) + len(self.discovered) < _MAX_LAYOUTS:
                heads = q.shape[2] // world
                # Independent prefix queries keep all heads; only image-query
                # tiles participate in the head-split efficiency estimate.
                choices = candidates(heads, q.shape[1] * world, self.sms)
                if self.layer_group is not None:
                    choices = choices[: candidate_limit(len(self.layer_group[1]))]
                trial = self.discovered[signature] = Trial(
                    choices[0] if choices else (heads,), signature, alternatives=choices[1:]
                )
                if not choices:
                    trial.selected = False
                else:
                    trial.example = (q.device, strategy._ulysses_pg)
            if trial is not None:
                self.discovery.append((name, signature))
            return None
        # All admitted tensors have batch one, dense heads, BF16 and the same
        # device. Validate the variable geometry without rebuilding/hashing the
        # discovery signature or recursively walking the metadata every layer.
        # Discovery returned above; the entry guard already excluded missing routes.
        trial = cast(Trial, trial)
        _, input_specs, joint_specs, expected_placement, expected_grid, _, _, expected_packing = trial.signature
        if (
            q.shape != input_specs[0][0]
            or placement != expected_placement
            or grid != expected_grid
            or packing != expected_packing
            or any(x.stride(1) != spec[1][1] for x, spec in zip((q, k, v), input_specs))
            or any(x.shape != spec[0] or x.stride(1) != spec[1][1] for x, spec in zip(joint, joint_specs))
        ):
            return None

        kernel = layer._run_local_attention

        def split(plan):
            metadata = replace(md, joint_query=None, joint_key=None, joint_value=None) if joint else md
            out = plan.run(
                q,
                k,
                v,
                lambda a, b, c: kernel(a, b, c, metadata),
                joint_kv=joint[1:] if plan.prefix else (),
                joint_query=joint[0] if plan.query_prefix else None,
            )
            return out if layer.borrow_ulysses_output else out.clone()

        if trial.selected:
            return split(trial.plan)
        index = self.slots.pop(name, None)
        if index is None:
            return None
        start, end = trial.timers[index]
        choice = sample_choice(index, len(trial.plans) + 1, reverse=trial.confirmation is not None)
        plan = trial.plans[choice - 1] if choice else None
        start.record()
        # Check launch lead on entry. The GPU may legitimately reach this
        # marker while Python submits the rest of the complete core; checking
        # afterwards would discard that work as an unqueued observation.
        queued = not start.query()
        submitted = time.thread_time_ns()
        if plan is not None:
            result = split(plan)
        else:
            qq, kk, vv, native_md, ctx = strategy.pre_attention(q, k, v, md)
            result = strategy.post_attention(kernel(qq, kk, vv, native_md), ctx)
        completed = time.thread_time_ns()
        end.record()
        trial.observations[index] = start, end, queued
        trial.host_samples[index] = self.sample_window, submitted, completed
        return result

    def finish_component(self, module, inputs, output):
        # Hooks execute once per real component call, outside individual attention layers.
        self.enabled_for_call = False
        if _PREPARING_GRAPH.get() or torch.cuda.is_current_stream_capturing():
            return
        if self.discovery is not None:
            order, self.discovery = self.discovery, None
            # Include ordered visits: a different order would issue unmatched
            # native/split collectives even if the set of layouts agreed.
            trials = self.layouts | self.discovered
            self.discovered.clear()
            info = [(name, key, trials[key].widths, trials[key].alternatives) for name, key in order]
            peers = [None] * dist.get_world_size(self.group)
            dist.all_gather_object(peers, info, group=self.group)
            agreed = all(peer == info for peer in peers)
            # Only uniquely identifiable layer visits get a sampling slot. All
            # ranks derive the entire next component schedule from this table.
            names = Counter(name for name, _ in order)
            visits = {name: key for name, key in order if agreed and names[name] == 1}
            self.visits[self.component_key] = {name: trials[key] for name, key in visits.items()}
            keys = self.component_layouts[self.component_key] = tuple(dict.fromkeys(visits.values()))
            # Reuse only an agreed homogeneous group. Its first real layer
            # will confirm new Q/KV geometry before any future request samples.
            if len(keys) == 1 and len(visits) == len(order) and trials[keys[0]].selected is not False:
                self.layer_group = layout_family(keys[0]), tuple(visits)
            for key in keys:
                trial = self.layouts.setdefault(key, trials[key])
                if trial.example:
                    count = sum(visit == key for visit in visits.values())
                    trial.alternatives = trial.alternatives[: candidate_limit(count) - 1]
                self._prepare_trial(key, trial)
                if not self.active:
                    break
            return
        for key in self.pending:
            trial = self.layouts[key]
            if trial.seen == len(trial.timers) and trial.commit_at is None:
                # Commit at the very next component, not after a native grace
                # step. All peers reach the same boundary even if CPU launches
                # have outrun the GPU; only this boundary may wait for samples.
                trial.commit_at = self.step + 1
        self.resolve_pending()

    def _prepare_trial(self, key, trial):
        if not trial.example:
            return
        device, pg = trial.example
        trial.example = ()
        started = time.perf_counter()
        try:
            plans, trial.timers, reconnect = prepare_local(lambda: self._prepare(key, trial, device, pg), self.group)
        except PreparationError as exc:
            logger.warning("Keeping native Ulysses: %s", exc)
            self._retire_failed_workspace(device)
            return
        workspace = self.workspace
        assert workspace is not None
        if reconnect:
            workspace.connect()
        for plan in plans:
            plan.handle = workspace.handle
            plan.peer_base = workspace.peer_base
            plan.bind_flags()
        trial.plans = tuple(plans)
        trial.plan = plans[0]
        logger.info(
            "Ulysses head preparation: Q=%s candidates=%s prepare_agree_connect_ms=%.3f workspace_mib=%.3f",
            key[1][0][0],
            [plan.widths for plan in plans],
            (time.perf_counter() - started) * 1000,
            workspace.capacity / 2**20,
        )
        self.pending.add(key)

    def _retire_failed_workspace(self, device):
        """Retire every rank's pool generation after an agreed preparation failure."""
        self.end_request()
        torch.accelerator.synchronize(device)
        self.layouts.clear()
        self.pending.clear()
        self.component_layouts.clear()
        self.routes.clear()
        self.visits.clear()
        self.slots.clear()
        self.discovered.clear()
        self.discovery = None
        self.component_key = None
        self.sample_window = None
        self.workspace = None
        self.layer_group = None
        self.probe_name = None
        self.enabled_for_call = False
        self.generation += 1

    def _prepare(self, key, trial, device, pg):
        _, qkv, joint, placement, *_ = key
        _, rows, heads, dim = qkv[0][0]
        if self.workspace is None:
            self.workspace = CEOverlapUlysses(pg, device=device)
        pool = self.workspace
        direct_output = False
        if pool.n == 2 and len(key) > 7 and key[7] is not None and type(key[7][0]) is int:
            from .packed import packed_backend

            direct_output = packed_backend() is not None
        pool._configure(
            rows,
            heads,
            dim,
            max((trial.widths, *trial.alternatives), key=len),
            torch.bfloat16,
            prefix=joint[1][0][1] if joint else 0,
            query_prefix=joint[0][0][1] if joint else 0,
            front=placement == "front",
            direct_output=direct_output,
            defer_rendezvous=True,
        )
        plans = tuple(pool.partition_view(widths) for widths in (trial.widths, *trial.alternatives))
        prepared_attention = None
        if len(key) > 7 and key[7] is not None and key[7][0] == "piecewise":
            from .piecewise import prepare_prefix_attention

            prepared_attention = prepare_prefix_attention(key, device)
            if prepared_attention is None:
                raise PreparationError("Piecewise prefix attention cannot run independently on this backend/layout")
        elif len(key) > 7 and key[7] is not None:
            from .packed import prepare_packed_attention

            prepared_attention = prepare_packed_attention(key, pool)
        for plan in plans:
            plan.prepared_attention = prepared_attention
            if prepared_attention is not None:
                plan.attention_outputs = prepared_attention.outputs(plan.widths)
                plan.attention_calls = tuple(
                    prepared_attention.bind(*inputs, output)
                    for inputs, output in zip(plan.inputs, plan.attention_outputs, strict=True)
                )
            if plan.self_inputs:
                continue
            from .staging import prepare_staging

            pitches = tuple(spec[1][1] for spec in qkv) + (tuple(spec[1][1] for spec in joint) if joint else (0, 0, 0))
            try:
                plan.staging = (prepare_staging(plan, pitches),)
            except torch.AcceleratorError:
                raise
            except Exception as exc:
                raise PreparationError(f"Could not compile local Ulysses staging: {exc}") from exc
        timers = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(_ROTATIONS * 2 * len(plans))
        ]
        for event in (*pool.ev_attn, *pool.ev_in_done.values(), *pool.ev_out_done.values(), pool.ev_inputs):
            event.record()
        for start, end in timers:
            start.record()
            end.record()
        return plans, timers, getattr(pool, "connected_alloc", None) is not pool.alloc

    def resolve_pending(self, *, commit=False, force=False):
        """One asynchronous MAX per sample batch, one deterministic commit.

        Local event queries never initiate a per-step readiness collective.
        A separate CPU group isolates delayed reports from layout preparation.
        Submission follows discovery order even when event readiness differs.
        """
        for key, trial in self.layouts.items():
            if key not in self.pending or trial.commit_at is None:
                continue
            due = force or (commit and self.step >= trial.commit_at)
            if trial.report is None:
                if not (force or due) and not all(end.query() for _, end, _ in trial.observations.values()):
                    break
                started = time.perf_counter()
                if force or due:
                    # Only the fixed commit/drain boundary can wait. Never wait
                    # after a layer, and never switch just because one rank is ready.
                    for _, end, _ in trial.observations.values():
                        if not end.query():
                            end.synchronize()
                rows = []
                for index in range(len(trial.timers)):
                    observation = trial.observations.get(index)
                    if observation is None:
                        rows.append(float("inf"))
                    else:
                        begin, end, queued = observation
                        rows.append(begin.elapsed_time(end) * 1000 if queued else float("inf"))
                # Reuse the existing event pairs, boundary wait and MAX report.
                # Group spans by real component: never include inter-step work.
                spans: dict[object, list[int]] = {}
                host_rows = []
                for index in range(len(trial.timers)):
                    sample = trial.host_samples.get(index)
                    host_rows.append((sample[2] - sample[1]) / 1000 if sample else math.inf)
                    if sample is not None and index in trial.observations:
                        spans.setdefault(sample[0], []).append(index)
                gpu_window = host_window = 0.0
                for indices in spans.values():
                    first, last = min(indices), max(indices)
                    gpu_window += trial.observations[first][0].elapsed_time(trial.observations[last][1]) * 1000
                    host_window += (trial.host_samples[last][2] - trial.host_samples[first][1]) / 1000
                window = [gpu_window, host_window, len(trial.host_samples)]
                trial.report = torch.tensor(rows + host_rows + window, dtype=torch.float64, device="cpu")
                trial.work = dist.all_reduce(trial.report, op=dist.ReduceOp.MAX, group=self.sample_group, async_op=True)
                logger.info(
                    "Ulysses sample submission: step=%d values=%d host_ms=%.3f",
                    self.step,
                    len(rows),
                    (time.perf_counter() - started) * 1000,
                )
            if not due:
                continue
            started = time.perf_counter()
            trial.work.wait()
            wait_ms = (time.perf_counter() - started) * 1000
            count = len(trial.plans)
            cycle_size = 2 * count
            samples: list[tuple[list[float], list[float]]] = [([], []) for _ in range(count)]
            host_samples: list[tuple[list[float], list[float]]] = [([], []) for _ in range(count)]
            report = trial.report.tolist()
            size = len(trial.timers)
            rows, host_rows = report[:size], report[size : 2 * size]
            # Do not spend a whole rotation warming every request. Kernels and
            # launchers are prepared before sampling. Invalidate a whole
            # rotation if any choice/rank had an unqueued or missing call.
            for cycle in range(_ROTATIONS):
                values = rows[cycle * cycle_size : (cycle + 1) * cycle_size]
                if all(math.isfinite(value) for value in values):
                    for position in range(0, cycle_size, 2):
                        first = sample_choice(
                            cycle * cycle_size + position, count + 1, reverse=trial.confirmation is not None
                        )
                        second = sample_choice(
                            cycle * cycle_size + position + 1, count + 1, reverse=trial.confirmation is not None
                        )
                        native, candidate = (
                            (values[position], values[position + 1])
                            if first == 0
                            else (values[position + 1], values[position])
                        )
                        pair = samples[(first or second) - 1]
                        pair[0].append(native)
                        pair[1].append(candidate)
                        host_pair = host_samples[(first or second) - 1]
                        a, b = host_rows[cycle * cycle_size + position : cycle * cycle_size + position + 2]
                        host_pair[0].append(a if first == 0 else b)
                        host_pair[1].append(b if first == 0 else a)
            valid = len(samples[0][0])
            gains = submission_gains(samples, host_samples, report[-3:]) if valid == _ROTATIONS else [-math.inf] * count
            allowed = [gain > 5.0 for gain in gains]
            trial.valid_rotations = valid + (_ROTATIONS if trial.confirmation is not None else 0)
            if trial.confirmation is not None and valid == _ROTATIONS:
                # Both batches compare the same geometry to its own adjacent
                # native controls. Average corresponding reversed-order rounds;
                # keep the original MAD, saving and positive-pair guards.
                previous_native, previous_candidate = trial.confirmation
                current_native, current_candidate = samples[0]
                samples = [
                    (
                        [(a + b) / 2 for a, b in zip(previous_native, current_native, strict=True)],
                        [(a + b) / 2 for a, b in zip(previous_candidate, current_candidate, strict=True)],
                    )
                ]
            best = choose_pairs(samples, minimum=_ROTATIONS, allowed=allowed)
            if valid < _ROTATIONS and trial.retries < 1:
                trial.retries += 1
                trial.work = trial.report = None
                trial.observations.clear()
                trial.host_samples.clear()
                trial.seen, trial.commit_at = -1, None
                continue
            if (
                not best
                and trial.confirmation is None
                and (nominee := promising_pair(samples, minimum=_ROTATIONS, allowed=allowed))
            ):
                # A compute-heavy core can have useful sub-percent savings
                # below the first batch's noise. Confirm only its strongest
                # mostly-positive candidate on later real layers. Every rank
                # nominates from the same MAX-reduced report.
                trial.confirmation = samples[nominee - 1]
                trial.plan = trial.plans[nominee - 1]
                trial.plans = (trial.plan,)
                trial.widths = trial.plan.widths
                trial.alternatives = ()
                # All old observations and their collective have completed.
                # Reuse twelve materialized event pairs; allocate or warm up none.
                trial.timers = trial.timers[: 2 * _ROTATIONS]
                trial.work = trial.report = None
                trial.observations.clear()
                trial.host_samples.clear()
                trial.seen, trial.commit_at = -1, None
                logger.info(
                    "Ulysses head confirmation: step=%d Q=%s heads=%s pairs=%d",
                    self.step,
                    key[1][0][0],
                    trial.widths,
                    _ROTATIONS,
                )
                continue
            trial.plan = trial.plans[best - 1] if best else None
            trial.selected = bool(best)
            trial.widths = trial.plan.widths if best else (sum(trial.widths),)
            self.generation += int(trial.selected)
            logger.info(
                "Ulysses request decision: step=%d Q=%s heads=%s samples=%d "
                "paired_costs_us=%s submission_gains_us=%s commit_wait_ms=%.3f query_tail=0",
                self.step,
                key[1][0][0],
                trial.widths,
                trial.valid_rotations,
                [(statistics.median(a), statistics.median(b)) if a else None for a, b in samples],
                gains,
                wait_ms,
            )
            trial.work = None
            trial.report = None
            trial.observations.clear()
            trial.host_samples.clear()
            # The bounded retry is exhausted or a choice has enough evidence.
            # Native fallback is final too; never rearm trials every request.
            trial.timers = []
            trial.plans = ()
            trial.confirmation = None
            self.pending.remove(key)


@contextmanager
def request_head_overlap(pipeline):
    """Scope real-layer trials; completed layout decisions belong to the component."""
    policies = getattr(pipeline, "_head_overlap_policies", ())
    for policy in policies:
        policy.begin_request()
    try:
        yield
    finally:
        for policy in policies:
            policy.end_request()


def configure_head_overlap(pipeline):
    """Attach shared state to a component's normal attention strategies at model load."""
    from vllm_omni.diffusion.attention.backends.utils.fa import dense_flash_attn_func_for
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
    from vllm_omni.platforms import current_omni_platform

    if not current_omni_platform.is_cuda() or torch.version.hip is not None:
        return
    props = torch.cuda.get_device_properties(torch.accelerator.current_device_index())
    backend = getattr(dense_flash_attn_func_for(torch.bfloat16), "__module__", None)
    group = get_sp_group().cpu_group
    signature = (props.name, props.major, props.minor, props.multi_processor_count, backend)
    peers = [None] * dist.get_world_size(group)
    dist.all_gather_object(peers, signature, group=group)
    if any(peer != signature for peer in peers) or props.major != 9 or backend != "fa3_fwd_interface":
        logger.info("Automatic Ulysses head overlap uses native attention on this GPU/backend")
        return
    policies = []
    for name in getattr(pipeline, "_dit_modules", ("transformer", "transformer_2")):
        module = getattr(pipeline, name, None)
        if module is None:
            continue
        strategies = ((key, getattr(layer, "parallel_strategy", None)) for key, layer in module.named_modules())
        enabled = [
            (key, strategy)
            for key, strategy in strategies
            if strategy is not None and getattr(strategy, "auto_head_overlap", False)
        ]
        if not enabled:
            continue
        sample_group = dist.new_group(
            ranks=dist.get_process_group_ranks(group), backend="gloo", use_local_synchronization=True
        )
        policy = HeadPolicy(group, props.multi_processor_count, sample_group)
        policies.append(policy)
        for layer_name, strategy in enabled:
            strategy.head_layer_name = layer_name
            strategy.head_policy = policy
        module._ulysses_head_policy = policy
        module.register_forward_pre_hook(policy.begin_component, with_kwargs=True)
        module.register_forward_hook(policy.finish_component)

    pipeline._head_overlap_policies = tuple(policies)
    if policies:
        logger.info("Ulysses head trials use real eager DiT layers; completed layout decisions are reused")
