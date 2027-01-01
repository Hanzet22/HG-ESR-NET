"""Execution contracts for cooperative JIT/AOT inference (ROADMAP 18).

Phase 1 deliverable of the ROADMAP 18.11 acceptance gates: a backend-neutral
execution contract - tensor, region, and graph metadata plus the dependency
and error model - that later phases (graph analysis, separate execution
paths, the Rust coordinator) build on.

Honesty boundary (mirrors the SPM rule, ROADMAP 11.8): this module describes
and decides nothing that executes. It contains no framework imports and no
operator execution; it only validates and reports contract metadata.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

POLICY_VERSION = '18.5-v1'


class ExecutionPath(str, Enum):
    """Which compilation path a region may take (ROADMAP 18.5)."""

    NATIVE = 'native'
    JIT = 'jit'
    AOT = 'aot'
    FALLBACK = 'fallback'


class ShapeDynamism(str, Enum):
    """Whether a region's tensor shapes vary between invocations (18.5, 18.8)."""

    STATIC = 'static'
    DYNAMIC = 'dynamic'
    UNKNOWN = 'unknown'


class ExecutionErrorKind(str, Enum):
    """Distinct failure classifications (ROADMAP 18.9) - never collapsed."""

    COMPILATION_FAILURE = 'compilation_failure'
    ARTIFACT_MISMATCH = 'artifact_mismatch'
    BACKEND_FAILURE = 'backend_failure'
    OOM = 'oom'
    CANCELLATION = 'cancellation'
    SYNC_TIMEOUT = 'sync_timeout'


@dataclass(frozen=True)
class TensorSpec:
    """Contract for one tensor crossing a region boundary.

    `dtype_key` must be an SPM format registry key (ROADMAP 3.2). A `None`
    entry in `dims` marks a dynamic dimension - the measured edge-tile failure
    in docs/BOTTLENECK-ANALYSIS.md (finding B4) makes dynamic dimensions a
    first-class part of this contract, not an afterthought.
    """

    dtype_key: str
    rank: int
    dims: tuple
    layout: str = 'NCHW'
    name: str = ''

    def problems(self):
        """Return contract problems; empty means the spec is well formed."""
        issues = []
        if not self.dtype_key:
            issues.append('dtype_key must be a non-empty SPM format key')
        if self.rank < 0:
            issues.append(f'rank must be >= 0, got {self.rank}')
        if len(self.dims) != self.rank:
            issues.append(f'dims length {len(self.dims)} does not match rank {self.rank}')
        for dim in self.dims:
            if dim is not None and (not isinstance(dim, int) or dim < 1):
                issues.append(f'static dims must be positive ints or None, got {dim!r}')
        return issues

    def is_fully_static(self):
        """True when every dimension is fixed - safe for static-shape AOT."""
        return all(dim is not None for dim in self.dims)

    def is_compatible_with(self, other):
        """True when this spec can feed a consumer expecting `other`.

        Dynamic dimensions in either spec are compatible with anything of the
        same rank; static dimensions must match exactly.
        """
        if self.rank != other.rank:
            return False
        if self.dtype_key != other.dtype_key:
            return False
        for mine, theirs in zip(self.dims, other.dims):
            if mine is not None and theirs is not None and mine != theirs:
                return False
        return True


@dataclass(frozen=True)
class RegionSpec:
    """One graph region: a group of operators executed by a single path.

    Granularity guardrail (finding B6): regions group whole blocks, never
    single operators - per-op dispatch cost would dominate. The Rust
    coordinator (18.7) dispatches regions, crossing the FFI boundary once per
    region, not once per tensor op.
    """

    region_id: str
    operators: tuple
    inputs: tuple = field(default=())
    outputs: tuple = field(default=())
    shape_dynamism: ShapeDynamism = ShapeDynamism.UNKNOWN
    supported_paths: tuple = field(default=(ExecutionPath.NATIVE, ))

    def problems(self):
        """Return contract problems; empty means the region is well formed."""
        issues = []
        if not self.region_id:
            issues.append('region_id must be a non-empty identifier')
        if not self.operators:
            issues.append(f'region {self.region_id!r} must declare at least one operator')
        for spec in self.inputs + self.outputs:
            issues.extend(f'{self.region_id}: {issue}' for issue in spec.problems())
        if not self.supported_paths:
            issues.append(f'region {self.region_id!r} must list at least one supported path')
        return issues


@dataclass(frozen=True)
class ExecutionDecision:
    """The recorded, reportable decision for one region (18.5, 18.10).

    No silent substitution: every region's chosen path must carry the reason
    it was chosen so telemetry can report actual behavior, not intent.
    """

    region_id: str
    path: ExecutionPath
    reason: str
    policy_version: str = POLICY_VERSION

    def problems(self):
        """Return contract problems; empty means the decision is reportable."""
        issues = []
        if not self.region_id:
            issues.append('decision must reference a region_id')
        if not self.reason:
            issues.append(f'decision for {self.region_id!r} must record a reason')
        if self.policy_version != POLICY_VERSION:
            issues.append(f'unknown policy_version {self.policy_version!r}')
        return issues


@dataclass(frozen=True)
class DependencyEdge:
    """A producer-consumer edge in the region DAG (18.4.3).

    `spec`, when known, is the contract of the exact tensor this edge passes
    - the per-edge check that makes multi-input regions (residual concats,
    skip connections) expressible without false incompatibilities.
    """

    producer: str
    consumer: str
    tensor_name: str = ''
    spec: TensorSpec | None = None

    def problems(self):
        """Return contract problems; empty means the edge is well formed."""
        issues = []
        if not self.producer or not self.consumer:
            issues.append('edges must name both producer and consumer')
        elif self.producer == self.consumer:
            issues.append(f'self-loop on region {self.producer!r} is not a valid dependency')
        if self.spec is not None:
            issues.extend(f'edge {self.producer!r}->{self.consumer!r}: {issue}' for issue in self.spec.problems())
        return issues


@dataclass(frozen=True)
class GraphContract:
    """The full execution contract for one normalized model graph.

    Validates structure only: ids, acyclicity, edge/IO consistency. It does
    not execute and cannot guarantee runtime behavior - that is the job of
    the later phases and the coordinator (18.3, 18.6).
    """

    graph_id: str
    regions: tuple
    edges: tuple = field(default=())

    def _region_map(self):
        return {region.region_id: region for region in self.regions}

    def problems(self):
        """Return every structural problem; empty means the graph is valid."""
        issues = []
        if not self.graph_id:
            issues.append('graph_id must be a non-empty identifier')
        seen = set()
        for region in self.regions:
            if region.region_id in seen:
                issues.append(f'duplicate region id {region.region_id!r}')
            seen.add(region.region_id)
            issues.extend(region.problems())
        region_map = self._region_map()
        for edge in self.edges:
            issues.extend(edge.problems())
            if edge.producer not in region_map:
                issues.append(f'edge producer {edge.producer!r} is not a declared region')
            if edge.consumer not in region_map:
                issues.append(f'edge consumer {edge.consumer!r} is not a declared region')
        issues.extend(self._io_problems(region_map))
        issues.extend(f'graph: {issue}' for issue in self._cycle_problems(region_map))
        return issues

    def _io_problems(self, region_map):
        """Per-edge tensor compatibility (18.4.3).

        Edges carrying a `spec` are checked against that exact tensor; edges
        without one fall back to the single-input/single-output pairwise
        check, because with multiple boundary tensors a blind cross-product
        would raise false incompatibilities (residual concats, skip links).
        """
        issues = []
        for edge in self.edges:
            producer = region_map.get(edge.producer)
            consumer = region_map.get(edge.consumer)
            if producer is None or consumer is None:
                continue
            label = f'edge {edge.producer!r}->{edge.consumer!r}'
            if edge.spec is not None:
                if producer.outputs and not any(
                        produced.is_compatible_with(edge.spec) or edge.spec.is_compatible_with(produced)
                        for produced in producer.outputs):
                    issues.append(f'{label} ({edge.tensor_name}): spec {edge.spec.dtype_key}'
                                  f'{edge.spec.dims} is incompatible with every declared '
                                  f'output of {edge.producer!r}')
                if consumer.inputs and not any(
                        edge.spec.is_compatible_with(consumed) or consumed.is_compatible_with(edge.spec)
                        for consumed in consumer.inputs):
                    issues.append(f'{label} ({edge.tensor_name}): spec {edge.spec.dtype_key}'
                                  f'{edge.spec.dims} is incompatible with every declared '
                                  f'input of {edge.consumer!r}')
                continue
            if (len(producer.outputs) == 1 and len(consumer.inputs) == 1
                    and not producer.outputs[0].is_compatible_with(consumer.inputs[0])):
                issues.append(f'{label}: producer output {producer.outputs[0].dtype_key}'
                              f'{producer.outputs[0].dims} is incompatible with '
                              f'consumer input {consumer.inputs[0].dtype_key}'
                              f'{consumer.inputs[0].dims}')
        return issues

    def _cycle_problems(self, region_map):
        """Kahn's algorithm - report a cycle instead of raising (18.4.3)."""
        if not self.regions:
            return ['graph must declare at least one region']
        indegree = {region.region_id: 0 for region in self.regions}
        adjacency = {region.region_id: [] for region in self.regions}
        for edge in self.edges:
            if edge.producer in adjacency and edge.consumer in indegree:
                adjacency[edge.producer].append(edge.consumer)
                indegree[edge.consumer] += 1
        ready = [region_id for region_id, degree in indegree.items() if degree == 0]
        ordered = []
        while ready:
            current = ready.pop()
            ordered.append(current)
            for downstream in adjacency[current]:
                indegree[downstream] -= 1
                if indegree[downstream] == 0:
                    ready.append(downstream)
        if len(ordered) != len(indegree):
            stuck = sorted(region_id for region_id, degree in indegree.items() if degree > 0)
            return [f'dependency cycle involving regions {stuck}']
        return []

    def topological_order(self):
        """A valid execution order, or None when the graph has a cycle."""
        if self.problems():
            return None
        indegree = {region.region_id: 0 for region in self.regions}
        adjacency = {region.region_id: [] for region in self.regions}
        for edge in self.edges:
            adjacency[edge.producer].append(edge.consumer)
            indegree[edge.consumer] += 1
        ready = sorted(region_id for region_id, degree in indegree.items() if degree == 0)
        ordered = []
        while ready:
            current = ready.pop(0)
            ordered.append(current)
            for downstream in adjacency[current]:
                indegree[downstream] -= 1
                if indegree[downstream] == 0:
                    ready.append(downstream)
                    ready.sort()
        return ordered

    def is_valid(self):
        """True when the contract passes every structural check."""
        return not self.problems()
