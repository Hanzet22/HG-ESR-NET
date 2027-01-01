"""Cooperative execution layer (ROADMAP 18).

Phase 1 (V1.4.1) ships the execution contract only - tensor, region, and
graph metadata plus the dependency and error model. Later phases add graph
analysis (Phase 2), separate JIT and AOT paths (Phase 3), and the Rust
coordinator (Phase 4). Nothing in this package executes tensors.
"""
from .contracts import (POLICY_VERSION, DependencyEdge, ExecutionDecision, ExecutionErrorKind, ExecutionPath,
                        GraphContract, RegionSpec, ShapeDynamism, TensorSpec)

__all__ = [
    'POLICY_VERSION',
    'DependencyEdge',
    'ExecutionDecision',
    'ExecutionErrorKind',
    'ExecutionPath',
    'GraphContract',
    'RegionSpec',
    'ShapeDynamism',
    'TensorSpec',
]
