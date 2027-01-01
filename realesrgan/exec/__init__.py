"""Cooperative execution layer (ROADMAP 18).

Phase 1 (V1.4.1) shipped the execution contract; Phase 2 (V1.4.2) the graph
analysis and partitioning; Phase 3 (V1.4.3) the artifact registry and the
ONNX Runtime AOT path with full-key cache safety. The Rust coordinator
(Phase 4) and cooperative mixed-path execution (Phase 5) are future work.
"""
from .analysis import build_graph_contract, infer_supported_paths
from .artifacts import ArtifactKey, ArtifactRecord, ArtifactRegistry, sha256_of_file
from .contracts import (POLICY_VERSION, DependencyEdge, ExecutionDecision, ExecutionErrorKind, ExecutionPath,
                        GraphContract, RegionSpec, ShapeDynamism, TensorSpec)

__all__ = [
    'POLICY_VERSION',
    'ArtifactKey',
    'ArtifactRecord',
    'ArtifactRegistry',
    'DependencyEdge',
    'ExecutionDecision',
    'ExecutionErrorKind',
    'ExecutionPath',
    'GraphContract',
    'RegionSpec',
    'ShapeDynamism',
    'TensorSpec',
    'build_graph_contract',
    'infer_supported_paths',
    'sha256_of_file',
]
