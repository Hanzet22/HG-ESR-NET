"""Graph analysis and region partitioning (ROADMAP 18.11 Phase 2).

Turns a live PyTorch module into a validated `GraphContract`: the module is
symbolically traced, real tensor shapes are propagated through the traced
graph, and top-level structure is grouped into block-level regions (finding
B6 - never single operators). Region dataflow edges come from the traced
graph itself, so skip connections produce real DAG edges instead of a fake
linear chain.

Honesty boundary: the module is executed exactly once, under `no_grad`,
purely to inspect shapes - this is the graph-normalizer step of ROADMAP 18.2,
not an inference API. Nothing here executes a workload or returns inference
results, and every region's supported paths are inferred from an explicit
operator allowlist rather than claimed silently.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.fx.passes.shape_prop import ShapeProp

from realesrgan.spm.validation import TORCH_DTYPE_TO_KEY
from .contracts import DependencyEdge, ExecutionPath, GraphContract, RegionSpec, ShapeDynamism, TensorSpec

PARTITION_OP_ALLOWLIST = frozenset({
    'Conv2d',
    'LeakyReLU',
    'ReLU',
    'BatchNorm2d',
    'PixelShuffle',
    'conv2d',
    'pad',
    'leaky_relu',
    'relu',
    'cat',
    'add',
    'mul',
    'sub',
    'interpolate',
    'upsample',
    'nearest_upsample',
    'pixel_unshuffle',
    'pixel_shuffle',
    'flatten',
    'chunk',
    'view',
})

CONTAINER_OP_NAMES = frozenset({'Sequential', 'ModuleList', 'ModuleDict', 'Module'})


def infer_supported_paths(operators):
    """Decide which execution paths a region's operator set may use (18.5).

    A region is AOT/JIT eligible only when every real operator is on the
    measured allowlist (findings B2/B3); anything unknown stays native-only
    instead of silently claiming compatibility. Container modules (Sequential
    and friends) are structure, not operators, and are ignored.
    """
    real_ops = [op for op in operators if op not in CONTAINER_OP_NAMES]
    if real_ops and all(op in PARTITION_OP_ALLOWLIST for op in real_ops):
        return (ExecutionPath.NATIVE, ExecutionPath.JIT, ExecutionPath.AOT)
    return (ExecutionPath.NATIVE, )


def _spec_from_tensor_meta(tensor_meta):
    """Build a TensorSpec from fx shape-propagation metadata (B4)."""
    shape = tuple(tensor_meta.shape)
    dtype_key = TORCH_DTYPE_TO_KEY.get(str(tensor_meta.dtype), 'fp32')
    dims = list(shape)
    if len(dims) == 4:
        # NCHW: spatial dims vary with tile size (finding B4) - batch and
        # channel counts stay as traced.
        dims[2] = None
        dims[3] = None
    return TensorSpec(dtype_key=dtype_key, rank=len(dims), dims=tuple(dims))


def _top_level_segments(model):
    """Group top-level children into partition segments (finding B6).

    Contiguous leaf modules merge into one segment; a child that itself has
    children (a residual block, a body) is its own segment.
    """
    segments = []
    leaf_group = []
    for name, child in model.named_children():
        if len(list(child.children())) > 0:
            if leaf_group:
                segments.append(('group', leaf_group))
                leaf_group = []
            segments.append(('block', [(name, child)]))
        else:
            leaf_group.append((name, child))
    if leaf_group:
        segments.append(('group', leaf_group))
    return segments


def _segment_regions(model, segments):
    """Build RegionSpec shells (no shapes yet) plus the node->region map."""
    regions = []
    region_of_top = {}
    for index, (kind, members) in enumerate(segments):
        if kind == 'block':
            region_id = members[0][0]
        elif index == 0:
            region_id = 'stem'
        elif index == len(segments) - 1:
            region_id = 'coda'
        else:
            region_id = f'mid_{members[0][0]}'
        region_of_top[members[0][0]] = region_id
        for member_name, _ in members:
            region_of_top[member_name] = region_id
        regions.append((region_id, (), kind))
    if not regions:
        raise ValueError('model has no top-level children to partition')
    return regions, region_of_top


def build_graph_contract(model, example_input, graph_id):
    """Trace `model`, propagate shapes, and partition into regions.

    Returns a validated `GraphContract`. Raises `ValueError` when the module
    cannot be symbolically traced (data-dependent control flow, for example)
    - in that case no partition is produced rather than a guessed one.
    """
    if not isinstance(model, nn.Module):
        raise ValueError('model must be a torch nn.Module')
    try:
        traced = torch.fx.symbolic_trace(model)
    except Exception as error:
        raise ValueError(f'model cannot be symbolically traced: {error}') from error
    ShapeProp(traced).run(example_input)

    segments = _top_level_segments(model)
    shells, region_of_top = _segment_regions(model, segments)
    default_region = shells[0][0]

    module_region = {}
    for node in traced.graph.nodes:
        if node.op == 'call_module':
            module_region[node] = region_of_top.get(str(node.target).split('.')[0])

    def region_of_node(node):
        """Attribute an fx node to a region via module path or dataflow.

        Functional ops (cat, interpolate, residual add) belong to the region
        that consumes their result - the first regional user in dataflow
        order - resolved to a fixpoint so chained functions settle.
        """
        if node in module_region:
            return module_region[node]
        if node.op not in ('call_function', 'call_method'):
            return None
        for user in node.users:
            if user is node:
                continue
            found = region_of_node(user)
            if found is not None:
                return found
        stack = list(node.args) + list(node.kwargs.values())
        while stack:
            current = stack.pop(0)
            if not isinstance(current, torch.fx.Node):
                continue
            found = region_of_node(current)
            if found is not None:
                return found
        return default_region

    node_region = {}
    for _ in range(len(traced.graph.nodes) + 1):
        snapshot = dict(node_region)
        for node in traced.graph.nodes:
            node_region[node] = region_of_node(node)
        if node_region == snapshot:
            break
    node_spec = {}
    region_operators = {region_id: [] for region_id, _, _ in shells}
    for node in traced.graph.nodes:
        owner = node_region[node]
        if owner is not None:
            if node.op == 'call_module':
                try:
                    module = traced.get_submodule(str(node.target))
                    op_name = type(module).__name__
                except AttributeError:
                    op_name = str(node.target).split('.')[-1]
                if op_name not in region_operators[owner]:
                    region_operators[owner].append(op_name)
        if node.op == 'call_function' and callable(node.target):
            name = getattr(node.target, '__name__', None)
            if name:
                owner = node_region[node] or default_region
                if name not in region_operators[owner]:
                    region_operators[owner].append(name)
        elif node.op == 'call_method':
            owner = node_region[node] or default_region
            method_name = f'.{node.target}()'
            if method_name not in region_operators[owner]:
                region_operators[owner].append(method_name)
        del owner
        meta = node.meta.get('tensor_meta')
        if meta is not None and hasattr(meta, 'shape') and hasattr(meta, 'dtype'):
            node_spec[node] = _spec_from_tensor_meta(meta)

    region_ids = [region_id for region_id, _, _ in shells]
    inputs_of = {region_id: [] for region_id in region_ids}
    outputs_of = {region_id: [] for region_id in region_ids}
    edges = []
    seen_edges = set()
    for node in traced.graph.nodes:
        owner = node_region[node]
        if owner is None:
            continue
        for user in node.users:
            consumer = node_region[user]
            if consumer is None or consumer == owner:
                continue
            spec = node_spec.get(node)
            if spec is not None:
                inputs_of[consumer].append(spec)
                outputs_of[owner].append(spec)
            key = (owner, consumer, node.name)
            if key not in seen_edges:
                seen_edges.add(key)
                edges.append(DependencyEdge(producer=owner, consumer=consumer, tensor_name=node.name, spec=spec))

    regions = []
    for region_id, _, _ in shells:
        operators = tuple(dict.fromkeys(region_operators[region_id]))
        in_specs = tuple(dict.fromkeys(inputs_of[region_id]))
        out_specs = tuple(dict.fromkeys(outputs_of[region_id]))
        dynamism = (
            ShapeDynamism.DYNAMIC if any(spec.dims.count(None)
                                         for spec in in_specs + out_specs) else ShapeDynamism.STATIC)
        regions.append(
            RegionSpec(
                region_id=region_id,
                operators=operators,
                inputs=in_specs,
                outputs=out_specs,
                shape_dynamism=dynamism,
                supported_paths=infer_supported_paths(operators),
            ))

    contract = GraphContract(graph_id=graph_id, regions=tuple(regions), edges=tuple(edges))
    if contract.problems():
        raise ValueError(f'partition produced an invalid contract: {contract.problems()}')
    return contract
