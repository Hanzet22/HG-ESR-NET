"""Reference tests for the Phase 1 execution contract (ROADMAP 18.11 gate 1)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pathlib

from realesrgan.exec import (DependencyEdge, ExecutionDecision, ExecutionErrorKind, ExecutionPath, GraphContract,
                             RegionSpec, ShapeDynamism, TensorSpec)

ROOT = pathlib.Path(__file__).resolve().parent.parent


def static_spec(name='io'):
    return TensorSpec(dtype_key='fp32', rank=4, dims=(1, 3, 148, 148), name=name)


def dynamic_spec(name='io'):
    return TensorSpec(dtype_key='fp32', rank=4, dims=(1, 3, None, None), name=name)


def sample_graph():
    prep = RegionSpec(
        region_id='prep',
        operators=('reflect_pad', 'transpose'),
        inputs=(TensorSpec('fp32', 3, (3, 256, 256), layout='HWC', name='img'), ),
        outputs=(dynamic_spec('prep_out'), ),
        supported_paths=(ExecutionPath.NATIVE, ))
    body = RegionSpec(
        region_id='body',
        operators=('rrdb_block', 'upsample_nearest2d'),
        inputs=(dynamic_spec('body_in'), ),
        outputs=(dynamic_spec('body_out'), ),
        shape_dynamism=ShapeDynamism.DYNAMIC,
        supported_paths=(ExecutionPath.NATIVE, ExecutionPath.JIT, ExecutionPath.AOT))
    edge = DependencyEdge(producer='prep', consumer='body', tensor_name='prep_out')
    return GraphContract(graph_id='tiny_rrdb', regions=(prep, body), edges=(edge, ))


def test_valid_graph_passes_all_checks():
    graph = sample_graph()
    assert graph.is_valid(), graph.problems()
    assert graph.topological_order() == ['prep', 'body']


def test_cycle_is_reported_not_raised():
    a = RegionSpec(region_id='a', operators=('op', ), outputs=(dynamic_spec(), ))
    b = RegionSpec(region_id='b', operators=('op', ), inputs=(dynamic_spec(), ), outputs=(dynamic_spec(), ))
    graph = GraphContract(graph_id='cyclic', regions=(a, b), edges=(DependencyEdge('a', 'b'), DependencyEdge('b', 'a')))
    problems = graph.problems()
    assert any('cycle' in issue for issue in problems)
    assert graph.topological_order() is None


def test_duplicate_region_id_rejected():
    region = RegionSpec(region_id='x', operators=('op', ))
    graph = GraphContract(graph_id='dup', regions=(region, region))
    assert any('duplicate region id' in issue for issue in graph.problems())


def test_unknown_edge_endpoint_rejected():
    region = RegionSpec(region_id='a', operators=('op', ))
    graph = GraphContract(graph_id='dangling', regions=(region, ), edges=(DependencyEdge('a', 'ghost'), ))
    assert any('ghost' in issue for issue in graph.problems())


def test_incompatible_edge_dtypes_detected():
    producer = RegionSpec(region_id='p', operators=('op', ), outputs=(TensorSpec('fp16', 4, (1, 3, None, None)), ))
    consumer = RegionSpec(region_id='c', operators=('op', ), inputs=(TensorSpec('fp32', 4, (1, 3, None, None)), ))
    graph = GraphContract(graph_id='dtype', regions=(producer, consumer), edges=(DependencyEdge('p', 'c'), ))
    assert any('incompatible' in issue for issue in graph.problems())


def test_static_producer_cannot_feed_larger_static_consumer():
    producer = RegionSpec(region_id='p', operators=('op', ), outputs=(TensorSpec('fp32', 4, (1, 3, 138, 138)), ))
    consumer = RegionSpec(region_id='c', operators=('op', ), inputs=(TensorSpec('fp32', 4, (1, 3, 148, 148)), ))
    graph = GraphContract(graph_id='shape', regions=(producer, consumer), edges=(DependencyEdge('p', 'c'), ))
    assert any('incompatible' in issue for issue in graph.problems())


def test_dynamic_dims_compatible_with_static():
    assert dynamic_spec().is_compatible_with(static_spec())
    assert static_spec().is_compatible_with(dynamic_spec())
    assert not static_spec().is_compatible_with(TensorSpec('fp32', 4, (1, 3, 64, 64)))


def test_tensor_spec_self_problems():
    bad = TensorSpec(dtype_key='', rank=2, dims=(1, 2, 3))
    issues = bad.problems()
    assert any('dtype_key' in issue for issue in issues)
    assert any('rank' in issue or 'dims length' in issue for issue in issues)


def test_decision_requires_reason_and_known_policy():
    ok = ExecutionDecision(region_id='body', path=ExecutionPath.AOT, reason='compatible dynamic-shape artifact found')
    assert not ok.problems()
    silent = ExecutionDecision(region_id='body', path=ExecutionPath.JIT, reason='')
    assert any('reason' in issue for issue in silent.problems())
    unknown = ExecutionDecision(region_id='body', path=ExecutionPath.JIT, reason='x', policy_version='0.0-fake')
    assert any('policy_version' in issue for issue in unknown.problems())


def test_error_kinds_are_distinct_and_complete():
    kinds = {kind.value for kind in ExecutionErrorKind}
    assert kinds == {
        'compilation_failure', 'artifact_mismatch', 'backend_failure', 'oom', 'cancellation', 'sync_timeout'
    }


def test_contract_layer_is_description_only():
    """Honesty gate: the contract layer must not import torch or execute ops."""
    for module in ['realesrgan/exec/contracts.py', 'realesrgan/exec/__init__.py']:
        source = (ROOT / module).read_text()
        assert 'import torch' not in source, f'{module} must not import torch'
        assert 'def forward' not in source and 'def execute' not in source
        assert 'nn.Module' not in source


def test_every_declared_path_is_reportable():
    assert {path.value for path in ExecutionPath} == {'native', 'jit', 'aot', 'fallback'}
