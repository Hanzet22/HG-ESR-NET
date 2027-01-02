"""Reference tests for Phase 2 graph analysis and partitioning (ROADMAP 18.11 gate 2)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pathlib
import pytest
import torch
from torch import nn

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.analysis import build_graph_contract, infer_supported_paths
from realesrgan.exec.contracts import ExecutionPath
from realesrgan.spm.formats import get_format

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(scope='module')
def contract():
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=32, num_block=2, num_grow_ch=32, scale=4)
    net.eval()
    return build_graph_contract(net, torch.rand(1, 3, 64, 64), graph_id='tiny_rrdb')


def test_rrdb_partitions_into_block_level_regions(contract):
    region_ids = [region.region_id for region in contract.regions]
    assert region_ids == ['stem', 'body', 'coda']
    for region in contract.regions:
        assert region.operators, f'{region.region_id} must declare operators'
    assert contract.is_valid(), contract.problems()


def test_skip_connection_becomes_dag_edge(contract):
    """The residual add must appear as a real stem/body->coda edge, not a fake chain."""
    pairs = {(edge.producer, edge.consumer) for edge in contract.edges}
    assert ('stem', 'body') in pairs
    assert ('stem', 'coda') in pairs
    assert ('body', 'coda') in pairs
    assert contract.topological_order() == ['stem', 'body', 'coda']


def test_edge_specs_carry_dynamic_spatial_dims(contract):
    """Finding B4: spatial dims are dynamic in every boundary tensor spec."""
    for edge in contract.edges:
        assert edge.spec is not None, f'edge {edge.producer}->{edge.consumer} must carry a spec'
        assert edge.spec.rank == 4
        assert edge.spec.dims[0] == 1 and edge.spec.dims[1] == 32
        assert edge.spec.dims[2] is None and edge.spec.dims[3] is None


def test_all_dtype_keys_exist_in_spm_registry(contract):
    for region in contract.regions:
        for spec in region.inputs + region.outputs:
            assert get_format(spec.dtype_key) is not None, spec.dtype_key


def test_compilable_regions_advertise_aot(contract):
    """Every RRDBNet region is conv/relu/cat/add only, so all may compile (B2)."""
    for region in contract.regions:
        assert ExecutionPath.NATIVE in region.supported_paths
        assert ExecutionPath.AOT in region.supported_paths, region.region_id
    body = next(region for region in contract.regions if region.region_id == 'body')
    assert set(body.operators) <= {'Conv2d', 'LeakyReLU', 'cat', 'mul', 'add'}


def test_unknown_operator_stays_native_only():
    assert infer_supported_paths(('conv2d', 'mystery_op')) == (ExecutionPath.NATIVE, )
    assert infer_supported_paths(('conv2d', 'cat')) == (ExecutionPath.NATIVE, ExecutionPath.JIT, ExecutionPath.AOT)


def test_container_modules_are_not_operators():
    """Container modules never make a region native-only - leaves decide."""
    paths = infer_supported_paths(('Sequential', 'conv2d', 'cat'))
    assert ExecutionPath.AOT in paths
    paths = infer_supported_paths(('Sequential', 'mystery_block'))
    assert paths == (ExecutionPath.NATIVE, )


def test_untraceable_model_raises_clear_error():

    class DataDependent(nn.Module):

        def forward(self, x):
            if x.sum() > 0:
                return x * 2
            return x

    with pytest.raises(ValueError, match='cannot be symbolically traced'):
        build_graph_contract(DataDependent(), torch.rand(1, 3, 8, 8), graph_id='bad')


def test_partition_is_deterministic():
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=32, num_block=2, num_grow_ch=32, scale=4)
    net.eval()
    example = torch.rand(1, 3, 64, 64)
    first = build_graph_contract(net, example, graph_id='tiny_rrdb')
    second = build_graph_contract(net, example, graph_id='tiny_rrdb')
    assert [r.region_id for r in first.regions] == [r.region_id for r in second.regions]
    assert [(e.producer, e.consumer, e.tensor_name) for e in first.edges] == \
           [(e.producer, e.consumer, e.tensor_name) for e in second.edges]


def test_analysis_is_inspection_only():
    """Honesty gate: the analysis layer inspects, it is not an inference API."""
    source = (ROOT / 'realesrgan' / 'exec' / 'analysis.py').read_text()
    assert 'def enhance' not in source
    assert 'def forward' not in source
    assert 'no_grad' in source
