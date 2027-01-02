"""Graph-region partitioning for cooperative mixed execution (18.6, V1.6.6).

Phase C of the JIT/AOT maturing plan: elevate the existing per-tile mixed
dispatch to first-class REGIONS. A region is a group of tiles that receives
ONE path decision (JIT / AOT / native eager) instead of one per tile, one
classified fallback with explicit evidence, and one set of per-region
metrics - the ROADMAP 18.11 gate-5 unit ("JIT and AOT regions participate
in one inference graph"). Partitioning strategies:

  'tile'  - one region per tile (degenerate). This is exactly the pre-V1.6.6
            behavior; the default so nothing changes silently.
  'shape' - group tiles by exact shape signature, first-seen order. Interior
            tiles of a tiled run share one shape and land in one region
            (JIT static-specialization friendly); edge tiles group into
            their own regions and take the dynamic AOT path.

Regions carry no cross-tile tensor dependency - every region reads disjoint
input crops and writes disjoint canvas areas - so region-level decisions
never reorder dataflow; the stitch order (dependency correctness) is
preserved by the canvas semantics that already guard per-tile writes.
"""
from collections import OrderedDict

REGION_MODES = ('tile', 'shape')


def shape_signature_of(crop):
    """Exact shape signature string of one tile crop, e.g. ``1x3x128x128``."""
    return 'x'.join(map(str, crop.shape))


def partition_regions(crops, region_mode='tile'):
    """Partition ``crops`` (the ``(top, left, crop)`` list) into regions.

    Returns a list of region dicts in deterministic first-seen order::

        {'region_id': int, 'tile_indices': [int], 'shape_signature': str,
         'uniform': bool, 'tile_count': int}

    ``region_mode='tile'`` yields one single-tile region per tile (ids match
    tile indices); ``'shape'`` groups tile indices by exact shape signature.
    An unknown mode raises ValueError - never a silent degenerate partition.
    """
    if region_mode not in REGION_MODES:
        raise ValueError(f'region_mode must be one of {REGION_MODES}, got {region_mode!r}')
    if region_mode == 'tile':
        return [{
            'region_id': index,
            'tile_indices': [index],
            'shape_signature': shape_signature_of(crop),
            'uniform': True,
            'tile_count': 1,
        } for index, (_, _, crop) in enumerate(crops)]
    groups = OrderedDict()
    for index, (_, _, crop) in enumerate(crops):
        groups.setdefault(shape_signature_of(crop), []).append(index)
    return [{
        'region_id': region_id,
        'tile_indices': indices,
        'shape_signature': signature,
        'uniform': True,
        'tile_count': len(indices),
    } for region_id, (signature, indices) in enumerate(groups.items())]


def region_summary(region_state):
    """Telemetry summary list from the coordinator's live region state.

    ``path`` is the pinned decision, ``effective_path`` what the region
    actually ran ('eager' once a pinned jit/aot path fell back) - both are
    reported so the fallback evidence stays explicit, never folded away.
    """
    summaries = [{
        'region_id': region_id,
        'tiles': state['tile_count'],
        'shape_signature': state['shape_signature'],
        'path': state['path'],
        'effective_path': 'eager' if state['fallback'] else state['path'],
        'fallback_used': state['fallback'],
        'error_kinds': list(state['error_kinds']),
        'drift_max': state['drift_max'],
        'latency_seconds': state['latency'],
    } for region_id, state in sorted(region_state.items())]
    return summaries
