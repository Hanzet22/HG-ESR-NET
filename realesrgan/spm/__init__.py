"""SPM: Supporting Precision Mechanism (ROADMAP section 3).

A hardware- and backend-aware layer that sits beside the inference engines:
capability discovery (3.1), the precision/format registry (3.2), and the
precision resolver (3.4) with validated, honestly-labeled fallbacks (3.5).
SPM is deliberately decoupled from the inference engines (ROADMAP 11.8) -
it describes and decides, it does not execute model operators.
"""
from __future__ import annotations

from .capability import DTYPES_PROBED, DeviceCapability, StackCapability, discover
from .efficiency import Technique, get_technique, list_techniques
from .formats import REGISTRY, FormatSpec, get_format, list_formats, registry_problems
from .hardware import CATALOG as HARDWARE_CATALOG
from .hardware import Paradigm, backend_honesty, get_paradigm, list_paradigms, paradigm_problems
from .methods import CATALOG, QuantMethod, catalog_problems, get_method, list_methods, recommend_methods
from .resolver import ACCUMULATION_DEFAULTS, FALLBACK_CHAINS, Resolution, resolve
from .validation import TORCH_DTYPE_TO_KEY, audit_and_validate, audit_checkpoint, validate_conversion

__all__ = [
    'ACCUMULATION_DEFAULTS',
    'CATALOG',
    'DTYPES_PROBED',
    'DeviceCapability',
    'FALLBACK_CHAINS',
    'FormatSpec',
    'HARDWARE_CATALOG',
    'Paradigm',
    'QuantMethod',
    'REGISTRY',
    'Resolution',
    'StackCapability',
    'TORCH_DTYPE_TO_KEY',
    'Technique',
    'audit_and_validate',
    'audit_checkpoint',
    'discover',
    'get_format',
    'backend_honesty',
    'catalog_problems',
    'get_method',
    'get_paradigm',
    'get_technique',
    'list_formats',
    'list_methods',
    'list_paradigms',
    'list_techniques',
    'paradigm_problems',
    'recommend_methods',
    'registry_problems',
    'resolve',
    'validate_conversion',
]
