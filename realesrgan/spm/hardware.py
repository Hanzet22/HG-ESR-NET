"""SPM hardware and processing paradigm registry (ROADMAP 7).

The research scope is not limited to conventional GPU floating-point
execution. This registry records the hardware and processing paradigms of
ROADMAP 7 with their maturity, examples, and - most importantly - their
honest backend status in this repository: a paradigm being cataloged is
*not* a claim that it is currently practical for image super-resolution or
available as a backend (ROADMAP 7 closing note, 10, 11.7).

Backend statuses mean exactly this:
- ``available``: a shipping adapter in this repository can target it today.
- ``partial``: reachable only through a third-party runtime's own device
  layer (for example ONNX Runtime execution providers), with no dedicated
  HG-ESR-NET adapter.
- ``none``: cataloged for research and evidence discipline; no execution
  path exists and none is implied.
"""
from __future__ import annotations

from dataclasses import dataclass

MATURITIES = ('production', 'emerging', 'research')
BACKEND_STATUSES = ('available', 'partial', 'none')


@dataclass(frozen=True)
class Paradigm:
    """Metadata for one hardware/processing paradigm from ROADMAP 7."""

    key: str
    name: str
    section: str
    maturity: str
    backend_status: str
    examples: tuple[str, ...]
    precision_notes: str
    description: str

    def validate(self) -> list[str]:
        """Return a list of internal inconsistencies (empty when coherent)."""
        problems = []
        if self.maturity not in MATURITIES:
            problems.append(f'{self.key}: unknown maturity {self.maturity}')
        if self.backend_status not in BACKEND_STATUSES:
            problems.append(f'{self.key}: unknown backend_status {self.backend_status}')
        if not self.section.startswith('7.'):
            problems.append(f'{self.key}: section must point into ROADMAP 7')
        if not self.examples:
            problems.append(f'{self.key}: paradigm must name at least one example')
        if self.maturity == 'research' and self.backend_status != 'none':
            problems.append(f'{self.key}: research maturity must keep backend_status none - '
                            'cataloging is not a backend claim')
        if self.backend_status == 'available' and self.maturity == 'research':
            problems.append(f'{self.key}: a research paradigm cannot have an available backend')
        return problems


CATALOG: dict[str, Paradigm] = {
    'gpu_matrix':
    Paradigm(
        key='gpu_matrix',
        name='Digital matrix and dataflow accelerators (GPU Tensor Cores)',
        section='7.1',
        maturity='production',
        backend_status='available',
        examples=('NVIDIA Tensor Cores', 'AMD Matrix Cores', 'wafer-scale dataflow engines'),
        precision_notes='fp32/tf32/bf16/fp16/fp8 through torch; capability probes in '
        'realesrgan.spm.capability decide what the installed stack honors.',
        description='Conventional dense-matrix accelerators; the primary execution target of '
        'the PyTorch adapter and the reference for every precision resolution.'),
    'tpu_dataflow':
    Paradigm(
        key='tpu_dataflow',
        name='TPU systolic arrays and dataflow designs',
        section='7.1',
        maturity='emerging',
        backend_status='partial',
        examples=('Google TPU (XLA)', 'systolic-array dataflow variants'),
        precision_notes='bf16-first with int8 matmuls; reachable only through JAX/XLA, which '
        'this repository does not ship a production adapter for yet (ROADMAP 8.1 is the '
        'planned path).',
        description='Weight-stationary systolic meshes; effective precision is defined by the '
        'compiler, so SPM records intent and the runtime decides.'),
    'dsp_edge':
    Paradigm(
        key='dsp_edge',
        name='DSP and edge processing',
        section='7.2',
        maturity='production',
        backend_status='partial',
        examples=('Hexagon DSP', 'mobile NPUs', 'ARM int8 paths'),
        precision_notes='int8/fixed-point envelopes; reachable through ONNX Runtime '
        'execution providers on supported builds, constrained by memory, power, and thermal '
        'budgets.',
        description='Quantized inference for constrained devices; the integer family of the '
        'format registry (ROADMAP 4.2) is the vocabulary for these paths.'),
    'fpga':
    Paradigm(
        key='fpga',
        name='FPGA and reconfigurable processing',
        section='7.3',
        maturity='emerging',
        backend_status='none',
        examples=('FPGA matrix pipelines', 'configurable-precision datapaths'),
        precision_notes='Arbitrary fixed-point and custom datapaths; runtime/compiler '
        'integration is vendor-specific and no HG-ESR-NET adapter exists.',
        description='Configurable precision is a fit here, but every deployment is a custom '
        'toolchain project; cataloged as a research target, not a backend.'),
    'analog_imc':
    Paradigm(
        key='analog_imc',
        name='Analog in-memory computing',
        section='7.4',
        maturity='research',
        backend_status='none',
        examples=('IBM HERMES project', 'Mythic-style flash compute', 'RRAM/PCM crossbars'),
        precision_notes='Effective precision is bounded by ADC/DAC overhead, device '
        'variation, drift, and endurance - the nominal element encoding overstates what the '
        'hardware delivers.',
        description='Conductance-based compute inside memory arrays; SPM records it so '
        'precision claims for such devices can be checked against honest effective bits.'),
    'sram_cim':
    Paradigm(
        key='sram_cim',
        name='SRAM compute-in-memory and near-memory processing',
        section='7.5',
        maturity='research',
        backend_status='none',
        examples=('digital SRAM-CIM', 'HBM-PIM'),
        precision_notes='Digital CIM variants keep clean numerics; analog variants inherit '
        'the ADC/variation caveats of analog_imc. Data movement and programmability remain '
        'the integration constraints.',
        description='Compute inside or next to SRAM/HBM to cut data movement; no software '
        'path exists in this repository.'),
    'neuromorphic':
    Paradigm(
        key='neuromorphic',
        name='Neuromorphic and spiking processing',
        section='7.6',
        maturity='research',
        backend_status='none',
        examples=('Intel Loihi', 'BrainScaleS'),
        precision_notes='Event-driven dynamics replace dense matmuls; SR workloads are '
        'frame-dense, so mapping is an open research question rather than a precision question.',
        description='Spike-based architectures for sparse temporal workloads; cataloged for '
        'completeness of the processing-scope survey.'),
    'photonic':
    Paradigm(
        key='photonic',
        name='Photonic computing',
        section='7.7',
        maturity='research',
        backend_status='none',
        examples=('interferometer mesh matrix multipliers', 'optical compute accelerators'),
        precision_notes='Precision is limited by modulator/detector noise and conversion '
        'overhead; end-to-end system validation is the open problem, not element encoding.',
        description='Optical matrix multiplication; cataloged with the same evidence '
        'discipline as every other paradigm - inclusion is not availability.'),
    'emerging_numbers':
    Paradigm(
        key='emerging_numbers',
        name='Emerging number systems',
        section='7.8',
        maturity='research',
        backend_status='none',
        examples=('posit', 'takum', 'logarithmic number systems', 'residue number systems', 'stochastic computing',
                  'double-double arithmetic'),
        precision_notes='Software emulation exists for several of these; specialized hardware '
        'paths are the exception. Conversion overhead versus a standard format is part of the '
        'honest cost, not an implementation detail.',
        description='Experimental representations beyond the minifloat family; the format '
        'registry (ROADMAP 4.1) records them as they stabilize, this entry records the '
        'execution-scope question.'),
}


def get_paradigm(key: str) -> Paradigm:
    """Return the Paradigm for a registered paradigm key."""
    try:
        return CATALOG[key]
    except KeyError:
        raise KeyError(f'unknown SPM hardware paradigm "{key}"; registered paradigms: '
                       f'{", ".join(sorted(CATALOG))}') from None


def list_paradigms() -> list[str]:
    """Return all registered paradigm keys, sorted."""
    return sorted(CATALOG)


def paradigm_problems() -> dict[str, list[str]]:
    """Return every catalog entry whose metadata is internally inconsistent."""
    return {key: problems for key, paradigm in CATALOG.items() if (problems := paradigm.validate())}


def backend_honesty() -> dict[str, list[str]]:
    """Group paradigms by their honest backend status (available/partial/none)."""
    grouped: dict[str, list[str]] = {status: [] for status in BACKEND_STATUSES}
    for key, paradigm in CATALOG.items():
        grouped[paradigm.backend_status].append(key)
    return {status: sorted(keys) for status, keys in grouped.items()}
