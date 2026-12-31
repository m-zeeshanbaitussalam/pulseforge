"""QEC-scale compilation benchmark test (distance-31: 1,921 qudits, 960 readouts)."""

import pulseforge as pf
from pulseforge.cli import _run_surface_code_bench


def test_surface31_exact_counts_and_fast_compile():
    report = _run_surface_code_bench(31)
    assert report["qudits"] == 1921
    assert report["data_qubits"] == 961
    assert report["ancilla_readouts"] == 960
    assert report["latency_passed"] is True
    # Generous upper bound for CI while typically compiling far faster than 1 s
    assert report["compile_ms"] < 2000.0
