"""Scratch arrays allocated inside OpenMP loops must be private, pointers included."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

SOURCES = sorted(Path(__file__).parents[1].glob("*/*_pyccel.py"))


def shared_scratch(source: str) -> list[str]:
    """Variables of the allocations in the ``omp parallel for`` loops that stay shared.

    Pyccel gives an array ``a`` allocated in a function a pointer ``a_ptr`` in the C code.
    Shared between threads, it is a data race that corrupts the heap.
    """
    missing = []
    lines = source.splitlines()
    for number, line in enumerate(lines):
        if "#$ omp parallel for" not in line:
            continue
        clauses = re.findall(r"(?:firstprivate|private)\(([^)]*)\)", line)
        private = {name.strip() for clause in clauses for name in clause.split(",")}
        indent = len(line) - len(line.lstrip())
        for body in lines[number + 1 :]:
            depth = len(body) - len(body.lstrip())
            loop = body.lstrip().startswith(("for ", "#"))
            if body.strip() and depth <= indent and not loop:
                break
            found = re.match(r"\s*(\w+) = np\.(?:empty|zeros|ones|full)\(", body)
            if found and depth > indent:
                name = found.group(1)
                missing += [v for v in (name, f"{name}_ptr") if v not in private]
    return missing


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_scratch_is_private(path):
    assert shared_scratch(path.read_text()) == []


def test_the_check_sees_a_shared_pointer():
    source = (SOURCES[0].parents[1] / "fmm_m2l_host/fmm_m2l_host_pyccel.py").read_text()
    assert shared_scratch(source.replace(", b_re_ptr", "")) == ["b_re_ptr"]
