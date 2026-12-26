from __future__ import annotations

import os
import re
from typing import Literal

import pytest
import torch
from ase.filters import ExpCellFilter, Filter, FrechetCellFilter
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from chgnet.graph import CrystalGraphConverter
from chgnet.model import CHGNet, StructOptimizer


@pytest.mark.parametrize(
    ("algorithm", "ase_filter", "assign_magmoms"),
    [("legacy", FrechetCellFilter, True), ("fast", ExpCellFilter, False)],
)
def test_relaxation(
    algorithm: Literal["legacy", "fast"],
    ase_filter: Filter,
    assign_magmoms: bool,
    li_mn_o2: Structure,
) -> None:
    chgnet = CHGNet.load()
    converter = CrystalGraphConverter(
        atom_graph_cutoff=6, bond_graph_cutoff=3, algorithm=algorithm
    )
    assert converter.algorithm == algorithm

    chgnet.graph_converter = converter
    relaxer = StructOptimizer(model=chgnet)
    result = relaxer.relax(
        li_mn_o2, verbose=True, ase_filter=ase_filter, assign_magmoms=assign_magmoms
    )
    assert list(result) == ["final_structure", "trajectory"]
    final_struct, traj = result["final_structure"], result["trajectory"]
    assert isinstance(final_struct, Structure)
    if assign_magmoms:
        assert isinstance(final_struct.site_properties["magmom"], list)
        assert len(final_struct.site_properties["magmom"]) == len(final_struct)
        assert all(
            isinstance(mm, float) for mm in final_struct.site_properties["magmom"]
        )
    else:
        assert "magmom" not in final_struct.site_properties

    # make sure trajectory has expected attributes
    assert {*traj.__dict__} == {
        *"atoms energies forces stresses magmoms atom_positions cells".split()
    }
    assert len(traj) == (
        2 if algorithm == "legacy" else 4
    ), f"{len(traj)=}, {algorithm=}"

    # make sure final structure is more relaxed than initial one
    assert traj.energies[-1] == pytest.approx(-58.94209, rel=1e-4)


@pytest.mark.parametrize("as_atoms", [False, True])
def test_relaxation_keeps_fixed_sites(li_mn_o2: Structure, as_atoms: bool) -> None:
    """A fixed site stays fixed when relaxing the returned structure again."""
    li_mn_o2.translate_sites(0, [0.2, 0.1, 0], frac_coords=False)
    movable = [[False] * 3] + [[True] * 3] * (len(li_mn_o2) - 1)
    tags = list(range(len(li_mn_o2)))
    li_mn_o2.add_site_property("selective_dynamics", movable)
    li_mn_o2.add_site_property("tags", tags)
    li_mn_o2.add_site_property("magmom", [[1, 0, 0]] * len(li_mn_o2))
    atoms = AseAtomsAdaptor.get_atoms(li_mn_o2) if as_atoms else li_mn_o2
    relaxer = StructOptimizer(use_device="cpu")
    kwargs = dict(relax_cell=False, steps=1, fmax=1e-6, verbose=False)
    result = relaxer.relax(atoms, **kwargs)
    first = result["final_structure"]
    second = relaxer.relax(first, **kwargs)["final_structure"]

    assert first[0].coords == pytest.approx(li_mn_o2[0].coords)
    assert second[0].coords == pytest.approx(li_mn_o2[0].coords)
    assert first.site_properties["selective_dynamics"] == movable
    assert first.site_properties["tags"] == tags
    assert first.site_properties["magmom"] == pytest.approx(
        result["trajectory"].magmoms[-1]
    )
    assert "final_magmom" not in first.site_properties


no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
# skip in macos-14 M1 CI due to OOM error (TODO investigate if
# PYTORCH_MPS_HIGH_WATERMARK_RATIO can fix)
no_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available() or "CI" in os.environ, reason="No MPS device"
)
no_xpu = pytest.mark.skipif(
    getattr(torch, "xpu", None) is None or not torch.xpu.is_available(),
    reason="No XPU device",
)


@pytest.mark.parametrize(
    "use_device",
    [
        "cpu",
        pytest.param("cuda", marks=no_cuda),
        pytest.param("xpu", marks=no_xpu),
        pytest.param("mps", marks=no_mps),
    ],
)
def test_structure_optimizer_passes_kwargs_to_model(use_device: str) -> None:
    relaxer = StructOptimizer(use_device=use_device)
    assert re.match(rf"{use_device}(:\d+)?", relaxer.calculator.device)
