from __future__ import annotations

import os
import pickle
from typing import TYPE_CHECKING

import pytest
import torch

from chgnet.graph import CrystalGraphConverter
from chgnet.graph.crystalgraph import CrystalGraph
from chgnet.model.model import CHGNet
from chgnet.trainer.trainer import Trainer

if TYPE_CHECKING:
    from pathlib import Path

    from pymatgen.core import Structure


class UnsafePayload:
    """Pickle payload that runs a shell command when unpickled without a guard."""

    def __init__(self, command: str) -> None:
        """Store the shell command to run on unpickling."""
        self.command = command

    def __reduce__(self) -> tuple:
        """Return the callable invoked when this object is unpickled."""
        return os.system, (self.command,)


def _save_unsafe_checkpoint(path: Path, marker: Path) -> None:
    """Write a checkpoint whose ``model`` entry would touch ``marker`` on unpickle."""
    torch.save({"model": UnsafePayload(f"touch {marker}")}, path)


def test_from_file_refuses_untrusted_pickle(tmp_path: Path) -> None:
    """Loading a crafted model file must not execute arbitrary code (#258)."""
    marker = tmp_path / "executed_by_from_file"
    path = tmp_path / "unsafe_model.pth.tar"
    _save_unsafe_checkpoint(path, marker)

    with pytest.raises(pickle.UnpicklingError):
        CHGNet.from_file(str(path))
    assert not marker.exists()


def test_trainer_load_refuses_untrusted_pickle(tmp_path: Path) -> None:
    """Trainer.load must not unpickle arbitrary objects."""
    marker = tmp_path / "executed_by_trainer_load"
    path = tmp_path / "unsafe_trainer.pth.tar"
    _save_unsafe_checkpoint(path, marker)

    with pytest.raises(pickle.UnpicklingError):
        Trainer.load(str(path))
    assert not marker.exists()


def test_crystal_graph_from_file_refuses_untrusted_pickle(tmp_path: Path) -> None:
    """CrystalGraph.from_file must not unpickle arbitrary objects."""
    marker = tmp_path / "executed_by_crystal_graph"
    path = tmp_path / "unsafe_graph.pt"
    _save_unsafe_checkpoint(path, marker)

    with pytest.raises(pickle.UnpicklingError):
        CrystalGraph.from_file(str(path))
    assert not marker.exists()


@pytest.mark.parametrize(
    ("model_name", "n_params"),
    [("0.2.0", 400_438), ("0.3.0", 412_525), ("r2scan", 412_525)],
)
def test_pretrained_models_still_load(model_name: str, n_params: int) -> None:
    """The bundled pretrained files must stay loadable with weights_only=True."""
    model = CHGNet.load(model_name=model_name, verbose=False)
    assert sum(p.numel() for p in model.parameters()) == n_params


def test_crystal_graph_file_roundtrip(li_mn_o2: Structure, tmp_path: Path) -> None:
    """CrystalGraph.save/from_file must round-trip through weights_only=True."""
    graph = CrystalGraphConverter()(li_mn_o2, graph_id="safe-loading")
    graph.save(fname="graph.pt", save_dir=str(tmp_path))

    loaded = CrystalGraph.from_file(str(tmp_path / "graph.pt"))
    expected = graph.to_dict()
    assert loaded.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(loaded[key], value)
        else:
            assert loaded[key] == value


def test_trainer_save_load_roundtrip(tmp_path: Path) -> None:
    """A trainer checkpoint written by Trainer.save must load with weights_only=True."""
    model = CHGNet(
        atom_fea_dim=8,
        bond_fea_dim=8,
        angle_fea_dim=8,
        atom_embedding_dim=8,
        bond_embedding_dim=8,
        angle_embedding_dim=8,
        num_blocks=1,
        num_radius_layers=1,
    )
    trainer = Trainer(model=model, targets="ef", epochs=1, learning_rate=1e-2)
    path = tmp_path / "training_result.pth.tar"
    trainer.save(str(path))

    loaded = Trainer.load(str(path))
    for name, param in trainer.model.state_dict().items():
        assert torch.equal(loaded.model.state_dict()[name], param)
    assert loaded.training_history == trainer.training_history
