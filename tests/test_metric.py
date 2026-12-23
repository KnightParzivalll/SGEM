from pathlib import Path

import numpy as np
import pytest
import torch

from sgem.cli import parser
from sgem.msn import SGEMMSN
from sgem.training.network import Matcher, metrics, score
from sgem.training.workflow import checkpoint


def test_metric_export():
    with torch.random.fork_rng():
        torch.manual_seed(42)
        net = Matcher().eval()
        inference = SGEMMSN().eval()
        inference.load_state_dict(
            {k: v for k, v in net.state_dict().items() if not k.startswith("classes.")}
        )
        x = torch.randint(256, (5, 2, 24, 24), dtype=torch.uint8)
        np.testing.assert_allclose(
            score(net, x.numpy()), inference(x).detach().numpy(), atol=2e-6
        )


def test_roc_ties_and_threshold():
    result = metrics(
        np.array([0.9, 0.9, 0.1, 0.1]), np.array([True, False, True, False]), 0.9
    )
    assert result == dict(auc=0.5, tp=1, fp=1, positive=2, negative=2)


def test_metric_defaults():
    args = parser().parse_args(["train"])
    assert (args.seed, args.steps, args.run_dir) == (42, 3000, Path("runs/metric"))
    assert parser().parse_args(["evaluate-model"]).model == "trained"
    assert parser().parse_args(["evaluate", "--all"]).model == "reference"


def test_checkpoint_corruption(tmp_path):
    (tmp_path / "SGEM-MSN.pt").write_bytes(b"broken")
    (tmp_path / "SHA256SUMS").write_text("0" * 64 + "  SGEM-MSN.pt\n")
    with pytest.raises(ValueError, match="SHA-256"):
        checkpoint(tmp_path)
