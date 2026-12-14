import pytest
import torch

from src.models import BasicCNN, ScatterNet, UNet, build_model, count_parameters, init_weights, model_summary
from src.training.checkpoints import load_checkpoint, save_checkpoint


@pytest.mark.parametrize("name,params", [("cnn", {}), ("unet", {}), ("proposed", {}),
                                         ("proposed", dict(multiscale=False, residual=False, attention=False)),
                                         ("unet", dict(base=8, depth=2))])
def test_forward_shape_range_and_grad(name, params):
    m = build_model(name, params)
    y = torch.rand(3, 1, 32, 32)
    out = m(y)
    assert out.shape == (3, 1, 32, 32) and float(out.min()) >= 0 and float(out.max()) <= 1
    out.mean().backward()
    assert all(p.grad is not None for p in m.parameters())


def test_bad_size_and_unknown_model():
    with pytest.raises(ValueError):
        UNet()(torch.rand(1, 1, 30, 30))
    with pytest.raises(ValueError):
        ScatterNet()(torch.rand(1, 1, 30, 30))
    with pytest.raises(ValueError):
        build_model("nope")


def test_parameter_counts_and_summary():
    assert count_parameters(BasicCNN()) > 1e5
    assert count_parameters(ScatterNet(multiscale=False, residual=False, attention=False)) < count_parameters(ScatterNet())
    assert "trainable parameters" in model_summary(UNet())


def test_checkpoint_roundtrip(tmp_path):
    m = build_model("proposed")
    save_checkpoint(tmp_path / "c.pt", m, {"epoch": 3})
    m2 = build_model("proposed")
    m2.apply(lambda mod: None)
    ck = load_checkpoint(tmp_path / "c.pt", m2)
    m.eval(); m2.eval()
    x = torch.rand(2, 1, 32, 32)
    assert ck["epoch"] == 3 and torch.allclose(m(x), m2(x), atol=1e-6)
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt")


def test_init_weights_zero_bias():
    m = build_model("cnn")
    m.apply(init_weights)
    assert float(m.head.bias.abs().sum()) == 0
