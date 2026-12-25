import torch

from lite_matcha.models.matcha import build_model, count_parameters
from lite_matcha.symbols import VOCAB_SIZE


def _dummy_batch(batch=2, text=12, frames=32, feats=100):
    x = torch.randint(1, VOCAB_SIZE, (batch, text))
    x_lengths = torch.tensor([text, text - 2])
    x[1, text - 2 :] = 0
    y = torch.randn(batch, feats, frames)
    y_lengths = torch.tensor([frames, frames - 4])
    y[1, :, frames - 4 :] = 0
    return x, x_lengths, y, y_lengths


def test_parameter_count_in_mobile_range():
    model = build_model({"model": {"n_vocab": VOCAB_SIZE, "n_feats": 100}})
    n = count_parameters(model)
    print(f"parameter_count={n}")
    assert 8_000_000 <= n <= 15_000_000, n


def test_forward_backward_optimizer_step():
    torch.manual_seed(0)
    model = build_model({"model": {"n_vocab": VOCAB_SIZE, "n_feats": 100}})
    model.train()
    x, x_lengths, y, y_lengths = _dummy_batch()
    out = model(x, x_lengths, y, y_lengths)
    for key in ("loss", "dur_loss", "prior_loss", "cfm_loss"):
        assert torch.isfinite(out[key])
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    opt.step()


def test_ode_sampling_shapes_and_finite():
    torch.manual_seed(1)
    model = build_model({"model": {"n_vocab": VOCAB_SIZE, "n_feats": 100}}).eval()
    x = torch.randint(1, VOCAB_SIZE, (1, 10))
    lengths = torch.tensor([10])
    for solver in ("euler", "midpoint"):
        out = model.synthesise(x, lengths, n_timesteps=4, temperature=0.667, solver=solver)
        mel = out["mel"]
        assert mel.dim() == 3 and mel.size(1) == 100
        assert mel.size(-1) == int(out["mel_lengths"][0])
        assert torch.isfinite(mel).all()
        assert not torch.isnan(mel).any()
