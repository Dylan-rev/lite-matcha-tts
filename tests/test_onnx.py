from pathlib import Path

import numpy as np
import torch

from lite_matcha.models.matcha import build_model
from lite_matcha.onnx_export import (
    export_acoustic_onnx,
    quantize_dynamic_int8,
    run_onnx,
    verify_decoder_parity,
    verify_encoder_parity,
)
from lite_matcha.symbols import VOCAB_SIZE


def test_onnx_export_int8_and_runtime(tmp_path: Path):
    torch.manual_seed(0)
    model = build_model({"model": {"n_vocab": VOCAB_SIZE, "n_feats": 100}}).eval()
    paths = export_acoustic_onnx(model, tmp_path, opset=17, text_len=10, mel_len=24)
    enc_diff = verify_encoder_parity(model, paths["encoder"], atol=5e-3)
    dec_diff = verify_decoder_parity(model, paths["decoder_step"], atol=5e-3)
    assert enc_diff < 5e-3
    assert dec_diff < 5e-3

    enc_i8 = quantize_dynamic_int8(paths["encoder"], tmp_path / "encoder.int8.onnx")
    dec_i8 = quantize_dynamic_int8(paths["decoder_step"], tmp_path / "decoder.int8.onnx")

    phonemes = np.random.randint(1, VOCAB_SIZE, size=(1, 10), dtype=np.int64)
    lengths = np.array([10], dtype=np.int64)
    mu, logw, mask = run_onnx(enc_i8, {"phoneme_ids": phonemes, "lengths": lengths})
    assert mu.shape[0] == 1 and mu.shape[1] == 100
    assert np.isfinite(mu).all() and np.isfinite(logw).all()

    frames = 24
    feeds = {
        "x": np.random.randn(1, 100, frames).astype(np.float32),
        "mask": np.ones((1, 1, frames), dtype=np.float32),
        "mu": np.random.randn(1, 100, frames).astype(np.float32),
        "t": np.array([0.25], dtype=np.float32),
    }
    vel = run_onnx(dec_i8, feeds)[0]
    assert vel.shape == (1, 100, frames)
    assert np.isfinite(vel).all()
