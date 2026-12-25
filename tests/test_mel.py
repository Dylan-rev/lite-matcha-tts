import torch
import torchaudio

from lite_matcha.audio.mel import VOCOS_24KHZ, MelExtractor, safe_log


def test_mel_shape_and_range():
    sr = VOCOS_24KHZ.sample_rate
    t = torch.linspace(0, 1.0, sr)
    wav = 0.2 * torch.sin(2 * torch.pi * 220 * t)
    extractor = MelExtractor()
    mel = extractor(wav)
    expected_frames = 1 + sr // VOCOS_24KHZ.hop_length
    assert mel.shape[0] == 100
    assert mel.shape[1] == expected_frames
    assert torch.isfinite(mel).all()
    # Vocos safe_log clips at 1e-7, so values are >= log(1e-7) ≈ -16.12
    assert float(mel.min()) >= -16.2
    assert float(mel.max()) < 10.0


def test_matches_vocos_torchaudio_recipe():
    wav = torch.randn(24000) * 0.1
    ours = MelExtractor()(wav)
    ref_mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=24000,
        n_fft=1024,
        hop_length=256,
        n_mels=100,
        center=True,
        power=1,
    )(wav)
    ref = safe_log(ref_mel)
    assert ours.shape == ref.shape
    assert torch.allclose(ours, ref, atol=1e-5, rtol=1e-5)
