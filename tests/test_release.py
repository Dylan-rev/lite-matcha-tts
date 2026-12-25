import json
import subprocess
import sys
from pathlib import Path

import torch

from lite_matcha.dsp import DEFAULT_AIR_GAIN_DB, build_eq_filters
from lite_matcha.utils.training import load_checkpoint, save_checkpoint
from scripts.validate_corpus import validate_corpus

REPO = Path(__file__).resolve().parents[1]


def test_checkpoint_save_is_atomic_and_leaves_no_tmp(tmp_path: Path):
    path = tmp_path / "last.pt"
    save_checkpoint(path, {"step": 1, "model": {"w": torch.arange(4)}})
    save_checkpoint(path, {"step": 2, "model": {"w": torch.arange(8)}})
    payload = load_checkpoint(path)
    assert payload["step"] == 2
    assert torch.equal(payload["model"]["w"], torch.arange(8))
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_checkpoint_tmp_lives_in_same_directory(tmp_path: Path, monkeypatch):
    seen = {}
    real_replace = __import__("os").replace

    def spy(src, dst):
        seen["src"] = Path(src)
        seen["dst"] = Path(dst)
        # The destination must still hold the previous complete checkpoint.
        if Path(dst).exists():
            seen["previous_step"] = load_checkpoint(dst)["step"]
        return real_replace(src, dst)

    path = tmp_path / "last.pt"
    save_checkpoint(path, {"step": 10})
    monkeypatch.setattr("lite_matcha.utils.training.os.replace", spy)
    save_checkpoint(path, {"step": 11})
    assert seen["src"].parent == path.parent
    assert seen["src"].name == "last.pt.tmp"
    assert seen["previous_step"] == 10
    assert load_checkpoint(path)["step"] == 11


def test_corpus_pro_is_large_and_sentence_heavy():
    report = validate_corpus(REPO / "data" / "corpus_pro.txt", min_lines=5000)
    assert report["lines"] >= 5000
    assert report["unique"] == report["lines"]
    assert report["missing_consonants"] == []
    assert report["missing_vowels"] == []
    lines = (REPO / "data" / "corpus_pro.txt").read_text(encoding="utf-8").splitlines()
    sentences = [line for line in lines if 7 <= len(line.split()) <= 24]
    assert len(sentences) / len(lines) >= 0.80
    starter = (REPO / "data" / "corpus_starter.txt").read_text(encoding="utf-8").splitlines()
    assert len([line for line in starter if line.strip()]) >= 1000


def test_dsp_default_matches_loudnorm_preset():
    assert DEFAULT_AIR_GAIN_DB == 3.0
    filters = build_eq_filters()
    assert filters == [
        "highpass=f=80",
        "equalizer=f=280:t=q:w=1.0:g=1.5",
        "equalizer=f=3000:t=q:w=1.2:g=-1.5",
        "treble=g=3.0:f=6500:t=q:w=0.7",
        "acompressor=threshold=-20dB:ratio=2.5",
    ]


def test_metadata_write_is_atomic(tmp_path: Path):
    sys.path.insert(0, str(REPO / "scripts"))
    import distill_dataset

    distill_dataset.write_metadata(tmp_path, [("utt_0001", "Hello there.")])
    text = (tmp_path / "metadata.csv").read_text(encoding="utf-8")
    assert text == "utt_0001|Hello there.|Hello there.\n"
    assert not (tmp_path / "metadata.csv.tmp").exists()


def test_colab_notebook_has_no_internal_paths():
    nb = json.loads((REPO / "colab_train.ipynb").read_text(encoding="utf-8"))
    blob = json.dumps(nb)
    assert "tmp-2efc45d80da71e1b" not in blob
    assert "cursor/" not in blob
