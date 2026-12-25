#!/usr/bin/env python3
"""Download / prepare LJSpeech-1.1 for 24 kHz Vocos-compatible training."""

from __future__ import annotations

import argparse
import csv
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from lite_matcha.audio.io import load_wav
from lite_matcha.audio.mel import VOCOS_24KHZ, MelExtractor
from lite_matcha.text.frontend import EnglishFrontend, export_mobile_assets

LJSPEECH_URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"


def download_and_extract(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / "LJSpeech-1.1.tar.bz2"
    target = dest_dir / "LJSpeech-1.1"
    if target.exists() and (target / "metadata.csv").exists():
        print(f"Found existing dataset at {target}")
        return target
    if not archive.exists():
        print(f"Downloading {LJSPEECH_URL} ...")
        urllib.request.urlretrieve(LJSPEECH_URL, archive)
    print(f"Extracting {archive} ...")
    with tarfile.open(archive, "r:bz2") as tar:
        tar.extractall(dest_dir)
    return target


def read_metadata(dataset_dir: Path) -> list[tuple[str, str]]:
    meta = dataset_dir / "metadata.csv"
    rows: list[tuple[str, str]] = []
    with meta.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="|")
        for row in reader:
            if not row:
                continue
            utt_id = row[0].strip()
            text = row[2].strip() if len(row) >= 3 and row[2].strip() else row[1].strip()
            rows.append((utt_id, text))
    rows.sort(key=lambda x: x[0])
    return rows


def split_ids(ids: list[str], val_size: int) -> tuple[list[str], list[str]]:
    if val_size <= 0:
        return ids, ids[:1]
    val_size = min(val_size, max(1, len(ids) // 10), len(ids) - 1) if len(ids) > 1 else 1
    # Deterministic: last N ids after sorting.
    val = ids[-val_size:]
    train = ids[:-val_size]
    if not train:
        train, val = ids, ids[:1]
    return train, val


def prepare(
    dataset_dir: Path,
    output_dir: Path,
    val_size: int = 100,
    max_utts: int | None = None,
) -> None:
    wav_dir = dataset_dir / "wavs"
    if not wav_dir.exists():
        raise FileNotFoundError(f"Expected wavs/ under {dataset_dir}")
    rows = read_metadata(dataset_dir)
    if max_utts is not None:
        rows = rows[:max_utts]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "mels").mkdir(exist_ok=True)
    (output_dir / "phonemes").mkdir(exist_ok=True)

    frontend = EnglishFrontend()
    extractor = MelExtractor(VOCOS_24KHZ)
    cfg = VOCOS_24KHZ

    means = []
    sq_means = []
    n_frames = 0
    kept: list[str] = []

    for utt_id, text in tqdm(rows, desc="preprocess"):
        wav_path = wav_dir / f"{utt_id}.wav"
        if not wav_path.exists():
            print(f"skip missing wav: {wav_path}")
            continue
        wav, _ = load_wav(wav_path, target_sr=cfg.sample_rate)
        if wav.numel() < cfg.hop_length:
            continue
        with torch.no_grad():
            mel = extractor(wav).cpu().numpy().astype(np.float32)
        ids = np.asarray(frontend.text_to_ids(text), dtype=np.int64)
        if ids.size < 2 or mel.shape[-1] < 4:
            continue
        np.save(output_dir / "mels" / f"{utt_id}.npy", mel)
        np.save(output_dir / "phonemes" / f"{utt_id}.npy", ids)
        means.append(mel.mean(axis=1) * mel.shape[1])
        sq_means.append((mel**2).mean(axis=1) * mel.shape[1])
        n_frames += mel.shape[1]
        kept.append(utt_id)

    if not kept:
        raise RuntimeError("No utterances were processed.")

    total_mean = np.sum(np.stack(means, axis=0), axis=0) / n_frames
    total_sq = np.sum(np.stack(sq_means, axis=0), axis=0) / n_frames
    mel_mean = float(total_mean.mean())
    mel_std = float(np.sqrt(np.maximum(total_sq.mean() - mel_mean**2, 1e-8)))

    train_ids, val_ids = split_ids(kept, val_size=val_size)
    (output_dir / "train.txt").write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    (output_dir / "val.txt").write_text("\n".join(val_ids) + "\n", encoding="utf-8")

    stats = {
        "mel_mean": mel_mean,
        "mel_std": mel_std,
        "n_frames": int(n_frames),
        "n_utts": len(kept),
        "sample_rate": cfg.sample_rate,
        "n_mels": cfg.n_mels,
        "mel": cfg.to_dict(),
        "vocab_note": "phoneme IDs follow lite_matcha.symbols.SYMBOLS",
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    export_mobile_assets(output_dir / "mobile_frontend", frontend)
    print(f"Wrote {len(train_ids)} train / {len(val_ids)} val utterances to {output_dir}")
    print(f"mel_mean={mel_mean:.4f} mel_std={mel_std:.4f}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare LJSpeech for Lite Matcha-TTS")
    p.add_argument("--dataset-dir", type=str, default=None, help="Existing LJSpeech-1.1 directory")
    p.add_argument(
        "--ljspeech-dir",
        type=str,
        default=None,
        help="Alias for --dataset-dir; accepts any LJSpeech-compatible folder",
    )
    p.add_argument("--download-dir", type=str, default="data", help="Where to download/extract LJSpeech")
    p.add_argument("--output-dir", type=str, default="data/ljspeech_24k")
    p.add_argument("--download", action="store_true", help="Download LJSpeech-1.1 if needed")
    p.add_argument("--val-size", type=int, default=100)
    p.add_argument("--max-utts", type=int, default=None, help="Optional cap for debugging")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    dataset_arg = args.ljspeech_dir or args.dataset_dir
    if dataset_arg:
        dataset_dir = Path(dataset_arg)
    elif args.download:
        dataset_dir = download_and_extract(Path(args.download_dir))
    else:
        default = Path(args.download_dir) / "LJSpeech-1.1"
        if default.exists():
            dataset_dir = default
        else:
            raise SystemExit("Provide --dataset-dir or pass --download to fetch LJSpeech-1.1")
    prepare(dataset_dir, Path(args.output_dir), val_size=args.val_size, max_utts=args.max_utts)


if __name__ == "__main__":
    main()
