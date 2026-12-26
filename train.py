#!/usr/bin/env python3
"""Train Lite Matcha-TTS on cached LJSpeech features."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from lite_matcha.audio.io import save_wav
from lite_matcha.audio.mel import griffin_lim_from_logmel
from lite_matcha.data.dataset import TTSDataset, collate_tts
from lite_matcha.models.matcha import build_model, count_parameters
from lite_matcha.symbols import VOCAB_SIZE
from lite_matcha.utils.config import load_config, save_config
from lite_matcha.utils.device import amp_dtype, describe_device, get_device
from lite_matcha.utils.training import (
    ModelEMA,
    load_checkpoint,
    resolve_keep_last_checkpoints,
    rotate_step_checkpoints,
    save_checkpoint,
    warmup_cosine_lambda,
)
from lite_matcha.vocoder import Vocoder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Lite Matcha-TTS")
    p.add_argument("--config", type=str, default="configs/ljspeech_lite.yaml")
    p.add_argument("--override", action="append", default=[], help="Dotted key=value override")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    return p.parse_args()


def move_batch(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


@torch.no_grad()
def run_validation(model, loader, device, out_dir: Path, step: int, vocoder: Vocoder | None, cfg: dict):
    model.eval()
    losses = []
    sample = None
    for i, batch in enumerate(loader):
        batch = move_batch(batch, device)
        y = model.normalize_mel(batch["mels"])
        out = model(batch["phonemes"], batch["phoneme_lengths"], y, batch["mel_lengths"])
        losses.append(float(out["loss"].item()))
        if sample is None:
            sample = batch
        if i >= 3:
            break
    mean_loss = float(np.mean(losses)) if losses else 0.0
    if sample is not None:
        synth = model.synthesise(
            sample["phonemes"][:1],
            sample["phoneme_lengths"][:1],
            n_timesteps=int(cfg.get("infer", {}).get("n_timesteps", 4)),
            temperature=float(cfg.get("infer", {}).get("temperature", 0.667)),
            length_scale=float(cfg.get("infer", {}).get("length_scale", 1.0)),
        )
        mel = synth["mel"][0].cpu()
        np.save(out_dir / f"val_mel_step{step}.npy", mel.numpy())
        wav_path = out_dir / f"val_step{step}.wav"
        try:
            if vocoder is not None:
                wav = vocoder.decode(mel)
            else:
                wav = griffin_lim_from_logmel(mel)
            save_wav(wav_path, wav, 24000)
        except Exception as exc:
            print(f"[val] wav generation skipped: {exc}")
    model.train()
    return mean_loss


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.override)
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.max_steps is not None:
        cfg.setdefault("train", {})["max_steps"] = args.max_steps
    if args.device:
        cfg.setdefault("train", {})["device"] = args.device

    set_seed(int(cfg.get("seed", 1234)))
    out_dir = Path(cfg.get("output_dir", "outputs/ljspeech_lite"))
    ckpt_dir = out_dir / "checkpoints"
    sample_dir = out_dir / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)
    sample_dir.mkdir(exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")

    processed = Path(cfg["data"]["processed_dir"])
    stats = json.loads((processed / "stats.json").read_text(encoding="utf-8"))
    cfg.setdefault("data_statistics", {})
    cfg["data_statistics"]["mel_mean"] = stats["mel_mean"]
    cfg["data_statistics"]["mel_std"] = stats["mel_std"]
    cfg.setdefault("model", {})
    cfg["model"]["n_vocab"] = VOCAB_SIZE
    cfg["model"]["n_feats"] = int(cfg["model"].get("n_feats", 100))

    device_pref = cfg["train"].get("device", "auto")
    device = get_device(device_pref)
    amp = amp_dtype(device, str(cfg["train"].get("amp", "auto")))
    print(f"device={device} ({describe_device(device)}) amp={amp}")

    train_set = TTSDataset(processed, "train")
    val_set = TTSDataset(processed, "val")
    train_loader = DataLoader(
        train_set,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["data"].get("num_workers", 0)),
        collate_fn=collate_tts,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=min(4, int(cfg["train"]["batch_size"])),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_tts,
    )

    model = build_model(cfg).to(device)
    n_params = count_parameters(model)
    print(f"acoustic parameters: {n_params:,} ({n_params / 1e6:.2f}M)")

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    max_steps = cfg["train"].get("max_steps")
    epochs = int(cfg["train"].get("epochs", 1000))
    steps_per_epoch = max(len(train_loader), 1)
    total_steps = int(max_steps) if max_steps else epochs * steps_per_epoch
    warmup = int(cfg["train"].get("warmup_steps", 1000))
    min_ratio = float(cfg["train"].get("min_lr_ratio", 0.05))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: warmup_cosine_lambda(s, warmup, total_steps, min_ratio)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
    ema = ModelEMA(model, decay=float(cfg["train"].get("ema_decay", 0.999)))

    start_step = 0
    if args.resume:
        payload = load_checkpoint(args.resume, map_location=device)
        model.load_state_dict(payload["model"])
        opt.load_state_dict(payload["optimizer"])
        sched.load_state_dict(payload["scheduler"])
        if "ema" in payload:
            ema.load_state_dict(payload["ema"])
        start_step = int(payload.get("step", 0))
        print(f"resumed from {args.resume} at step {start_step}")

    writer = SummaryWriter(out_dir / "tb")
    vocoder = None
    try:
        vocoder = Vocoder(backend="auto", device="cpu")
    except Exception:
        vocoder = None

    model.train()
    step = start_step
    pbar = tqdm(total=total_steps, initial=step, desc="train")
    grad_clip = float(cfg["train"].get("grad_clip", 1.0))
    log_every = int(cfg["train"].get("log_every", 20))
    val_every = int(cfg["train"].get("val_every", 1000))
    save_every = int(cfg["train"].get("save_every", 2000))
    accum_steps = max(1, int(cfg["train"].get("grad_accum_steps", 1)))
    micro = 0
    opt.zero_grad(set_to_none=True)

    while step < total_steps:
        for batch in train_loader:
            if step >= total_steps:
                break
            batch = move_batch(batch, device)
            y = model.normalize_mel(batch["mels"])
            autocast_enabled = amp is not None
            with torch.autocast(device_type=device.type, dtype=amp or torch.float32, enabled=autocast_enabled):
                out = model(batch["phonemes"], batch["phoneme_lengths"], y, batch["mel_lengths"])
                loss = out["loss"] / accum_steps
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            micro += 1
            if micro % accum_steps != 0:
                continue
            if scaler.is_enabled():
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            ema.update(model)
            step += 1
            pbar.update(1)

            if step % log_every == 0 or step == 1:
                writer.add_scalar("train/loss", float(out["loss"].item()), step)
                writer.add_scalar("train/dur", float(out["dur_loss"].item()), step)
                writer.add_scalar("train/prior", float(out["prior_loss"].item()), step)
                writer.add_scalar("train/cfm", float(out["cfm_loss"].item()), step)
                writer.add_scalar("train/lr", sched.get_last_lr()[0], step)
                pbar.set_postfix(loss=f"{float(out['loss'].item()):.3f}")

            if step % val_every == 0 or step == total_steps:
                backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
                ema.copy_to(model)
                val_loss = run_validation(model, val_loader, device, sample_dir, step, vocoder, cfg)
                writer.add_scalar("val/loss", val_loss, step)
                model.load_state_dict(backup)

            if step % save_every == 0 or step == total_steps:
                payload = {
                    "step": step,
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "config": cfg,
                    "stats": stats,
                    "n_params": n_params,
                }
                save_checkpoint(ckpt_dir / f"step_{step:07d}.pt", payload)
                save_checkpoint(ckpt_dir / "last.pt", payload)
                keep = resolve_keep_last_checkpoints(cfg["train"])
                removed = rotate_step_checkpoints(ckpt_dir, keep)
                if removed:
                    print(f"[ckpt] pruned {len(removed)} old step checkpoint(s), keeping newest {keep}")

    pbar.close()
    writer.close()
    print(f"training finished at step {step}")


if __name__ == "__main__":
    main()
