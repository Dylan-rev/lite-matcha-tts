# Lite Matcha-TTS

轻量英文 TTS：Matcha-TTS（OT-CFM）声学模型 + Vocos 声码器，可训练、可导出 ONNX，面向手机和平板。

| 模块 | 实现 |
| --- | --- |
| 前端 | 文本规范化，CMUdict 查词，规则 G2P 回退，保留标点停顿 |
| 声学模型 | RoPE Transformer 编码器 + 时长预测，OT-CFM 解码器，约 12M 参数 |
| 声码器 | Vocos `charactr/vocos-mel-24khz`，24 kHz，100 维 log-Mel |
| 导出 | Encoder 与单步 Decoder 两张 ONNX 图，FP32 和动态 INT8 |
| 设备 | 自动选择 CUDA、Apple MPS 或 CPU |

## 本机训练自定义音色（推荐 `data/corpus_pro.txt`）

目标音色由参考音频决定。流程是：`edge-tts` 生成 `en-US-AvaNeural`（语速 `-8%`），再用锁音高 Seed-VC 转到参考音色，最后做 DSP 和响度归一化。

```bash
git pull
bash scripts/setup.sh --with-seedvc
bash run.sh full --corpus data/corpus_pro.txt --ref-audio 00_ref_vocal_clip.wav --work-dir runs/my_custom_voice
```

`full` 在没有 `--ref-audio` 且没有 `--skip-vc` 时会直接退出，避免误训成基础音色。只想要 AvaNeural 时加 `--skip-vc`。

中断后用同一条命令重跑即可续跑：已生成并通过校验的 WAV 会跳过，若存在 `train/checkpoints/last.pt` 会接着训练。

Seed-VC 默认参数与已验证的锁音高设置一致：

```text
--f0-condition True --auto-f0-adjust False --semi-tone-shift 2
--diffusion-steps 20 --length-adjust 1.0 --inference-cfg-rate 0.7
```

`--seedvc-fp16 auto` 只在 Seed-VC 的 Python 能用 CUDA 时打开 fp16；CPU 和 MPS 使用 fp32。

### 内置听感预设

蒸馏和推理默认使用同一条 DSP 链，对应 `07_seedvc_loudnorm_16lufs` 的设置：

- 80 Hz 高通
- 280 Hz +1.5 dB
- 3 kHz -1.5 dB
- 6.5 kHz +3.0 dB 高频搁架
- `acompressor` threshold=-20dB，ratio=2.5
- 两遍 loudnorm，目标 -16 LUFS / -1.0 dBTP

`infer.py`、`scripts/onnx_infer.py` 和 `run.sh speak` 默认开启这套处理，用 `--no-dsp` 关闭。`--dsp` 仍然接受。

## 快速自检

```bash
bash scripts/setup.sh
bash run.sh quickstart
# 无网络时：
bash run.sh quickstart --offline-smoke
```

系统依赖：macOS 用 `brew install python ffmpeg espeak-ng`，Debian/Ubuntu 用 `sudo apt-get install -y python3 python3-venv ffmpeg espeak-ng`。

## 语料

| 文件 | 内容 |
| --- | --- |
| `data/corpus_starter.txt` | 1,412 条，单词、最小对立和短句 |
| `data/corpus_pro.txt` | 7,412 条。其中 6,000 条是 7–24 词的自然英语句子，来自 Tatoeba 英语句子（CC BY 2.0 FR），并限制了 Tom、Mary 等高频人名的重复；其余为 starter 中的词汇和发音练习 |

```bash
python scripts/validate_corpus.py data/corpus_pro.txt --min-lines 5000
```

## 训练与续训

```bash
python scripts/prepare_ljspeech.py --ljspeech-dir runs/my_custom_voice/distilled --output-dir runs/my_custom_voice/processed
python train.py --config configs/custom_distill.yaml \
  --override data.processed_dir=runs/my_custom_voice/processed \
  --output-dir runs/my_custom_voice/train
```

`run.sh full` 已经包含这两步。checkpoint 先写到同目录的 `last.pt.tmp`，刷盘后再 `os.replace` 成 `last.pt`，训练过程中读取 `last.pt` 不会读到写了一半的文件。

完整 LJSpeech 训练：

```bash
python scripts/prepare_ljspeech.py --download --download-dir data --output-dir data/ljspeech_24k
python train.py --config configs/ljspeech_lite.yaml
```

## 推理

```bash
bash run.sh speak "Hello, world." --ckpt runs/my_custom_voice/train/checkpoints/last.pt --out outputs/hello.wav
python infer.py --checkpoint runs/my_custom_voice/train/checkpoints/last.pt \
  --text "Where is the nearest train station?" --out outputs/demo.wav
```

## ONNX 导出

```bash
bash run.sh export --ckpt runs/my_custom_voice/train/checkpoints/last.pt --out-dir dist_mobile
python scripts/onnx_infer.py --bundle dist_mobile --text "Hello, world." --out outputs/onnx_demo.wav
```

`dist_mobile/` 只有声学模型：`model_fp32.onnx`、`model_int8.onnx`、对应的 `decoder_step_*.onnx`、`vocab.json` 和 `config.json`。**不包含 Vocos。** 桌面端 `scripts/onnx_infer.py` 会另行加载 PyTorch 版 Vocos；手机端需要自己接入 Vocos（或其 ONNX 导出），或者换用其他 24 kHz / 100 维 mel 声码器。DSP 后处理依赖 ffmpeg，移动端也需要单独实现。

## Google Colab

打开 `colab_train.ipynb`，运行时选 T4 GPU，按 Step 0 到 Step 5 执行。产物写到 Google Drive。仓库是私有的，克隆失败时 notebook 会改为提示上传 `lite-matcha-tts-kit.zip`。默认 `ENABLE_SEEDVC = False`，此时训练的是 AvaNeural 音色；要克隆参考音色，把它改成 `True` 并上传参考音频。

```bash
python scripts/package_kit.py --out dist/lite-matcha-tts-kit.zip
```

## 测试

```bash
pytest
```

## 数据与许可

- CMU Pronouncing Dictionary 来自 CMUSphinx，仓库内为 `assets/cmudict.dict`。
- `data/corpus_pro.txt` 的句子部分来自 Tatoeba，许可为 CC BY 2.0 FR。
- Vocos 权重来自 Hugging Face `charactr/vocos-mel-24khz`。
- LJSpeech 遵循其原始许可。
- 参考歌手或他人声音训练的音色仅适合个人学习，不要公开分发或商用。
