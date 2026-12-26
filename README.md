# Lite Matcha-TTS

轻量英文 TTS：Matcha-TTS（OT-CFM）声学模型 + Vocos 声码器，可训练、可导出 ONNX，面向手机和平板。

| 模块 | 实现 |
| --- | --- |
| 前端 | 文本规范化，CMUdict 查词，规则 G2P 回退，保留标点停顿 |
| 声学模型 | RoPE Transformer 编码器 + 时长预测，OT-CFM 解码器，约 12M 参数 |
| 声码器 | Vocos `charactr/vocos-mel-24khz`，24 kHz，100 维 log-Mel |
| 导出 | Encoder 与单步 Decoder 两张 ONNX 图（FP32 和动态 INT8），外加纯标准算子的 Vocos 24 kHz ONNX |
| 设备 | 自动选择 CUDA、Apple MPS 或 CPU |

## 本机训练自定义音色（推荐 `data/corpus_pro.txt`）

目标音色由参考音频决定。流程是：`edge-tts` 生成 `en-US-AvaNeural`（语速 `-8%`），再用锁音高 Seed-VC 转到参考音色，最后做 DSP 和响度归一化。

```bash
git pull
bash scripts/setup.sh --with-seedvc
bash run.sh full --corpus data/corpus_pro.txt --work-dir runs/hattie_pro
```

不传 `--ref-audio` 时，`full` 使用仓库内置的海婷参考人声 `assets/ref_vocal.wav`（首次运行由 `assets/ref_vocal.wav.b64` 自动还原）。换音色时传 `--ref-audio <参考人声.wav>`。如果内置文件也不存在，`full` 会直接退出，避免误训成基础音色。只想要 AvaNeural 时加 `--skip-vc`。

中断后用同一条命令重跑即可续跑：已生成并通过校验的 WAV 会跳过，若存在 `train/checkpoints/last.pt` 会接着训练。

Seed-VC 默认参数与已验证的锁音高设置一致：

```text
--f0-condition True --auto-f0-adjust False --semi-tone-shift 2
--diffusion-steps 20 --length-adjust 1.0 --inference-cfg-rate 0.7
```

`--seedvc-fp16 auto` 只在 Seed-VC 的 Python 能用 CUDA 时打开 fp16；CPU 和 MPS 使用 fp32。

### 内置听感预设

蒸馏默认使用完整 DSP 链，对应 `07_seedvc_loudnorm_16lufs` 的设置：

- 80 Hz 高通
- 280 Hz +1.5 dB
- 3 kHz -1.5 dB
- 6.5 kHz +3.0 dB 高频搁架
- `acompressor` threshold=-20dB，ratio=2.5
- 两遍 loudnorm，目标 -16 LUFS / -1.0 dBTP

蒸馏脚本 `scripts/distill_dataset.py` 生成训练目标时使用 `mode="full"`，保留上述完整链路。

推理默认只做响度归一化，不再重复叠加 EQ 和高频搁架，避免训练目标已经处理过的 6.5 kHz 提升被再次叠加而造成齿音过亮。`infer.py`、`scripts/onnx_infer.py` 和 `run.sh speak` / `run.sh full` 的行为如下：

- 默认 `--dsp --dsp-mode loudnorm`：只做两遍 loudnorm，目标 -16 LUFS / -1 dBTP。
- `--dsp-mode full`：重新应用完整 EQ、压缩和 loudnorm 链，适合未经过 DSP 的旧 checkpoint 或未处理音频。
- `--no-dsp`：完全关闭推理后的 DSP。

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
| `data/corpus_ultra.txt` | 24,712 条。包含 `corpus_pro.txt` 全部内容，另加 1,800 个高频单词、1,000 个 2–3 词常用搭配，以及 14,800 条新的 Tatoeba 句子，其中补充了疑问句、感叹句、缩略形式和带逗号的长句。单词和搭配都在 CMUdict 中，且在 Tatoeba 里基本不以大写出现，因此不含人名和地名 |

```bash
python scripts/validate_corpus.py data/corpus_pro.txt --min-lines 5000
python scripts/validate_corpus.py data/corpus_ultra.txt --min-lines 20000
```

重新生成 `corpus_ultra.txt` 需要 Tatoeba 的 `sentences.csv`（每行 `id <TAB> lang <TAB> text`）：

```bash
python scripts/build_corpus_ultra.py --tatoeba /path/to/sentences.csv
```

## 训练与续训

v2 从原始数据重新训练增强版：

```bash
bash run.sh full --model-size large --corpus data/corpus_ultra.txt --semi-tone-shift 2 --work-dir runs/hattie_v2
```

```bash
python scripts/prepare_ljspeech.py --ljspeech-dir runs/my_custom_voice/distilled --output-dir runs/my_custom_voice/processed
python train.py --config configs/custom_distill.yaml \
  --override data.processed_dir=runs/my_custom_voice/processed \
  --output-dir runs/my_custom_voice/train
```

`run.sh full` 已经包含这两步。`--model-size base`（默认）使用 `configs/custom_distill.yaml`，约 12.3M 参数；`--model-size large` 使用 `configs/custom_distill_large.yaml`，约 32.5M 参数，适合 `corpus_ultra.txt` 这样的大语料。`--config <yaml>` 会覆盖 `--model-size`。Colab 里对应的开关是 `MODEL_SIZE`。

```bash
bash run.sh full --corpus data/corpus_ultra.txt --model-size large --work-dir runs/hattie_ultra
```

checkpoint 先写到同目录的 `last.pt.tmp`，刷盘后再 `os.replace` 成 `last.pt`，训练过程中读取 `last.pt` 不会读到写了一半的文件。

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

长文本默认按段落和句末标点（`. ? ! ;`）切开，逐句合成后再拼接：句子之间停 0.22 秒，段落之间停 0.35 秒。超过 26 个词的句子会在逗号、冒号或 `and`、`but`、`because` 等连词附近再切开，停 0.11 秒。`Mr.`、`Dr.`、`e.g.`、`U.S.`、`J. K.` 这类缩写和 `3.14` 这样的小数不会被切开。拼接处有 5 ms 淡入淡出，避免爆音。`--no-chunk` 关闭切分，`--max-chunk-words` 调整长句阈值。

`--speed-preset` 可选 `slow`（1.30）、`word`（1.20，适合单词慢读）、`normal`（1.07）和 `fast`（0.95），数值是时长倍率。显式给出 `--length-scale` 时以它为准。这些选项在 `infer.py`、`scripts/onnx_infer.py` 和 `run.sh speak` 中一致。

```bash
python infer.py --checkpoint runs/hattie_pro/train/checkpoints/last.pt --speed-preset word \
  --text "Pronunciation." --out outputs/word.wav
bash run.sh speak "Dr. Smith paid 3.14 dollars. Was it worth it? Yes! The next paragraph follows." \
  --ckpt runs/hattie_pro/train/checkpoints/last.pt --out outputs/paragraph.wav
```

## ONNX 导出

```bash
bash run.sh export --ckpt runs/hattie_pro/train/checkpoints/last.pt --out-dir dist_mobile
python scripts/onnx_infer.py --bundle dist_mobile --text "Hello, world." --out outputs/onnx_demo.wav
```

`dist_mobile/` 包含声学模型和声码器：`model_fp32.onnx`、`model_int8.onnx`、对应的 `decoder_step_*.onnx`、`vocos_24khz.onnx`、`vocab.json`、`config.json` 和 `manifest.json`。

`vocos_24khz.onnx` 由 `charactr/vocos-mel-24khz` 导出，opset 17，只用标准 ONNX 算子。原来的 iSTFT 换成了以 Hann 窗逆 DFT 基为卷积核的 `ConvTranspose` 加重叠相加归一化，图里没有复数张量，也不需要 PyTorch。输入 `mel` 为 `[B, 100, T]`，输出 `audio` 为 `[B, samples]`，FP32 约 58 MB。导出时默认带上它，`--no-vocos` 可以跳过；装不上 `vocos` 或下载不到权重时只打印警告，不影响声学模型导出。声码器用 INT8 会明显掉音质，所以默认只导出 FP32，需要时加 `--vocos-int8`。

`scripts/onnx_infer.py` 的 `--vocoder` 默认为 `auto`：bundle 里有 `vocos_24khz.onnx` 时只用 ONNX Runtime 合成，否则依次尝试 PyTorch 版 Vocos 和 Griffin-Lim。`--vocoder onnx` 强制使用 ONNX 声码器。单独导出声码器：

```bash
python export_onnx.py --checkpoint runs/hattie_pro/train/checkpoints/last.pt --out-dir outputs/onnx
```

DSP 后处理依赖 ffmpeg，移动端需要单独实现。

## Google Colab

打开 `colab_train.ipynb`，运行时选 T4 GPU，按 Step 0 到 Step 5 执行。产物写到 Google Drive。仓库是私有的，克隆失败时 notebook 会改为提示上传 `lite-matcha-tts-kit.zip`。默认 `ENABLE_SEEDVC = True`、`CORPUS = "data/corpus_pro.txt"`，参考音频用内置的 `assets/ref_vocal.wav`，直接训练海婷音色。想换音色时在 Step 3 把 `UPLOAD_OWN_REF_AUDIO` 改成 `True` 上传自己的音频；只想快速试跑基础音色时把 `ENABLE_SEEDVC` 改成 `False`。

```bash
python scripts/package_kit.py --out dist/lite-matcha-tts-kit.zip
```

## 测试

```bash
pytest
```

## 数据与许可

- CMU Pronouncing Dictionary 来自 CMUSphinx，仓库内为 `assets/cmudict.dict`。
- `data/corpus_pro.txt` 和 `data/corpus_ultra.txt` 的句子部分来自 Tatoeba，许可为 CC BY 2.0 FR。
- Vocos 权重来自 Hugging Face `charactr/vocos-mel-24khz`。
- LJSpeech 遵循其原始许可。
- 参考歌手或他人声音训练的音色仅适合个人学习，不要公开分发或商用。
