# Lite Matcha-TTS：面向手机 / 平板的轻量英文语音合成

## 开箱即用：三步跑通

本仓库是纯 Python / PyTorch / ONNX 代码套件，可在 **macOS Apple Silicon（MPS）** 或 **Linux CUDA GPU** 上直接使用。先安装系统依赖：

- macOS：`brew install python ffmpeg espeak-ng`
- Ubuntu / Debian：`sudo apt-get update && sudo apt-get install -y python3 python3-venv ffmpeg espeak-ng`

然后复制下面三步：

```bash
# 1) 创建虚拟环境并安装依赖（如需 Seed-VC 音色转换，加上 --with-seedvc）
./scripts/setup.sh

# 2) 快速自检：蒸馏/预处理小样本 -> 2 步冒烟训练 -> 导出 ONNX FP32+INT8 -> 合成带 DSP 的 WAV
./run.sh quickstart
# 无网络时改用离线合成音频：
# ./run.sh quickstart --offline-smoke

# 3) 用 1000+ 条起步语料训练自定义音色
./run.sh full --corpus data/corpus_starter.txt --skip-vc
# 若已准备目标说话人参考音频和 Seed-VC：
# ./run.sh full --corpus data/corpus_starter.txt --ref-audio path/to/ref.wav --work-dir runs/my_voice
```

设备会按 **CUDA -> Apple MPS -> CPU** 自动选择。训练完成后可用：

```bash
./run.sh speak "Hello, world." --ckpt runs/my_voice/train/checkpoints/last.pt --dsp --out outputs/hello.wav
./run.sh export --ckpt runs/my_voice/train/checkpoints/last.pt --out-dir dist_mobile
python scripts/onnx_infer.py --bundle dist_mobile --text "Hello, world." --out outputs/onnx_demo.wav --dsp
```

## Google Colab 一键训练

没有本地 GPU 时，可以打开仓库根目录的 [`colab_train.ipynb`](colab_train.ipynb)：

1. 在 [Google Colab](https://colab.research.google.com/) 中上传或打开该 notebook  
2. 菜单选择 **代码执行程序 -> 更改运行时类型 -> T4 GPU**  
3. 按顺序运行 Step 0 到 Step 5：挂载 Google Drive、安装依赖、可选自检、完整训练、试听、导出并下载 `dist_mobile` 压缩包  

训练产物默认写到 `/content/drive/MyDrive/lite-matcha-tts-runs`。Colab 断开后，重新打开 notebook 并再次运行 Step 3，蒸馏和训练会从 Drive 上的进度继续。

`dist_mobile/` 包含 `model_fp32.onnx`、`model_int8.onnx`、配套 decoder、`vocab.json`、`config.json` 和 `README_MOBILE.md`。把整个仓库打成一个压缩包：

```bash
python scripts/package_kit.py
# 生成 dist/lite-matcha-tts-kit.zip
```

---

本仓库实现一套可训练、可导出的英文 TTS 代码库：

- **声学模型**：轻量 Matcha-TTS（Optimal-Transport Conditional Flow Matching, OT-CFM）
- **声码器**：预训练 Vocos（`charactr/vocos-mel-24khz`，24 kHz / 100 维 log-Mel）
- **前端**：CMUdict 查词 + 规则 G2P 回退，保留标点停顿，便于句子朗读
- **部署**：拆分 ONNX 图（Encoder + Decoder 单步），并提供动态 INT8 量化

默认轻量配置下，声学模型参数量约 **8M–15M**，配合 Vocos 做 INT8 后，整体体积适合移动端（大约 15–35 MB，取决于量化与是否打包声码器）。推理为非自回归，ODE 步数通常取 **4–8**。

> 本项目是 Python / PyTorch 命令行与库代码，不是 Web 应用。

---

## 1. 架构说明

```
英文文本
  → 文本规范化（数字、缩写、标点）
  → 音素前端（CMUdict + OOV 回退，带重音）
  → Text Encoder（RoPE Transformer）+ Duration Predictor
  → 训练期 MAS 对齐；推理期按预测时长展开 μ
  → OT-CFM 1D U-Net 解码器（ConvNeXt + Transformer，时间步条件）
  → Euler / Midpoint ODE（4–8 步）得到 log-Mel
  → Vocos 还原波形
```

训练损失由三部分组成：

1. **Duration loss**：预测对数时长 vs MAS 对齐时长  
2. **Prior loss**：编码器均值 μ 与真实 Mel 的高斯先验  
3. **CFM loss**：向量场 MSE（OT-CFM）

Mel 特征与 Vocos 官方配置严格对齐，避免“能训练但不能解码”：

| 参数 | 取值 |
| --- | --- |
| checkpoint | `charactr/vocos-mel-24khz` |
| sample_rate | 24000 |
| n_fft / win_length | 1024 |
| hop_length | 256 |
| n_mels | 100 |
| fmin / fmax | 0 / 12000 |
| 频谱 | magnitude（`power=1`） |
| 对数 | `log(clamp(mel, min=1e-7))` |
| mel 刻度 | HTK，无 Slaney 面积归一化 |

LJSpeech 原始音频是 22050 Hz，预处理时会重采样到 24 kHz。

---

## 2. 环境安装

建议 Python 3.10+。

```bash
cd lite-matcha-tts
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
# 高质量波形需要 Vocos（可选，离线时会回退 Griffin-Lim）
pip install vocos
```

设备支持：

- NVIDIA GPU：自动 CUDA，AMP 优先 bf16，否则 fp16  
- Apple Silicon：MPS  
- 其他环境：CPU  

---

## 3. 下载并预处理 LJSpeech

```bash
# 自动下载并解压 LJSpeech-1.1（约 2.6 GB）
python scripts/prepare_ljspeech.py --download --download-dir data --output-dir data/ljspeech_24k

# 或指向已有目录
python scripts/prepare_ljspeech.py --dataset-dir /path/to/LJSpeech-1.1 --output-dir data/ljspeech_24k

# 蒸馏得到的 LJSpeech 兼容目录也可以直接用 --ljspeech-dir
python scripts/prepare_ljspeech.py --ljspeech-dir data/distilled_ljspeech --output-dir data/distilled_24k
```

预处理会：

1. 读取 `metadata.csv`（优先规范化文本列）  
2. 重采样到 24 kHz，提取与 Vocos 一致的 log-Mel  
3. 用英文前端缓存音素 ID  
4. 统计训练集 Mel 均值 / 方差，写入 `stats.json`  
5. 生成确定性的 `train.txt` / `val.txt`  
6. 导出移动端前端资源到 `mobile_frontend/`（`phoneme_dict.json`、`symbols.json`、`g2p_fallback.json`）

---

## 4. 训练

### 云端 GPU（例如 RTX 4090）

```bash
python train.py --config configs/ljspeech_lite.yaml
```

4090 上可将 `train.batch_size` 提到 32–48。常用覆盖：

```bash
python train.py --config configs/ljspeech_lite.yaml \
  --override train.batch_size=48 \
  --override train.lr=0.0002 \
  --output-dir outputs/ljspeech_4090
```

### 本地 Mac / CPU 冒烟

CPU 或 MPS 可以跑通流程，但完整 LJSpeech 训练会很慢。先用少量样本验证：

```bash
python scripts/prepare_ljspeech.py --dataset-dir data/LJSpeech-1.1 \
  --output-dir data/ljspeech_debug --max-utts 32 --val-size 4

python train.py --config configs/smoke.yaml \
  --override data.processed_dir=data/ljspeech_debug \
  --max-steps 20 --device cpu
```

训练脚本包含：AdamW、warmup + cosine、梯度裁剪、EMA、TensorBoard、断点续训、周期性验证 Mel/WAV。

```bash
tensorboard --logdir outputs/ljspeech_lite/tb

# 续训
python train.py --config configs/ljspeech_lite.yaml \
  --resume outputs/ljspeech_lite/checkpoints/last.pt
```

---

## 5. 推理

```bash
python infer.py \
  --checkpoint outputs/ljspeech_lite/checkpoints/last.pt \
  --text "Please read this sentence on a phone." \
  --out outputs/demo.wav \
  --n-timesteps 6 \
  --temperature 0.667 \
  --length-scale 1.0 \
  --solver euler
```

- `--length-scale > 1`：更慢  
- `--n-timesteps`：ODE 步数，移动端建议 4–8  
- `--solver midpoint`：每步两次网络评估，通常更稳、更慢  
- 若无法下载 Vocos，脚本会提示并回退到 Griffin-Lim；正式听感应安装 `vocos` 并保证可访问 Hugging Face
- 可选 `--dsp` 做轻量听感抛光：高通、低中频微暖、软化 2–4 kHz、可调空气感高频，再两遍响度归一化到约 `-16 LUFS` / `-1.0 dBTP`。可用 `--air-gain-db`、`--target-lufs` 覆盖。该步骤依赖系统已安装的 `ffmpeg`。

```bash
python infer.py \
  --checkpoint outputs/ljspeech_lite/checkpoints/last.pt \
  --text "Please read this sentence on a phone." \
  --out outputs/demo_dsp.wav \
  --dsp --air-gain-db 2.0 --target-lufs -16.0
```

未充分训练的 checkpoint 只会输出可运行的波形，音质需要完整训练后评估。

---

## 6. 两步解耦音色蒸馏数据集

如果要训练自定义音色，而不是只用 LJSpeech，可以用 `scripts/distill_dataset.py` 从文本语料生成标准 LJSpeech 目录，再走原来的预处理和训练流程。系统需要安装 `ffmpeg`。

流水线分三阶段：

1. **基础英文 TTS**：默认 `edge-tts`，音色 `en-US-AvaNeural`，语速 `--rate=-8%`  
2. **音高锁定的 Seed-VC**：把基础语音转换到 `--ref-audio` 参考音色；可用 `--skip-vc` 跳过  
3. **可选 DSP + 响度归一化**：默认开启，与推理 `--dsp` 使用同一套滤波链

```bash
pip install edge-tts

# 使用 Seed-VC 做音色转换（Seed-VC 可放在独立虚拟环境）
python scripts/distill_dataset.py \
  --corpus data/sample_corpus.txt \
  --output-dir data/distilled_ljspeech \
  --voice en-US-AvaNeural \
  --rate=-8% \
  --ref-audio /path/to/target_speaker.wav \
  --seed-vc-dir /path/to/seed-vc \
  --seed-vc-python /path/to/seed-vc/.venv/bin/python

# 不安装 Seed-VC 时，可直接蒸馏基础 TTS 音色，便于冒烟
python scripts/distill_dataset.py \
  --corpus data/sample_corpus.txt \
  --output-dir data/distilled_ljspeech \
  --skip-vc

# 输出可直接接入现有训练管线
python scripts/prepare_ljspeech.py --ljspeech-dir data/distilled_ljspeech --output-dir data/distilled_24k
python train.py --config configs/ljspeech_lite.yaml --override data.processed_dir=data/distilled_24k
```

默认 Seed-VC 参数为：`--f0-condition True --auto-f0-adjust False --semi-tone-shift 2 --diffusion-steps 20 --length-adjust 1.0 --inference-cfg-rate 0.7`，均可在命令行覆盖。脚本会跳过已经生成且校验通过的 `utt_id` WAV，支持中断后续跑。`--no-dsp` 可关闭第三阶段。`data/sample_corpus.txt` 提供约 30 条单词和日常句子，便于先跑通流程。

---

## 7. ONNX 导出与移动端集成

声学模型按动态长度拆成两张图，便于手机端自己做时长展开和 ODE 循环：

1. `encoder.onnx`：`phoneme_ids, lengths → mu, logw, mask`  
2. `decoder_step.onnx`：`x, mask, mu, t → velocity`

```bash
python export_onnx.py \
  --checkpoint outputs/ljspeech_lite/checkpoints/last.pt \
  --out-dir outputs/onnx
```

默认会做动态 INT8 量化，并用 ONNX Runtime 检查可运行性与数值误差。

移动端建议流程：

1. 用导出的 JSON 前端把文本变成音素 ID（与 `symbols.py` 保持一致）  
2. 跑 Encoder，得到 `mu_x` 与 `logw`  
3. `duration = ceil(exp(logw) * length_scale)`，按持续时间把 `mu_x` 扩展成帧级 `mu`  
4. 从高斯噪声出发，循环调用 `decoder_step.onnx` 做 4–8 步 Euler  
5. Mel 反归一化（`stats.json` 的 mean/std）后送入 Vocos  
6. Vocos 可用官方 PyTorch 权重，或自行再导出 / 量化；注意必须继续使用 24 kHz / 100 维配置

INT8 后请在目标机上复测：音素时长、爆破音和长句停顿对量化更敏感。CoreML 可用 `coremltools` 从同一套 ONNX 或 Torch 权重转换，前端 JSON 可直接放进 App 资源目录。

---

## 8. 目录结构

```
configs/ljspeech_lite.yaml    默认训练配置
configs/smoke.yaml            两步冒烟配置
scripts/prepare_ljspeech.py   下载与预处理
scripts/distill_dataset.py    文本语料蒸馏为 LJSpeech 目录
data/sample_corpus.txt        起步英文单词 / 句子
train.py / infer.py / export_onnx.py
src/lite_matcha/
  symbols.py                  音素与标点表
  text/                       规范化、G2P、前端
  audio/mel.py                Vocos 对齐的 Mel
  dsp.py                      ffmpeg 听感抛光与响度归一化
  models/                     Encoder、MAS、CFM 解码器
  onnx_export.py              导出与量化
assets/cmudict.dict.gz        发音词典
tests/                        单元测试与冒烟测试
```

---

## 9. 测试

```bash
pip install pytest
pytest
```

覆盖：G2P、Mel 与 Vocos 配方一致性、MAS、前向/反向、参数量区间、两步训练冒烟、ODE 采样、ONNX + INT8、DSP 响度抛光、蒸馏数据集冒烟。

---

## 10. 许可与数据

- LJSpeech 为公开单说话人英文语料，请遵循其原始许可  
- CMU Pronouncing Dictionary 来自 CMUSphinx  
- Vocos 权重来自 Hugging Face `charactr/vocos-mel-24khz`  
- Matcha-TTS / OT-CFM 算法来自公开论文与社区实现，本仓库为面向端侧的轻量重写
