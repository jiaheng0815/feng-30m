# feng-30m 使用说明

本说明对应 [Releases](https://github.com/jiaheng0815/feng-30m/releases)（当前 **v5.0**，2026-12-16 发布）：

| 包 | 用途 | 内容 |
|---|---|---|
| `feng-30m-v5.0-release.zip` | PC 离线验证/训练资产（transformers） | HF fp32 权重 `v5/5.0` + 两套教师蒸馏数据集（34,143 + 31,245 条） |
| `feng-30m-v5.0-embed-release.zip` | ESP32 发布权重 | **5.0-embed** Q4 权重 + q2 KV + 可直接烧录的 `model.bin` / `tokenizer.bin` |
| `feng-30m-v5.0-engine.zip` | 引擎源码 | 严格 C23 核心 + C++23 离线 PC 驱动 + 板端 + 测试/CI（自带四个 tool） |
| `feng-30m-v5.0-embed-firmware.zip` | 板端一包到底 | 预编译固件 + 模型 + 烧录说明（免装 ESP-IDF） |

仓库本身只放代码与文档；权重、板端模型与蒸馏数据集都在 Release 包里。
引擎当前版本 **v5.0 / 严格 C23**（PC 离线验证侧仍 C++23 + CUDA）：板端固件 **291,312 B**，板端 decode **2.05–2.08 tok/s**（ctx 19–42）。
上一版发布（v4.0：4.0-embed + 引擎 v4.0 + PC 权重 `v4/patch_name_e5_lr5e-6`）退为历史与对照基线。

> 四个包的顶层目录依次为 feng-30m-v5.0/、feng-30m-v5.0-engine/、feng-30m-v5.0-embed/、
> feng-30m-v5.0-embed-firmware/，各包带 SHA256SUMS。

## 1. 包内结构

PC 包 `feng-30m-v5.0-release.zip`：

```
feng-30m-v5.0/
├── USAGE.md                  ← 本文件
├── LICENSE                   ← Apache-2.0（代码与权重同许可）
├── MODEL_CARD.md             ← v5 模型卡（HF/ModelScope 根模型卡，来自仓库 v5/MODEL_CARD.md）
├── weights/
│   ├── hf/                   v5.0 完整权重（fp32 safetensors + 分词器 + chat template；即仓库 v5/5.0）
│   └── （v3.14 起不再提供 GGUF：llama.cpp 路径没有 tool，算术/时间会退化成模型硬算）
└── datasets/
    ├── v4_teacher.jsonl      旧教师蒸馏数据 34,143 条（36,916 条提示词中收 34,143 / 拒 2,773）
    └── qwen4_teacher.jsonl   Qwen4 教师重生成 31,245 条（36,916 条提示词中收 31,245 / 拒 5,671）
```

板端包 `feng-30m-v5.0-embed-release.zip` 的 `weights/esp32/` 即板端模型
（`model.bin` 14.93 MB + `tokenizer.bin` 413 KB + 参考 logits 等，即 `board/model_export_5.0-embed/` 的全套文件）。
`feng-30m-v5.0-embed-firmware.zip` 里额外带预编译固件（bootloader / 分区表 / `feng_30m.bin`）
和 `烧录说明.txt`，装个 esptool 就能烧，不用装 ESP-IDF。

模型规格：Qwen3 结构，11 层 / hidden 448 / 7 头 MHA（7 KV 头）/ head_dim 64 / FFN 896 /
16k 词表 / tied embedding，**29.43M 参数**；训练上下文 32768（`rope_theta=1e6`）；
板端运行 2048 上下文（q2 block8 KV，9.62 MB PSRAM）。
身份自述：**「我是 feng，一个由个人开发者 jiaheng 独立开发训练的 AI」**。

## 2. 最快上手：C++ 引擎 `pc_chat`（自带四个 tool）

```powershell
# 1) 取模型：直接下载 Release 的 feng-30m-v5.0-embed-release.zip，用里面的 weights/esp32
#    想自己导出：5.0-embed 的源权重是 v4/hybrid_B_embv5m12（板端专用），不是 PC 的 v5/5.0
python board\tools\export_model.py --model v4\hybrid_B_embv5m12 --out board\model_export_5.0-embed --ctx 2048 --keep 200

# 2) 编译（Windows 默认 MSVC **两趟**：核心 /std:clatest /TC、驱动 /std:c++latest /TP，
#    脚本自动加载 vcvars64；产出 14 个 exe）
pc\build_pc_chat.ps1

# MinGW 备用路径（等价于 .\build_pc_chat.ps1 -MinGW）。注意引擎分两层：
# **核心 .c 要先用 gcc -std=c23 编成 .o**，再交给 g++ 链接 —— 直接把 .c 丢给
# g++ 会按 C++ 编，C23 的语法与语义都会走样（踩过，见 AGENTS.md）。
gcc -std=c23 -O2 -c core\feng_model.c -o feng_model.o -Icore
#   其余 8 个核心 .c 同理：feng_llm / feng_quant / feng_smp / feng_tokenizer /
#   feng_sample / feng_calc / feng_tools / feng_memory
g++ -std=c++23 -fno-exceptions -fno-rtti -fno-threadsafe-statics -O2 -DFENG_KV_Q2=1 -DFENG_KV_Q2_BLOCK=8 `
  -o pc_chat.exe pc\pc_chat.cpp *.o -Icore -lm

# 3) 聊天（tool 0.5s 秒回，多轮上下文默认开）
.\pc\pc_chat_q2b8.exe board\model_export_5.0-embed
```

更省事：在仓库根跑 `pc\build_pc_chat.ps1`，一次编译全部 PC 运行时与单测。
验证构建与数字回归：`python tools\check_all.py`（默认模型 `board/model_export_5.0-embed`，加
`--require-model` 时缺模型即失败）——文档自检 → 构建 → 四套单测 → 32 题矩阵 → 算术子集 →
`pc_check` 位精确；5.0-embed 的发布验收结果见 §7。

> PC CPU 性能：**多线程 654 tok/s**（单线程 157，q2 KV / 32 token / i7-12700KF；
> 输出行级并行、逐字不变）。默认线程数 = 逻辑核 3/4，可用 `OMP_NUM_THREADS` 覆盖。

> **别把 PC 的 HF 权重直接导给引擎**：5.0-embed 不是 `v5/5.0` 的简单 Q4 量化，而是单独选型、导出的板端权重
> （`v4/hybrid_B_embv5m12`）。实测整模换成 v5 的 Q4 直接导出只有 **22/27 + 4/4**（翻译/情绪/推荐崩）；
> 发布用的 5.0-embed 是 **27/27 + 1(自由) + 长文召回 4/4**。PC 的 `v5/5.0` 请走 transformers（第 3 节）或 Python 脚本。

也可以直接用 Python 脚本（同一套 tool，`scripts/runtime_tools.py`）：

```powershell
python scripts\chat_student.py --model v5/5.0 --prompt "4854+4411"
python scripts\chat_student.py --model v5/5.0 --prompt "现在几点？"
```

tool 覆盖：多位数/小数/括号/中文数字（`五十九加一`）/`乘以、除以`/百分号（`一百*15%`）、
`12的平方`、`根号16`、**序列数数**（`把 1 到 5 倒着数一遍`、`从 3 数到 8`）、
`现在几点`、`3天后是几号`、`时间戳`、`随机数`、`掷骰子`、`抛硬币`，
以及记忆句式（`我叫X`、`我最喜欢Y`、`我住在Z`、`我养了W`、`我最喜欢的<键>是<值>`）。

### 2.1 可选：CUDA 加速（RTX 显卡）

```powershell
cd pc
.\build_pc_cuda.ps1        # 需要 VS Build Tools + CUDA Toolkit；产出 *_cuda.exe
.\pc_chat_cuda.exe ..\board\model_export_5.0-embed
.\pc_bench_cuda.exe ..\board\model_export_5.0-embed "你好" 32
```

| 指标（RTX 5060 Ti / q2 KV / 32 token） | CPU（MinGW g++） | CUDA |
|---|---|---|
| 生成 decode | 157 tok/s（6.4 ms/token） | **322 tok/s（3.1 ms/token）** |
| prefill（12 token） | 59 ms | 110 ms |
| 32 题矩阵 | 27/27 + 4/4 | **27/27 + 4/4（输出逐字一致）** |

说明：CUDA 后端只加速 GEMV（权重常驻显存，激活按次拷贝）；prefill 慢是因为每次 GEMV
都有一次 PCIe 往返 + kernel 同步（约 44 次/token），所以它更适合长回答生成。
`FENG_CUDA=0` 环境变量可让同一二进制强制走 CPU 路径对比；板端固件不含 CUDA。
**上表是 v4.0 引擎时代的后端基准（v5.0 引擎未重测 CUDA）**；v5.0 的发布验收走 CPU 路径的
`pc_kv_suite` / `pc_check` 与板端实机，见 §7。

## 3. HF 格式权重（transformers）

```python
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

path = "weights/hf"
tok = AutoTokenizer.from_pretrained(path)
model = Qwen3ForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()

messages = [{"role": "user", "content": "你是谁？"}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=96, do_sample=False,
                     repetition_penalty=1.25, no_repeat_ngram_size=6,
                     pad_token_id=3, eos_token_id=[0, 2])
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
      .split("<|im_end|>")[0].strip())
# 我是 feng，一个由个人开发者 jiaheng 独立开发训练的 AI。
```

> chat template 已写进 `tokenizer_config.json`，`apply_chat_template` 开箱可用；
> 旧版 transformers 请把 `dtype=` 换成 `torch_dtype=`。
>
> `eos_token_id=[0, 2]` 同时覆盖 `<|endoftext|>` 和对话轮结束符 `<|im_end|>`；
> 解码要先保留控制符再按 `<|im_end|>` 截断，不能先用 `skip_special_tokens=True` 删掉标记。

不用 chat template 时，手写提示词的等价格式（板端与评测用的就是它）：

```
<|im_start|>user
你是谁？<|im_end|>
<|im_start|>assistant
```

## 4. 刷到 ESP32-S3

### 硬件要求

| 项目 | 要求 |
|---|---|
| 模块 | **ESP32-S3-WROOM-2-N32R16V**（32 MB Octal flash + 16 MB Octal PSRAM，1.8 V） |
| 为什么必须 WROOM-2 | 固件按 OPI flash / 1.8 V 构建；WROOM-1 等 Quad/3.3 V 模块会烧写或启动失败 |
| flash | 必须 32 MB：**只有前 16 MB 能被 mmap 直读**（NOR flash 24 位地址上限，与模块容量无关），模型放这里；tokenizer 分区在 16 MB 之后，用 `esp_partition_read` 读 |
| PSRAM | 必须 16 MB（8 MB 版放不下 2048 ctx 的 q2 KV，9.62 MB） |
| 串口 | **本机 5.0-embed 烧录/验收/对话实测用 COM6**（换机器以设备管理器为准）；旧记录里的 CH343 COM20、原生 USB-JTAG COM19 为历史。对话 115200 8N1，烧录 921600 |

### 发布固件配置

板端发布配置 = **q2 block8 KV / 2048 ctx**（`idf.py -DFENG_USE_Q2_KV=ON build`）。
不带该参数构建则是 int8 / 1024 ctx。v5.0 发布配置（**5.0-embed + 引擎 v5.0**）实测：

| 指标 | 结果 |
|---|---|
| 32 题矩阵 + 长文召回 | **27/27 + 1(自由) + 长文召回 4/4** |
| 算术子集（tool） | **21/21** |
| 工具 / 记忆 / 多轮 | **13/13 / 24/24 / 10/10** |
| 速度（decode-only，ctx 19–42） | **2.05–2.08 tok/s** |
| 固件体积 | **291,312 B**（v5.0 引擎，严格 C23；与 4.0 发布固件同字节数） |
| PC PPL-old（689 条） | **95.43**（上一版 4.0-embed 为 102.99） |

选 `v4/hybrid_B_embv5m12` 是最终板端扫描中唯一同时过 Q4 27/27 + 4/4 且长文 107 的最优候选；
长文 107/128 比 4.0-embed 的 108 少 1 题，**如实记录，不宣称超过旧板端长文**（详见 §7）。

### 分区偏移（与 `board/partitions.csv` 一致）

| 内容 | 偏移 |
|---|---|
| bootloader / 分区表 / 固件 | `0x0` / `0x8000` / `0x10000` |
| `model.bin`（14.93 MB，Q4 块64） | `0x110000` |
| `tokenizer.bin`（413 KB） | `0x1000000` |

### 烧录与对话

> 本机 5.0-embed 的烧录与板端验收全部走 **COM6**；旧记录里的 COM19/COM20 是历史端口。
> **不想装 ESP-IDF？** 直接下载 `feng-30m-v5.0-embed-firmware.zip`
> （预编译固件 + 模型 + 哈希清单，按上表偏移一次写完即可），跳过第 ① 步。

```powershell
# ① 编译固件（ESP-IDF v6.1.1；用预编译包可跳过）
cd board
$env:IDF_TOOLS_PATH = "<你的 IDF 工具链路径>"     # 本机路径见 scripts/local_paths.json
& "<esp-idf 路径>\export.ps1"
idf.py -DFENG_USE_Q2_KV=ON build                  # 发布配置：q2 / 2048 ctx

# ② 烧录固件
idf.py --port COM6 flash

# ③ 烧录模型与分词器（发布权重 5.0-embed）
python -m esptool --chip esp32s3 --port COM6 -b 921600 write_flash 0x110000  .\model_export_5.0-embed\model.bin
python -m esptool --chip esp32s3 --port COM6 -b 921600 write_flash 0x1000000 .\model_export_5.0-embed\tokenizer.bin

# ④ 串口对话与自检
python ..\scripts\esp32_chat.py  --port COM6 --question "你是谁？"
python ..\scripts\esp32_multi.py --port COM6                     # 多轮稳定性（默认每题 \reset）
python ..\scripts\esp32_memory.py --port COM6 --n 12             # 记忆 12 组
python ..\scripts\esp32_tool_test.py --port COM6                 # 时间/随机数/算式 13 项
python ..\scripts\esp32_enc_test.py COM6                         # GBK/UTF-8 双编码自检
```

> 预编译包 / 一键脚本：`flash.ps1 -Port COM6 -EspIdfPath "<esp-idf>" -ModelDir .\model_export_5.0-embed`
> 会把固件与 5.0-embed 的模型、分词器按分区表偏移一次烧完。

串口协议：发一行提问 → `<< 回复内容 >>END` 流式输出（`>>END` 行含上下文占用与 tok/s）；
开机自检会打印 mmap 带宽、双核 GEMV 加速比、tokenizer 自检（`你好` → id 5331）。
默认 **UTF-8 直通**；GBK 转码默认不编（`\gbk` 会提示），需要时用 `-DFENG_GBK=ON` 重编固件。
`\utf8` / `\stream N` / `\mem` / `\reset` / `\help` 始终可用。

## 5. 数据集

`datasets/` 里是**蒸馏数据集**（教师模型的输出与提示词），**不含原始预训练语料**。
v5.0 Release 包的 `datasets/` 含两份教师数据（对应仓库 `data/` 下的同名文件）：

| 文件 | 内容 |
|---|---|
| `v4_teacher.jsonl` | 旧教师（bonsai2-27b）蒸馏数据 **34,143 条**（36,916 条提示词中收 34,143 / 拒 2,773） |
| `qwen4_teacher.jsonl` | **v5 新增**：2026-12-16 用 Qwen4-35B-A3B-Uncensored 重生成的数据 **31,245 条**（36,916 条提示词中收 31,245 / 拒 5,671） |

说明：

- v5.0 的路线**同时用了这两份数据**：旧教师 34,143 + Qwen4 31,245 按 50/50 混合成
  `data/mix_oldnew_sft.jsonl`（73,910 条，不随包），再经 soup → 检索回放 → MLP 差量缩放得到 `v5/5.0`。
  「单独从 base 重训 Qwen4 未超过旧 4.0」仍是历史负结果，但混合路线被 v5.0 采用。
- Qwen4 的 **5,671 条拒答**留在仓库 `data/qwen4_rejects.jsonl`，不进 Release 包。
- **原始预训练语料不随包发布**：中文维基、firefly、sharegpt-zh、UltraChat、Orca-Math 等
  合计 4 GB+，且部分数据集许可不明确；由它们编译出的 `aux_sft.jsonl` 等同样不进包。
  需要时按仓库 `scripts/` 里的处理脚本自行下载重建。
- **本地脚本生成的补丁数据也不进包**：v3.5 多轮、v3.6 日常补丁/运算/推荐修复等由
  `scripts/v3_5_build_multiturn.py`、`scripts/v3_6_build_daily_patch.py`、`scripts/v3_6_build_drill.py`
  按固定随机种子生成，可完全复现。
- 教师输出基于 Apache-2.0 许可的教师模型生成，随本项目以 Apache-2.0 提供。
- 自行下载公开语料时请遵守各自许可：中文维基 CC-BY-SA-3.0、Dolly-15k CC-BY-SA-3.0、
  UltraChat-200k MIT、Orca-Math-200k MIT；firefly 与 evol-instruct 以其官方页面为准。

v1–v3 时代的包内文件（历史，v5.0 包内已不含）：

| 文件 | 内容 |
|---|---|
| `teacher_distill.jsonl` | v1 教师（Qwen3.5-0.8B 微调版）生成的 12,000 条回答（`tokens` 合计 1.61M） |
| `teacher_prompts.jsonl`、`teacher_prompts_12k.jsonl` | v1 教师使用的提示词集 |
| `planA_prompts.jsonl`、`planA_prompts_v2.jsonl` | v2/v3 教师提示词，共 1,408 条请求（含 20 组多轮对话） |
| `planA_teacher.jsonl`、`planA_teacher_v2.jsonl`、`planA_teacher_partial.jsonl` | v2/v3 教师（bonsai2-27b）返回的行为数据 |

## 6. 复现训练（可选）

完整链条、超参与版本对比见 [`v4-pipeline.md`](v4-pipeline.md)、[`CHANGELOG.md`](CHANGELOG.md)、
[`COMPARISON.md`](COMPARISON.md)、[`DELIVERY.md`](DELIVERY.md)。**当前 v5.0 的链路**：
Qwen4 重生成 → 旧教师 50/50 混合 → soup（旧 4.0 × 0.75 + 混合候选 × 0.25）→ 检索回放 →
MLP 差量缩放 `v4/mlp_a1.5` → `v5/5.0` → embedding 混合 `v4/hybrid_B_embv5m12` →
导出 `board/model_export_5.0-embed`。

下面两段是 v3 时代的**历史命令**（`archive/…` 目录已删，仅作训练方法参考）：

```powershell
python scripts\v3_build_stages.py                                   # 渐进长文数据 4k→32k
python scripts\v3_train.py                                          # 训练（从 v2 权重出发）
python scripts\v3_pack_sft.py ; python scripts\v3_polish.py         # 8k 长上下文对话微调
python scripts\v3_build_retrieval.py ; python scripts\v3_retrieval_sft.py   # 合成检索 SFT
python scripts\eval_planA_scope.py archive/v3\retr_sft\ctx32768\final eval\v3_scope.json
python scripts\eval_longctx.py --model archive/v3\retr_sft\ctx32768\final --ctx 4096,8192,16384,32768
```

v3.5 / v3.6 及其后的补丁链条：

```powershell
python scripts\v3_5_build_multiturn.py --out archive/v3_5d\mt_convs.jsonl --n 2600     # 多轮对话数据
python scripts\v3_6_build_daily_patch.py --out archive/v3_6a\daily_patch.jsonl          # 592 条日常补丁
python scripts\v3_6_build_drill.py --out archive/v3_6e\drill.jsonl                      # 运算/细节打磨
python scripts\v3_6_sft_patch.py --init <起点> --patch archive/v3_6e\drill.jsonl `
  --mt archive/v3_5d\mt_convs.jsonl --mt-n 400 --identity-n 150 --out <输出> --epochs 8 --lr 1e-4
python scripts\eval_longctx_many.py --models "<输出>" --n 32 --neg-n 16          # 检索回归
```

脚本不写死路径：根目录按脚本位置推导，外部依赖用环境变量或 `scripts/local_paths.json` 指定，
自检命令 `python scripts/paths.py`。训练需要 16 GB 显存的 CUDA 卡（32k 阶段峰值 10.28 GiB）；
v1 语料脚本已随 v1 归档，重建 v2/v3 数据需要 `FENG_DATA_DIR`（见 [配置](README.md#配置)）。

## 7. 评测表现

### PC（v5.0，贪心解码；脚本与结果 JSON 都在仓库里）

| 项目 | v3.19 | 4.0（历史） | **5.0（当前，`v5/5.0`）** | 5.0 出处 |
|---|---|---|---|---|
| 留出 30 题（开发集，strict-v7） | 17/30 | 18/30 | 18/30 | `eval/mlp_a1.5_h1.json` |
| 留出第二套（v4 起用于选型） | 15/30 | 16/30 | 16/30 | `eval/mlp_a1.5_h2.json` |
| 日常对话探针（42 题） | **42/42** | 40/42（见下） | 40/42（见下） | `eval/mlp_a1.5_probe.json` |
| 范围内 18 题 | 10/10 | 10/10 | 10/10 | `eval/mlp_a1.5_scope.json` |
| 身份（12 题） | 12/12 | 12/12 | 12/12 | `eval/mlp_a1.5_identity.json` |
| 冻结留出 200 题 | —（基线 83/200） | 92/200 | **94/200** | `eval/mlp_a1.5_heldout200.json` |
| 针检索（每长度 32 题，token 精确） | 106/128 | 103/128 | **106/128** | `eval/longctx32_mlp_a1.5.json` |
| 　└ 4k / 8k / 16k / 32k | — | 27 / 30 / 26 / 20 | **28 / 31 / 27 / 20** | 同上 |
| 「文中没有」拒答 | 62/64 | **64/64** | 64/64 | 同上（`neg_hit`/`neg_n`） |
| **七项合计** | — | 291 | **296** | — |
| 旧 val PPL（oldteacher 689 条） | — | 51.1990 | **50.7660** | `eval/ppl_mlp_a1.5_oldval.json` |
| 新 val PPL（newval 633 条） | — | 82.5458 | **79.2894** | `eval/ppl_mlp_a1.5_newval.json` |
| 记忆 24 题 | 23/24 | 未重测 | 未重测 | `eval/v3_19pc4_memory24.json` |
| 标准英文基准（0-shot） | SciQ 71.00/73.80、PIQA 54.52/53.37 | SciQ 70.80/71.20、PIQA 54.03/54.19 | 未重跑（沿用 4.0 口径） | `eval/lm_eval_v4_pn5_*.json` |

> **v5 相对旧 PC 4.0**：七项合计 **291 → 296**（+5）；heldout200 92 → **94**；长文 103 → **106**
> （四档 28/31/27/20 均不低于 4.0 的 27/30/26/20）；两套 val PPL 都更好（50.766 / 79.289）；
> h1/h2、探针、范围、身份、拒答全部持平。旧 4.0 的数字与证据：
> `eval/h1_patch_name_e5_lr5e-6.json`、`eval/h2_patch_name_e5_lr5e-6.json`、`eval/chat_probe_v4_pn5.json`、
> `eval/v4_scope_pn5.json`、`eval/longctx32_v4final.json`、`eval/ppl_v4_pn5.json`、`eval/ppl_old_pc_newval.json`。
>
> **探针那 2 题**：一条是判分误判（「我很伤心」答的是「我在呢。难过的时候不用自己扛着。」，
> 判分只找「伤心」）；另一条是**真的算错**——「2+3等于几」答成 6。后者是**故意放弃**的：
> v3.14 起训练数据不再含纯算式，算术由 `feng_calc` tool 确定性作答，探针脚本不经过 tool
> 才照得出来。全部 10 个 v4 版本都是这两条，v5 沿用。
>
> 标准基准**只留 SciQ / PIQA 两项**：ARC / HellaSwag / OpenBookQA / Winogrande / BoolQ /
> SciCloze 在 30M 中文模型上全部贴随机线、测不出差异，已从套件删除（CHANGELOG v3.20 评测节）。
> v5.0 没有重跑标准英文基准，上表 4.0 的 SciQ 70.80/71.20、PIQA 54.03/54.19 仅作历史参考
> （4.0 相对 v3.19 四项英文分退了三项：SciQ acc −0.20、SciQ acc_norm −2.60、PIQA acc −0.49，
> 只有 PIQA acc_norm +0.82）。
>
> **留出 200 题**：冻结留出集只用于发版对比，禁止训练/调参；4.0 基线 92/200 → v5 **94/200**。
> 4.0 的 92/200 相对 v3.19 的 83/200 在 McNemar p=0.16，方向有利但不显著。

### ESP32（**引擎 v5.0 + 权重 5.0-embed** + q2 / 2048）

> 5.0-embed 由 `v4/hybrid_B_embv5m12` 导出：底座 `v4/4.0-20261018B/ctx32768/final` 的全部非
> embedding 权重 + tied embedding/lm_head 换成 `0.88 × v4/base_v319b6_deq + 0.12 × v4/mlp_a1.5`。
> 上一版 **4.0-embed**（测试版 `4.0-20261018H`，2026-10-18）为历史/对照基线；
> 候选扫描（m2/m5/m8/m10/m12/m15、非 embedding 差量 a0.10/a0.20）见 `docs/board-qat-5.0.md`。

| 项目 | 4.0-embed（历史） | **5.0-embed（当前）** | 5.0 出处 |
|---|---|---|---|
| 32 题矩阵 + 长文召回 | 27/27 + 4/4 | **27/27 + 1(自由) + 长文召回 4/4** | `logs/pc_kv_suite32_5try_embv5m12.txt`、`logs/check_all_v5_skipdocs.log` |
| 算术子集（tool） | 21/21 | **21/21** | `logs/check_all_v5_skipdocs.log` |
| tool 专项 / 记忆 / 多轮 | 13/13 / 24/24 / 10/10 | **13/13 / 24/24 / 10/10** | `logs/board_tools_v5.txt`、`logs/board_memory_24_v5.txt`、`logs/board_multi_v5.txt` |
| 速度（decode-only） | 2.05–2.08 tok/s（ctx 19–44） | **2.05–2.08 tok/s**（ctx 19–42） | `logs/board_speed_v5_hello.txt`、`logs/board_speed_v5_spring.txt` |
| PPL（v4_val / 689 条） | 102.99 | **95.43** | `eval/ppl_board5_embv5m12.json` |
| 留出 h1 / h2 | 19/30 · 15/30 | 19/30 · 15/30 | `eval/h1_board5_embv5m12.json`、`eval/h2_board5_embv5m12.json` |
| 冻结留出 200 题 | 85/200 | **86/200** | `eval/heldout200_board5_embv5m12.json` |
| 长文（4k/8k/16k/32k） | 108（29/28/27/24） | **107（28/28/26/25）** | `eval/longctx32_v4_hybrid_B_embv5m12.json` |
| 多轮回归（PC 模拟固件） | 7/10 · 8/12 · 9/10 | **8/10 · 11/12 · 9/10** | `logs/mt_suite_embv5m12.txt` |

**怎么读 5.0-embed 对 4.0-embed**：Q4 32 题矩阵、算术、pc_check、h1/h2 与固件体积持平；
PC PPL-old 从 102.99 降到 **95.43**（-7.56）是换权重的主要收益；**长文从 108 降到 107（-1）**，
不宣称长文超过旧板端。h1/h2 持平（19/30、15/30）；heldout200 见上表。
4.0-embed 的完整历史数字见 `docs/CHANGELOG.md` 的 4.0-embed 节与 `docs/board-qat.md`。

## 8. 已知限制

- **30M 容量上限**：没覆盖到的自由问答会答偏或编造；复杂推理与专业领域不可靠。
- **板端上下文 2048（q2 KV）**；32k 仅在离线 PC 验证路径可用。
- **板端 prefill 是 O(n²)**：≈800 tokens 输入要 ~291 s；交互输入建议 ≤150 tokens，
  长文/批量任务用离线 PC 验证版。
- **两个权重不能互换**：`v5/5.0` 直接做 Q4 导出只有 22/27 + 4/4（不是发布权重）；
  板端发布权重是单独选型导出的 5.0-embed（源 `v4/hybrid_B_embv5m12`）。
  两者指标不能互代：PC `v5/5.0` 的 PPL-old 50.77、长文 106/128；5.0-embed 的 PC 口径是
  PPL-old 95.43、长文 107/128、h1 19/30、h2 15/30。
- **5.0-embed 的长文 107/128 比 4.0-embed 的 108 少 1 题**：交易是 PPL 102.99 → 95.43、
  其余持平；不宣称板端长文超过上一版。
- **多轮「你我分辨」是 4.0 以来已知的容量硬边界**：连续多轮会串名，板端用记忆 tool 绕过；
  v5.0 没有针对它做新训练，不能视为已修复。
- **记忆只覆盖可枚举句式**：`\reset` / `\mem clear` / 写满会清空；板端写 NVS，断电重启仍在；离线 PC `pc_chat` 仍只在 RAM。
- **板端时间靠宿主对时**：串口脚本会自动发 `\settime`；不跑脚本时要手动发一次。
- **tool 只在带 tool 的运行时里**：板端固件 / 离线 PC C++ 引擎 / Python 脚本；GGUF 自 v3.14 起不再发行。
- 量化抗性对权重回插极敏感（掺 20% 旧权重就掉点）：改板端行为要走
  「补数据 + 权重/KV 双 QAT」链路（CHANGELOG v3.10/v3.11）。
- 32k 负样本拒答在 v3.19 是 62/64；v4.0 通过"负样本带诱饵、与评估同分布"的检索回放
  做到 **64/64**（CHANGELOG v4.0 §4d）；但按 token 精确重测，32k 命中是 20/32
  （v3.19 为 24/32），仍是容量边界。旧脚本的 110/128、32k 28/32 因为输入偏短已作废。
  v5.0 PC 长文 106/128、5.0-embed 107/128，32k 档均为 20/32。

## 9. 常见问题（FAQ）

**串口乱码？** 发布固件默认 **UTF-8 直通**，先把终端/串口工具设成 UTF-8；仍乱码时跑
`python ..\scripts\esp32_enc_test.py COM6` 确认。需要 GBK（老式 ANSI 终端）时用
`idf.py -DFENG_GBK=ON build` 重编，之后 `\gbk` / `\utf8` 才可切换。
开机横幅是纯 ASCII，任何编码下都不该乱码。

**烧录失败 / 端口占用？** 关闭 monitor/其他串口程序；本机用 **COM6**（旧记录里的 CH343 COM20、原生 USB-JTAG COM19 是历史）；
烧录用 921600，对话用 115200。`esptool` 报 port busy 时换 USB 口或重新插拔。

**时间 tool 说"还没对上网络时间"？** 属预期：板子没有 RTC。跑一次
`python ..\scripts\esp32_chat.py --port COM6 --question "你好"`（脚本会自动对时），
或手动发 `\settime <unix秒>`。

**算术为什么不由模型算？** 30M 模型算不可靠，v3.14 起算式/时间/随机数交给引擎 tool
（0.5 s、100% 正确）；模型只负责对话。GGUF 路径没有 tool，所以不再发行。

**为什么换了板端权重矩阵分数掉？** 引擎要 Q4 格式的板端权重（当前是 5.0-embed，源 `v4/hybrid_B_embv5m12`）；
PC 的 `v5/5.0` 直接导进引擎只有 22/27，两个权重不能互换。

**5.0-embed 比 4.0-embed 强在哪？换板端权重会掉分吗？** 板端发布权重选 `v4/hybrid_B_embv5m12`：
PPL-old 102.99 → 95.43、h1/h2 持平（19/30、15/30）、Q4 32 题矩阵 27/27 + 1(自由) + 召回 4/4 保持通过；
**长文 108 → 107 少 1 题**。收益是 PPL（语言建模质量）明显更好，不是全面超越。
不要拿 4.0-embed 或 PC 权重的导出替代 5.0-embed 烧录。

**记忆会丢吗？** 板端记忆写在 NVS，断电/重启后仍在；
`\reset`、`\mem clear` 或上下文写满自动开新对话时会清空（同时擦掉持久化副本）。
`\mem` 可以随时查看当前记住的事实。PC `pc_chat` 的记忆仍只在 RAM。

**能上 32k 上下文吗？** 板端不能：2048 ctx 的 q2 KV 已占 9.62 MB PSRAM，
32k 需要约 150 MB，超出硬件。32k 只在离线 PC 验证路径可用。

**固件多大？可以塞更多功能吗？** 当前 291,312 B（v5.0 引擎，与 4.0 发布固件同字节数），
app 分区 1 MB（还剩 72%）。新增非热点模块用 `-Os`、热点保持 `-O2`；
引擎约定见 [AGENTS.md](../AGENTS.md) 的 C23 条款。

## 10. 许可证

代码与权重均为 **Apache-2.0**（见 `LICENSE`）。本项目为个人项目，
与任何模型厂商无隶属或背书关系。
