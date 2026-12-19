---
language:
- zh
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
tags:
- esp32
- edge-ai
- tiny-llm
- on-device
- embedded
- chinese
- qwen3
---

# feng-30m v5.0

> **项目主页 / 源码仓库**
>
> - **GitHub**：<https://github.com/jiaheng0815/feng-30m>
> - **Gitee（国内镜像）**：<https://gitee.com/fengjiaheng123/feng-30m>
>
> 全部代码、训练脚本、评测记录与失败尝试都在里面；本页只是模型权重与模型卡。

**29.43M 参数的中文对话模型，可以完全离线跑在 ESP32-S3（32MB flash / 16MB PSRAM）上。**

An open-source 29.43M-parameter Chinese chat model that runs **fully offline on a
microcontroller** — Q4 weights streamed from flash via mmap, q2 KV cache in PSRAM, on a
240 MHz dual-core ESP32-S3. **v5.0** is the current release: its PC weights improve on
v4.0 (七项合计 291 → 296), and its ESP32 weights (`5.0-embed`) are re-derived from the
same tuning line while keeping the same 14.93 MB on-flash size.

> **从零训练，不是任何模型的微调。** 采用 Qwen3 的网络结构，但基础权重、词表、训练数据
> 全部自建；数据以教师蒸馏为主。v5.0 在 v4.0 的基础上，混入了新一轮 Qwen4 教师数据并做了
> 权重调优（见下文「v5.0 怎么来的」）。
> Trained **from scratch** (Qwen3 *architecture*, but our own weights / tokenizer /
> data). Not a fine-tune of any existing model.

**下载**：[Hugging Face](https://huggingface.co/jiaheng0815/feng-30m) ·
[ModelScope 魔搭](https://www.modelscope.cn/models/jiaheng0815/feng-30m)（国内） ·
[GitHub](https://github.com/jiaheng0815/feng-30m) ·
[Gitee](https://gitee.com/fengjiaheng123/feng-30m)（国内镜像）

- 当前发布版本：**v5.0**（tag `v5.0`）
  - **PC 权重 `v5/5.0/`**：HF 格式 fp32 safetensors + tokenizer + chat template。
  - **ESP32 权重 5.0-embed**（`board/model_export_5.0-embed/`）：Q4 权重 + tokenizer + 对拍基准。
  - **引擎 v5.0**：严格 C23、四个 tool；发布固件 **291,312 B**。
- 上一正式版本是 **v4.0**（`4.0-embed` + v4.0 引擎）；更早的 v1/v2/v3 只留历史记录。
- 文档：[使用说明](https://github.com/jiaheng0815/feng-30m/blob/main/docs/USAGE.md) ·
  [版本演进](https://github.com/jiaheng0815/feng-30m/blob/main/docs/CHANGELOG.md) ·
  [5.0-embed 发布记录](https://github.com/jiaheng0815/feng-30m/blob/main/docs/board-qat-5.0.md) ·
  [4.0-embed 发布记录（历史）](https://github.com/jiaheng0815/feng-30m/blob/main/docs/board-qat.md) ·
  [固件工程](https://github.com/jiaheng0815/feng-30m/blob/main/docs/esp32-firmware.md)

---

## 这一版改了什么（v4.0 → v5.0）

- **PC 权重 `v5/5.0/` = `v4/mlp_a1.5` 的发布副本**（没有另起炉灶重训）：
  旧 PC 4.0 ×0.75 + Qwen4 混合数据候选 `v4/mix_patch` ×0.25 做 soup 得到 A；
  对 A 做 2 epoch 检索回放得到 B；最终取 `A + 1.5×(B−A)`，**只改 `.mlp.` 权重**。
  PC 七项合计 **291 → 296**：heldout200 92→94、长文 103→106/128，h1/h2/探针/范围/身份持平；
  两个 val 的 PPL 都变好（见下表）。
- **新 Qwen4 教师数据**：本地 Qwen4-35B-A3B-Uncensored 重生成 36,916 条提示词，
  31,245 收 / 5,671 拒；与旧教师数据 50/50 混合成 73,910 条 `data/mix_oldnew_sft.jsonl`，
  用于上面的 `v4/mix_patch` 候选。**单独从 base 重训 Qwen4 是负结果**（没有超过旧 4.0），
  但「旧 4.0×0.75 + mix 候选×0.25」的 soup 路线成了 v5.0 采用的路线。
- **ESP32 权重 5.0-embed**（`v4/hybrid_B_embv5m12`）：保留 `4.0-20261018B` 的全部非
  embedding 权重，tied embedding/lm_head 换成
  `0.88 × v4/base_v319b6_deq + 0.12 × v4/mlp_a1.5`（w=12% 是板端扫描选出的档位）。
  相对 4.0-embed：PPL **102.99 → 95.43**、h1 19/30 与 h2 15/30 持平、
  Q4 32 题矩阵保持 27/27 + 1(自由) + 长文召回 4/4；长文 108 → **107/128**（少 1 题，
  如实记录，**不宣称超过旧板端的长文**）。

---

## 实测能力

### PC（fp32，RTX 5060 Ti 16GB / i7-12700KF）

| 评测 | 旧 PC 4.0 `v4/patch_name_e5_lr5e-6` | **v5.0 `v5/5.0`** |
|---|---:|---:|
| 留出第一套 h1 | 18/30 | 18/30 |
| 留出第二套 h2 | 16/30 | 16/30 |
| 日常对话探针 42 题 | 40/42 | 40/42 |
| 范围 scope | 10/10 | 10/10 |
| 身份专项 12 题 | 12/12 | 12/12 |
| heldout200 | 92/200 | **94/200** |
| 长文 4k/8k/16k/32k | 27/30/26/20 = 103/128 | **28/31/27/20 = 106/128** |
| 长文「文中没有」拒答 | 64/64 | 64/64 |
| **七项合计** | **291** | **296** |
| PPL oldval（旧 689 条） | 51.1990 | **50.7660** |
| PPL newval（新 633 条） | 82.5458 | **79.2894** |

> 七项合计 = h1 + h2 + probe + scope + identity + heldout200 + longctx，只用于本轮调优的
> 横向比较。两套 val 不可直接互比：oldval 是 `data/v4_val.oldteacher_20261017.jsonl`（689 条），
> newval 是 `data/v4_val.jsonl`（633 条）。
> 证据：`eval/longctx32_mlp_a1.5.json`、`eval/mlp_a1.5_h1.json`、`eval/mlp_a1.5_h2.json`、
> `eval/mlp_a1.5_probe.json`、`eval/mlp_a1.5_scope.json`、`eval/mlp_a1.5_identity.json`、
> `eval/mlp_a1.5_heldout200.json`、`eval/ppl_mlp_a1.5_oldval.json`、`eval/ppl_mlp_a1.5_newval.json`。

### ESP32（5.0-embed：Q4 权重 + q2 KV / 2048 上下文 / 9.62 MB PSRAM）

| 评测 | 4.0-embed（旧） | **5.0-embed** |
|---|---:|---:|
| Q4 32 题矩阵 + 长文召回 | 27/27 + 4/4 | **27/27 + 1(自由) + 长文召回 4/4** |
| Q4 算术 | 21/21 | 21/21 |
| `pc_check` 对拍 | MATCH | MATCH |
| PC PPL-old（689 条） | 102.998053 | **95.434498** |
| h1 / h2 | 19/30 / 15/30 | 19/30 / 15/30 |
| heldout200 | 85/200 | **86/200** |
| 长文 4k/8k/16k/32k | 29/28/27/24 = 108/128 | **28/28/26/25 = 107/128** |
| mt-suite raw / mem12 / seq | 7/10 / 8/12 / 9/10 | **8/10 / 11/12 / 9/10** |
| 板端 tool / memory / multi | 13/13 / 24/24 / 10/10 | **13/13 / 24/24 / 10/10** |
| 生成速度（decode-only） | 2.05–2.08 tok/s | **2.05–2.08 tok/s**（ctx 19–42，与 4.0 持平） |
| 固件 | 291,312 B | 291,312 B |

> 5.0-embed 的 longctx 107 比 4.0-embed 的 108 少 1 题；换来的是 PPL 102.99→95.43（好 7.56）、
> h1/h2 持平、heldout200 85→86、mt-suite 三项均不低于旧版。Q4 32 题矩阵、Q4 算术 21/21 与 `pc_check`
> （n=16384，max|diff|=1.5036 ≤ 3.50，mean|diff|=0.57912，argmax 5331 = ref 5331，MATCH）由
> `tools/check_all.py --skip-docs --require-model` 在发布目录实跑通过（模型侧 6/6 PASS，
> `logs/check_all_v5_skipdocs.log`）；Q4 矩阵是 PC 端对 Q4 导出的口径（候选日志
> `logs/pc_kv_suite32_5try_embv5m12.txt`），板端 tool/记忆/多轮是另一套实机验收。
> 板端速度（decode-only，COM6）：「你好」ctx 19/2048 **2.08 tok/s**（481 ms/token，prefill 3381 ms /
> decode 3847 ms，gen 8）；「用三句话描述春天。」ctx 42/2048 **2.05 tok/s**（488 ms/token，
> prefill 5214 ms / decode 12690 ms，gen 26）；与 4.0-embed 的 2.05–2.08 持平，不称更快。
> 选 m12 是最终板端扫描中唯一同时过 Q4 27/27+4/4 且长文 107 的最优候选；
> 选型过程与失败档位见 [docs/board-qat-5.0.md](https://github.com/jiaheng0815/feng-30m/blob/main/docs/board-qat-5.0.md)。

**英文标准基准**：v5.0 没有复测 SciQ / PIQA（4.0 的结果为 SciQ 70.80 / PIQA 54.19，
见 `v4/base/MODEL_CARD.md`）；这两项不影响中文对话与板端验收。

---

## 模型规格

| 项目 | 值 |
|---|---|
| 参数量 | **29.43M** |
| 架构 | Qwen3（`Qwen3ForCausalLM`） |
| 层数 / 宽度 | 11 层 / hidden 448 |
| 注意力 | 7 头 MHA（7 KV 头）/ head_dim 64 |
| FFN | 896（SiLU） |
| 词表 | **16,384**（自训 tokenizer，tied embedding） |
| 位置编码 | RoPE，`rope_theta = 1e6` |
| 最大上下文 | 32,768（板端部署为 2,048） |
| PC 权重精度 | fp32 safetensors（`v5/5.0/model.safetensors`，117,730,056 B） |
| 板端权重精度 | Q4 block-64（`board/model_export_5.0-embed/model.bin`，15,659,904 B） |

---

## 快速开始

```python
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

tok = AutoTokenizer.from_pretrained("v5/5.0")  # 或上传后的 "jiaheng0815/feng-30m"
model = Qwen3ForCausalLM.from_pretrained(
    "v5/5.0", dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

ids = tok.apply_chat_template([{"role": "user", "content": "你是谁？"}],
                              tokenize=False, add_generation_prompt=True)
ids = torch.tensor([tok(ids, add_special_tokens=False)["input_ids"]], device="cuda")
out = model.generate(ids, max_new_tokens=96, do_sample=False,
                     repetition_penalty=1.25, no_repeat_ngram_size=6,
                     pad_token_id=3, eos_token_id=[0, 2])
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
      .split("<|im_end|>")[0].strip())
```

> 采样器建议直接用**贪心 + `repetition_penalty=1.25` + `no_repeat_ngram_size=6`**——
> 评测与板端共用这套解码参数，**换成别的参数输出会明显变差**。
> 若只做短回答评测，用贪心、不加重复惩罚也可以（`h1`/`h2` 口径）。
>
> `eos_token_id=[0, 2]` 同时覆盖 `<|endoftext|>` 和对话轮结束符 `<|im_end|>`；
> 解码时先保留控制符再截断，若先 `skip_special_tokens=True` 会删掉标记，下一轮输出会混进答案。

## ESP32 部署

板端用的不是这份 fp32 权重，而是 **5.0-embed 的 Q4 导出**：

```
board/model_export_5.0-embed/
├── model.bin          Q4 权重，15,659,904 B，烧到 0x110000
├── tokenizer.bin      423,154 B，烧到 0x1000000
├── ref_logits.bin     65,536 B，pc_check 对拍基准
├── ref_ids.json
└── export_info.json   ctx 2048 / keep 200 / q4 / quantize_embedding true
```

```powershell
# 发布配置：q2 KV / 2048 上下文；必须在 PowerShell 里跑（ESP-IDF 拒绝 Git Bash / MSYS）
idf.py -DFENG_USE_Q2_KV=ON build
# 烧录用三处偏移：bootloader/app 见 board/build，模型 0x110000、tokenizer 0x1000000
```

完整烧录与验收步骤见 [docs/USAGE.md](https://github.com/jiaheng0815/feng-30m/blob/main/docs/USAGE.md)；
权重哈希与恢复步骤见 [docs/RELEASE.md](https://github.com/jiaheng0815/feng-30m/blob/main/docs/RELEASE.md)。
`board/model_export_5.0-embed/export_info.json` 记录了导出参数与 `model_sha256`，
重新导出后应与 `weights/manifest.json` 一致。

---

## v5.0 怎么来的

一句话：**v4.0 的 PC 4.0 与新的 Qwen4 混合数据候选做 soup，再做检索回放，最后只沿 MLP
差量放大 1.5 倍**；板端则是把 `4.0-20261018B` 的非 embedding 权重与 0.88/0.12 混合的
embedding 组合成 5.0-embed。完整过程（含失败尝试）在
[CHANGELOG 2026-12-16 两节](https://github.com/jiaheng0815/feng-30m/blob/main/docs/CHANGELOG.md)。

1. **教师数据**：旧教师 `data/v4_teacher.jsonl` 34,143 条（20,624,422 B）；新教师
   `data/qwen4_teacher.jsonl` 31,245 收 / `data/qwen4_rejects.jsonl` 5,671 拒
   （Qwen4-35B-A3B-Uncensored，36,916 条提示词全覆盖）；50/50 混合为
   `data/mix_oldnew_sft.jsonl` 73,910 条（44,629,129 B）。
2. **Qwen4 候选**：从 `v4/base` 用混合数据重训 `v4/mix_sft` → 检索回放 `v4/mix_retr` →
   名字补丁 `v4/mix_patch`。单独评测合计 278，不如旧 PC 4.0 的 291（负结果，不直接采用）。
3. **soup → 回放 → MLP 差量**：
   A = `0.75 × 旧 PC 4.0 + 0.25 × v4/mix_patch`（`v4/soup_old75_mix25`，合计 290）；
   B = 对 A 做 2 epoch 标准检索回放（`v4/soup_old75_mix25_retr/ctx32768/final`）；
   v5 PC = `A + 1.5 × (B − A)`，只改 `.mlp.` 权重 → `v4/mlp_a1.5` → 发布副本 `v5/5.0/`。
   α 扫描中 1.5 合计最高（296），长文四档均不低于旧 4.0，heldout +2 保持。
4. **板端 5.0-embed**：`v4/hybrid_B_embv5m12` =
   `v4/4.0-20261018B/ctx32768/final` 的全部非 embedding 权重 +
   tied embedding/lm_head `0.88 × v4/base_v319b6_deq + 0.12 × v4/mlp_a1.5`。
   embedding 混合比例扫了 2/5/8/10/12/15%：m5、m8 的 Q4 翻译失败，m15 的长文召回 25% 失败；
   m10（longctx 106、PPL 96.60、heldout 87）与 m12（longctx 107、PPL 95.43）都过 Q4
   27/27+4/4，最终取 m12。非 embedding 方向的小差量（a0.10 / a0.20）都停在 27/27+3/4、长文 106，
   未采用；a0.30 取消。
5. **发布**：PC 侧 `v5/5.0/` 与板端 `board/model_export_5.0-embed/` 分别验证后冻结；
   哈希、备份与复现命令见 [docs/RELEASE.md](https://github.com/jiaheng0815/feng-30m/blob/main/docs/RELEASE.md)。

---

## 已知限制

**请先读这一段再决定要不要用。**

- **不是通用大模型**：29.43M 参数、16k 词表。常识面窄，复杂推理、代码、数学都做不了
  （板端算术走 tool，不走模型）。
- **板端慢**：4.0-embed 的实测为 2.05–2.08 tok/s（decode-only，ctx 19–44，硬复位）；
  v5.0 板端速度以最终实测为准。适合短对话，不适合长文生成。
- **长文不是「随便多长都行」**：PC 长文 106/128，32k 单档 20/32；板端 5.0-embed 107/128
  （32k 25/32）。长文靠专项训练，超出训练分布会退化。
- **板端上下文 2048**：受 PSRAM 限制（q2 KV 9.62 MB）；32k 在板端内存上不可能。
- **多轮「你我分辨」是 4.0 以来已知的容量硬边界**：连续多轮会串名，板端用记忆 tool 绕过；
  v5.0 的改动集中在权重调优与板端导出，没有针对它做新训练，不能视为已修复。
- **英文能力弱**：v5.0 未复测英文基准；4.0 的 SciQ 70.80 / PIQA 54.19 仅略高于随机线。
- **会编造具体专名**：推荐书 / 电影可能给出不存在的名字——这是 30M 参数的知识密度问题，
  不是 v5.0 引入的。
- **Q4 量化有损**：板端 5.0-embed 不是 PC `v5/5.0/` 的简单量化；两者是分别选型与导出的
  权重（PC 权重直接导出的 Q4 在 4.0 上就明显退化）。PC 指标不能直接当板端指标用。

## 训练方式与数据来源

- **从零训练**：v2 的 1.5B token 中文预训练 → SFT → v3 渐进长上下文与合成检索 SFT →
  v4.0 全参 SFT（34,143 条旧教师蒸馏数据 + 检索回放 + 名字补丁）→ v5.0 的混合数据候选、
  soup 与 MLP 差量调优。教师：v4.0 线使用 27B 的 Swift Bonsai 2（UkisAI / NInfer）；
  v5.0 另用本地 Qwen4-35B-A3B-Uncensored 重生成 31,245 条数据。
- 数据 = **自制中文提示词 + 教师输出**（蒸馏），没有使用第三方对话数据集的原答案。
- 训练硬件：单张 RTX 5060 Ti 16GB；板端：ESP32-S3-WROOM-2-N32R16V。
- 更多：[docs/CHANGELOG.md](https://github.com/jiaheng0815/feng-30m/blob/main/docs/CHANGELOG.md)（按时间倒序，失败尝试也保留）、
  [docs/board-qat-5.0.md](https://github.com/jiaheng0815/feng-30m/blob/main/docs/board-qat-5.0.md)。

## 许可证与致谢

- 代码与权重均为 **Apache-2.0**（`LICENSE`）。
- 感谢 [UkisAI](https://github.com/CraneBW/ninfer-ternary-bonsai-ada) 提供 v4.0 线的教师模型
  （Swift Bonsai 2 / NInfer 引擎）。
- 词表、架构实现、C23 推理引擎、ESP32 固件均为本项目自建。
