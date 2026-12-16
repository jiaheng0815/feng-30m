# 发布产物与备份（RELEASE）

> **一句话**：权重不进 git（14 GB），但**哈希和恢复步骤必须进**。
> 没有这份文档，换台机器或硬盘坏掉之后，项目就只剩推理代码——模型没了，
> 而且无法判断手上那份是不是当初发布的那份。

本文件对应 **v5.0**（2026-12-16，tag `v5.0`）。当前发布 = **PC 权重 `v5/5.0/`** +
**ESP32 权重 5.0-embed**（`board/model_export_5.0-embed/`）+ **v5.0 引擎**（严格 C23，四个 tool）。
上一版 4.0 的产物（`4.0-embed`、PC 4.0 `v4/patch_name_e5_lr5e-6`）仍在 `dist/` 与 Release 里，
下文只在明确标注「历史」处引用。

## 1. 什么是「发布产物」

| 产物 | 路径 | 大小 | 用途 |
|---|---|---:|---|
| ESP32 发布权重 | `board/model_export_5.0-embed/model.bin` | 15,659,904 B | 板端烧 `0x110000` |
| 词表 | `board/model_export_5.0-embed/tokenizer.bin` | 423,154 B | 板端烧 `0x1000000` |
| 对拍基准 | `board/model_export_5.0-embed/ref_logits.bin` | 65,536 B | `check_all` 的 `pc_check` 项 |
| PC 发布权重 | `v5/5.0/model.safetensors` | 117,730,056 B | transformers 直接加载；复现调优/评测 |
| 板端固件 | `board/build/feng_30m.bin` | 291,312 B | v5.0 引擎；烧 `0x10000` |

`board/model_export_5.0-embed/` 里还有 `ref_ids.json`（对拍输入 ids）与 `export_info.json`
（导出参数：`model` = `v4\hybrid_B_embv5m12`，ctx 2048、keep 200、q4、quantize_embedding true）。
`v5/5.0/` 的其余文件：`config.json`、`generation_config.json`、`tokenizer_config.json`、
`tokenizer.json`（1,240,108 B）、`chat_template.jinja`。

权威清单在 [`weights/manifest.json`](../weights/manifest.json)（含 sha256、字节数、角色）。
校验：

```bash
python tools/verify_weights.py            # 缺文件只警告（干净 clone 的正常状态）
python tools/verify_weights.py --strict   # 发版前 / 备份校验：缺文件即失败
```

当前 v5.0 发布口径（完整值以 `weights/manifest.json` 为准）：

```
6d5de31c7a79f72f11c4c492e699cacd6c139a45f0cd0d08565b6477f360e460  v5/5.0/model.safetensors
fea3a462f82419a14eff42780569ba3beb6ad0e9cfb0af1df2a9311905e0b849  board/model_export_5.0-embed/model.bin
7c4eff87b2101327710f017a1536acd21f0f4531fb3fc4b90232520dfeb651f0  board/model_export_5.0-embed/tokenizer.bin
392688aa5260ade83dd35ef7394bec66ef475605b2164ff9c2bd176a9c466ac9  board/model_export_5.0-embed/ref_logits.bin
```

`tokenizer.bin` 与 4.0-embed 的相同（同一自训词表）；`model.bin` 是新的 5.0-embed。

### Release 四包（`python tools/make_release.py --tag v5.0 --hf v5/5.0 --esp board/model_export_5.0-embed --dist dist`）

| 包 | 内容 |
|---|---|
| `feng-30m-v5.0-release.zip` | PC 权重 `weights/hf/*`、`USAGE.md`、`LICENSE`、`v5/MODEL_CARD.md`、`datasets/v4_teacher.jsonl`、`datasets/qwen4_teacher.jsonl` |
| `feng-30m-v5.0-engine.zip` | v5.0 引擎源码（严格 C23 核心 + C++23 离线 PC 驱动 + 板端 + 测试/CI，四个 tool） |
| `feng-30m-v5.0-embed-release.zip` | 5.0-embed Q4 权重（`model.bin` / `tokenizer.bin` / 参考 logits）+ q2 KV 配置说明 |
| `feng-30m-v5.0-embed-firmware.zip` | 预编译固件（bootloader / 分区表 / `feng_30m.bin`）+ 模型 + 烧录说明 |

四包顶层目录分别为 `feng-30m-v5.0` / `feng-30m-v5.0-engine` / `feng-30m-v5.0-embed` /
`feng-30m-v5.0-embed-firmware`，各包带 `SHA256SUMS`。

本次实际构建产物（2026-12-16，可复算）：

| 包 | 字节数 | sha256 |
|---|---:|---|
| `feng-30m-v5.0-release.zip` | 136,948,192 | `a40981668cc8dbf0538bf7b90c29e93a3dffee8f691dfdcb81c4f3117c8bdda1` |
| `feng-30m-v5.0-engine.zip` | 317,201 | `025a869a2e3f3194310cca5a59875ad44204f69fa55514416053db37fc5bf0ab` |
| `feng-30m-v5.0-embed-release.zip` | 16,167,091 | `204eef992499a1063908e2f7e49cf0a07c33758c4f60b9c0afd6d751bef21faa` |
| `feng-30m-v5.0-embed-firmware.zip` | 16,472,398 | `a3c1a7290d2672f2ebff0055a3e229c4ee7b5ccc44d58a744528e3313102c743` |

### 发布数据

- `datasets/v4_teacher.jsonl` ← `data/v4_teacher.jsonl`：旧教师 34,143 条（20,624,422 B）。
- `datasets/qwen4_teacher.jsonl` ← `data/qwen4_teacher.jsonl`：Qwen4 教师 31,245 收
  （`data/qwen4_rejects.jsonl` 5,671 拒，不随包）。
- 工作区另有 50/50 混合集 `data/mix_oldnew_sft.jsonl` 73,910 条（44,629,129 B），
  是 v5 PC 路线实际用到的 SFT 数据；公开数据集包只放两份教师原始数据。

## 2. 必须备份什么

按「丢了会痛」排序：

1. **`board/model_export_5.0-embed/`** —— 15 MB，当前 ESP32 发布权重，丢了要重跑混合 + 导出链。
2. **`v5/5.0/`** —— 118 MB，当前 PC 发布权重（`v4/mlp_a1.5` 的发布副本）。
3. **5.0-embed 的上游**：`v4/4.0-20261018B/ctx32768/final`、`v4/base_v319b6_deq/`、
   `v4/mlp_a1.5/` —— 没有它们就无法从零复现 5.0-embed（它不是从 `v5/5.0/` 单独导出的，见 §4）。
4. **`v4/base/`、`v4/sft_pc2/`** —— 训练底座与第一次全参 SFT（各 ~1.8 GB）。
   丢了不影响推理，但**无法再复现 4.0 / 5.0 的训练过程**。
5. `data/`（1.4 GB 语料）—— 同上，只在重训时需要。

`v4/` 里 14 GB 的 `4.0-20261018A~H`、`qat32k_trial`、`moe_*` 等实验中间产物，
不进备份也能接受（结论已写进 `CHANGELOG.md`）；但其中
`4.0-20261018B/ctx32768/final` 同时是 5.0-embed 的非 embedding 上游，**要留**。

推荐做法（任选其一，关键是**离线**一份）：

```bash
# 打包最小可发布集（约 150 MB：PC + 板端权重 + 清单）
tar -czf feng-5.0-release-$(date +%Y%m%d).tar.gz \
    board/model_export_5.0-embed v5/5.0 weights/manifest.json

# 全量（约 17 GB，含上游与训练中间产物）
tar -czf feng-5.0-full-$(date +%Y%m%d).tar.gz board/model_export_5.0-embed v5 v4 data
```

放到了外置硬盘 / 对象存储 / HuggingFace 私有仓库后，**在下面登记位置**（别只存在脑子里）。
**最小发布集已于 2026-12-16 落盘**：`tar -tzf` 实测 14 个条目（= 12 文件 + 2 目录：
`board/model_export_5.0-embed/` 5 文件、`v5/5.0/` 6 文件、`weights/manifest.json`），
SHA256 与上表规模核对一致（122,826,067 B；下文登记 sha256）：

| 备份位置 | 内容 | 日期 |
|---|---|---|
| 离线备份盘 backup/feng-30m-v5.0/feng-5.0-release-20261216.tar.gz（本机为 F 盘） | 最小发布集（14 条目 = 12 文件 + 2 目录；122,826,067 B；sha256 `1c222d7b36e719b1c47edaa05f9459eefec035d0dc9d8a3702cf6a3953108564`；含最终 manifest） | 2026-12-16 |
| 未做 | 全量（含实验中间产物） | — |

> 备份文件名不含盘符；换机器/换盘时以本表登记为准。`Get-FileHash -Algorithm SHA256` 实测
> 与表中 sha256 一致（大小写等价）；同样的哈希也记在 `AGENTS.md` 的离线最小备份段。

## 3. 恢复后怎么确认

```bash
python tools/verify_weights.py --strict     # 清单全部条目一致才算恢复成功
cd pc && ./pc_check.exe ../board/model_export_5.0-embed ../logs/c_logits_release.bin
# 5.0 发布目录实跑：n=16384，max|diff|=1.5036（limit 3.50），mean|diff|=0.57912，
# argmax c=5331 ref=5331 → MATCH（check_all 的 pc_check 项 PASS）
```

板端恢复（本机 v5.0 的烧录与验收都用 **COM6**，下面命令以 COM6 为例；换机器时替换成本机实际枚举到的端口。旧记录里的 COM19/COM20 是当时那台机器的端口，仅作历史参考）：

```bash
# 固件
python board/tools/idf_launch.py --port COM6 flash
# 模型 + 分词器
python -m esptool --chip esp32s3 --port COM6 --baud 921600 write_flash \
    0x110000 board/model_export_5.0-embed/model.bin \
    0x1000000 board/model_export_5.0-embed/tokenizer.bin
# 验收（同一 COM6 串口；脚本会等板子启动到 FENG_READY）
python scripts/esp32_multi.py --port COM6
```

> v5.0 发布时是用一条 esptool 命令整包烧录的（COM6、921600）：
> `write_flash 0x0 board/build/bootloader/bootloader.bin 0x8000 board/build/partition_table/partition-table.bin 0x10000 board/build/feng_30m.bin 0x110000 board/model_export_5.0-embed/model.bin 0x1000000 board/model_export_5.0-embed/tokenizer.bin`，
> 参数 `--chip esp32s3 --before default-reset --after hard-reset`；日志 `logs/flash_5.0-embed.txt` 末尾为
> `Hash of data verified.` / `Hard resetting via RTS pin...`。

发布目录验收：`python tools\check_all.py --skip-docs --require-model` 模型侧 **6/6 PASS**
（weights、build_pc、mt_suite 8/10 + 11/12 + 9/10、kv_suite32 27/27 + 4/4、arith21 21/21、pc_check MATCH；
`logs/check_all_v5_skipdocs.log`）。板端实机：tool 13/13（`logs/board_tools_v5.txt`）、memory 24/24
（`logs/board_memory_24_v5.txt`）、multi 10/10（`logs/board_multi_v5.txt`）；decode 2.05–2.08 tok/s
（ctx 19–42，与 4.0 持平；`logs/board_speed_v5_hello.txt`、`logs/board_speed_v5_spring.txt`）；完整表见
[`board-qat-5.0.md`](board-qat-5.0.md)。4.0-embed 的历史记录见 [`board-qat.md`](board-qat.md)。

## 4. 从 PC 权重复现导出

### 4.1 PC 权重 `v5/5.0/`

发布前已从调优产物复制（`v5/5.0/` = `v4/mlp_a1.5/` 的副本）：

```powershell
Copy-Item -Recurse v4\mlp_a1.5 v5\5.0
```

`v4/mlp_a1.5` 的得到方式（A → B → MLP 差量，完整命令在 CHANGELOG 2026-12-16 节）：

```powershell
# A = 旧 PC 4.0×0.75 + Qwen4 混合数据候选×0.25
python scripts\soup_models.py --models v4\patch_name_e5_lr5e-6,v4\mix_patch --weights 0.75,0.25 --out v4\soup_old75_mix25
# B = 对 A 做 2 epoch 标准检索回放
python scripts\v3_retrieval_sft.py --init v4\soup_old75_mix25 --data-root data\retr_v4 --out v4\soup_old75_mix25_retr --lr-scale 0.3 --epochs 2
# v5 PC = A + 1.5×(B−A)，只改 .mlp. 权重
python logs\_build_scaled_delta.py --a v4\soup_old75_mix25 --b v4\soup_old75_mix25_retr\ctx32768\final --group mlp --alpha 1.5 --out v4\mlp_a1.5
```

### 4.2 ESP32 权重 5.0-embed

**5.0-embed 不是从 `v5/5.0/` 单独导出的**：它用的是 `4.0-20261018B` 的非 embedding 权重，
embedding 是 `0.88 × v4/base_v319b6_deq + 0.12 × v4/mlp_a1.5`。因此从零复现需要 §2 第 3 条
里的三个 `v4` 上游资产（不在 PC release zip 里）：

```powershell
# 1) hybrid B：4.0-20261018B 的非 embedding + 旧 embedding/v5 embedding 按 88/12 混合
python scripts\blend_embedding.py --base v4\4.0-20261018B\ctx32768\final `
  --s1 v4\base_v319b6_deq --s2 v4\mlp_a1.5 --w 0.12 --out v4\hybrid_B_embv5m12

# 2) 导出 Q4 发布目录（含 export_info.json 与 ref_logits.bin）
python board\tools\export_model.py --model v4\hybrid_B_embv5m12 `
  --out board\model_export_5.0-embed --ctx 2048 --keep 200

# 3) 校验
python tools\verify_weights.py --strict
```

导出的 `export_info.json` 会自己记下 `model_sha256` / `tokenizer_sha256`；
如果与 `weights/manifest.json` 不一致，说明权重或导出参数变了——**不要直接发布**，
先重跑 [`board-qat-5.0.md`](board-qat-5.0.md) 里的 Q4 32 题矩阵 + 长文召回，以及
`python tools\check_all.py --require-model`。

## 5. 已知缺口（如实记录）

- 发布渠道：权重与模型卡上传 Hugging Face / ModelScope（仓库根 = PC 权重，`esp32/` = 板端导出），
  公开 Release 包含 ESP32 发布包与 PC 离线验证/训练资产包（`tools/publish_all.py` 统一发布）；
  但远端副本不等于离线备份，`weights/manifest.json` 仍是本机权威校验清单。
- 模型仓库的 `esp32/README.txt` 以 `weights/esp32_README.txt` 为准：5.0-embed 导出目录只有 5 个
  模型文件、没有 README；`tools/publish_all.py` 会在 `esp32/*` 之外单独覆盖上传这份说明，
  避免仓库里残留 4.0-embed 的旧板端说明（2026-12-16 已修复并复核）。
- 5.0-embed 不能只靠 `v5/5.0/`（或 release zip 里的 HF 权重）复现：还需要 `v4` 上游资产
  （`4.0-20261018B`、`base_v319b6_deq`、`mlp_a1.5`），它们不在公开 PC 包内。
- 公开数据集包只含两份教师蒸馏数据（旧教师 34,143 + Qwen4 31,245）；完整 `data/` 语料、
  混合集 `data/mix_oldnew_sft.jsonl` 与训练中间产物不一定有远端副本。
- 本清单只覆盖 v5.0；4.0 的旧产物（`board/model_export_4.0-embed/`、`v4/patch_name_e5_lr5e-6/`）
  仍在 `dist/` 与旧 Release 里，哈希见 git 历史中的旧 `weights/manifest.json` 与
  [`board-qat.md`](board-qat.md)。
- 文档中不再使用 `v4.0.1` 这一名字：它是从未打 tag/发布的计划名。
- 5.0-embed 相对 4.0-embed 的长文少 1 题（107 vs 108），不是全面超越；trade-off 见
  [`board-qat-5.0.md`](board-qat-5.0.md)。
- 验收记录：`check_all --skip-docs --require-model` 6/6 PASS（`logs/check_all_v5_skipdocs.log`）；
  板端实机 tool 13/13（`logs/board_tools_v5.txt`）、memory 24/24（`logs/board_memory_24_v5.txt`）、
  multi 10/10（`logs/board_multi_v5.txt`）；decode 2.05–2.08 tok/s（ctx 19–42，与 4.0 持平）；
  完整结果表见 [`board-qat-5.0.md`](board-qat-5.0.md)。
  该次 `check_all` 带 `--skip-docs`，docs 检查由 `check_md.py` / `check_docs.py` 单独通过。
- 最小发布集已离线备份于备份盘 backup/feng-30m-v5.0/（2026-12-16，
  `feng-5.0-release-20261216.tar.gz`，122,826,067 B，sha256 见 §2 登记表）；
  全量 17 GB（含全部 v4 实验中间产物）尚未另做离线备份，仍只在本机工作区。
