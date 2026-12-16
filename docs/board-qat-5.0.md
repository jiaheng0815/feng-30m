# 5.0-embed 发布记录（2026-12-16）

> 这是 **v5.0** 的 ESP32 发布记录；上一版 4.0-embed 的记录见
> [`board-qat.md`](board-qat.md)（历史，保留原文）。
> 5.0-embed = `board/model_export_5.0-embed/`，来源 `v4/hybrid_B_embv5m12`。

目标：**硬件不变、模型大小不变**（`model.bin` 仍是 15,659,904 B / 14.93 MB，Q4 + q2 KV、
2048 上下文），把 ESP32 发布权重从 4.0-embed 升级到 5.0，并把 PC 侧 v5 调优的收益
带到板端。

## 起点：4.0-embed 与 v5 PC

| 权重 | 说明 | Q4 32 题 + 召回 | PPL-old | h1 / h2 | heldout200 | 长文 128 |
|---|---|---:|---:|---:|---:|---:|
| 4.0-embed | `v4/hybrid_B_emb319`：4.0-20261018B 的 attention/FFN + v3.19-embed 的 tied embedding | 27/27 + 4/4 | 102.998 | 19 / 15 | 85 | 108 (29/28/27/24) |
| **5.0-embed** | `v4/hybrid_B_embv5m12`（见下） | **27/27 + 1(自由) + 4/4** | **95.434** | 19 / 15 | 86 | **107 (28/28/26/25)** |

PC 侧这一轮得到 `v4/mlp_a1.5`（= 发布权重 `v5/5.0/`）：旧 PC 4.0×0.75 + Qwen4 混合数据候选
`v4/mix_patch`×0.25 的 soup 做 2 epoch 检索回放后，只沿 MLP 差量放大 1.5 倍。
PC 七项合计 291 → 296，长文 103 → 106。板端要的不是 PC 权重直接导出：
4.0 的经验是 Q4 网关对权重组合很敏感，所以这一轮继续沿用 **hybrid B** 骨架，只扫
embedding 混合比例与「非 embedding 差量」两条路。

## 候选筛选

### 1) embedding 混合（最终采用）

骨架固定为 `v4/4.0-20261018B/ctx32768/final` 的全部非 embedding 权重；tied
embedding/lm_head 用 `(1−w) × v4/base_v319b6_deq + w × v4/mlp_a1.5` 混合：

```
python scripts\blend_embedding.py --base v4\4.0-20261018B\ctx32768\final ^
  --s1 v4\base_v319b6_deq --s2 v4\mlp_a1.5 --w 0.12 --out v4\hybrid_B_embv5m12
```

| 候选 | w | Q4 32 题 + 长文召回 | 长文 128 | PPL-old | h1 / h2 | heldout200 | 结论 |
|---|---:|---|---:|---:|---:|---:|---|
| m2 | 2% | 27/27 + 4/4 | 106 | — | — | — | 未选（长文低于 m12） |
| m5 | 5% | 26/27（翻译-再见答 "Good morning."）+ 4/4 | — | — | — | — | 淘汰 |
| m8 | 8% | 26/27（同一处失败）+ 4/4 | — | — | — | — | 淘汰 |
| m10 | 10% | 27/27 + 4/4 | 106 | 96.6014 | 19 / 15 | 87 | 未选（PPL、长文均不如 m12） |
| **m12** | **12%** | **27/27 + 4/4** | **107** | **95.4345** | **19 / 15** | 86 | **采用** |
| m15 | 15% | 27/27 + 3/4（召回 25% 答 4820，期望 483920） | — | — | — | — | 淘汰 |

选 m12：最终扫描里**唯一同时过 Q4 27/27 + 4/4 且长文 107 的最优候选**（m2、m10 长文 106；
m10 的 PPL 96.60 也差于 m12 的 95.43）。m10 的其余指标：mt raw 7/10、mem12 10/12、seq 9/10。

### 2) 非 embedding 差量（淘汰）

把 4.0-embed 的非 embedding 权重向 v5 插值 `H + α(v5−H)`（embedding 保持旧）：

| 候选 | α | Q4 32 题 + 长文召回 | 长文 128 | 结论 |
|---|---:|---|---:|---|
| a0.10 | 0.10 | 27/27 + 3/4 | 106 | 淘汰（召回 4/4 不保） |
| a0.20 | 0.20 | 27/27 + 3/4 | 106 | 淘汰 |
| a0.30 | 0.30 | — | — | 取消（前两档已不过网关） |

结论：这轮能过 Q4 网关门的是 **embedding 混合**，不是非 embedding 差量。

## 最终结果（5.0-embed）

| 指标 | 4.0-embed（旧） | **5.0-embed** |
|---|---:|---:|
| Q4 32 题矩阵 + 长文召回 | 27/27 + 4/4 | **27/27 + 1(自由) + 长文召回 4/4**（check_all 发布目录实跑） |
| Q4 算术 | 21/21 | **21/21**（check_all 的 arith21） |
| `pc_check` 对拍 | MATCH | **MATCH**（n=16384，max\|diff\|=1.5036 ≤ 3.50，mean\|diff\|=0.57912，argmax 5331 = ref 5331） |
| PC PPL-old（689 条） | 102.998053 | **95.434498** |
| h1 / h2 | 19/30 / 15/30 | 19/30 / 15/30 |
| heldout200 | 85/200 | **86/200** |
| 长文 128（4k/8k/16k/32k） | 108（29/28/27/24） | **107（28/28/26/25）** |
| mt-suite raw / mem12 / seq | 7/10 / 8/12 / 9/10 | **8/10 / 11/12 / 9/10** |
| 板端 tool / memory / multi | 13/13 / 24/24 / 10/10 | **13/13 / 24/24 / 10/10** |
| 生成速度（decode-only） | 2.05–2.08 tok/s | **2.05–2.08 tok/s**（ctx 19–42，与 4.0 持平） |
| 固件体积 | 291,312 B | 291,312 B |
| 来源 | `4.0-20261018H`（`v4/hybrid_B_emb319`） | `v4/hybrid_B_embv5m12` |

**如实写的 trade-off**：5.0-embed 的 longctx 107 比 4.0-embed 的 108 少 1 题
（16k 27→26、32k 24→25，4k/8k 各 29/28→28/28），**不宣称在长文上超过旧板端**。
换来的收益是 PPL 102.99 → 95.43（好 7.56）、h1/h2 持平、Q4 矩阵 27/27 + 1(自由) + 4/4 保持
（4.0-embed 的 32 题口径没有「自由」那一项；两轮都以 SUMMARY 行为准）、heldout200 85→86。
PC 权重的收益没有 1:1 转移到板端：板端是单独做 hybrid 扫描选出来的 m12。

## 复现与证据

```powershell
# 1) 由 4.0B + 两个 embedding 源混合出 hybrid B（w=0.12）
python scripts\blend_embedding.py --base v4\4.0-20261018B\ctx32768\final `
  --s1 v4\base_v319b6_deq --s2 v4\mlp_a1.5 --w 0.12 --out v4\hybrid_B_embv5m12

# 2) 导出发布目录（Q4、ctx 2048、keep 200、embedding 也量化）
python board\tools\export_model.py --model v4\hybrid_B_embv5m12 `
  --out board\model_export_5.0-embed --ctx 2048 --keep 200

# 3) Q4 32 题矩阵 + 长文召回（PC 端板端格式对拍）
.\pc\pc_kv_suite_q2b8.exe board\model_export_5.0-embed pc\prompt_long.txt 5200
```

- 哈希、备份与恢复：见 [`RELEASE.md`](RELEASE.md)；`weights/manifest.json` 是权威清单。
- 32 题矩阵：`logs/pc_kv_suite32_5try_embv5m12.txt`（SUMMARY：`短任务 27/27 + 1(自由)  长文召回 4/4`）；
  发布目录重跑由 `check_all` 的 kv_suite32 通过。
- 长文：`eval/longctx32_v4_hybrid_B_embv5m12.json`（28/28/26/25）。
- PPL：`eval/ppl_board5_embv5m12.json`（95.434498）；h1 / h2：`eval/h1_board5_embv5m12.json`（19/30）、
  `eval/h2_board5_embv5m12.json`（15/30）；heldout200：`eval/heldout200_board5_embv5m12.json`。
- 选型扫描日志：`logs/scan_embv5m12.log`、`logs/scan_embv5m10.log`、`logs/scan_embv5m2.log`、
  `logs/scan_embv5m5.log`、`logs/scan_embv5m8.log`、`logs/scan_embv5m15.log`、
  `logs/scan_hv5all_a0.10.log`、`logs/scan_hv5all_a0.20.log`、`logs/scan_hv5all_console.log`；
  评测脚本见 `logs/_eval_board5_embv5m12.ps1`。
- 发布目录验收：`python tools\check_all.py --skip-docs --require-model` → 模型侧 **6/6 PASS**
  （weights、build_pc、mt_suite 8/10 + 11/12 + 9/10、kv_suite32 27/27 + 4/4、arith21 21/21、pc_check MATCH），
  日志 `logs/check_all_v5_skipdocs.log`；默认检查 `board/model_export_5.0-embed`。
- 板端实机（COM6，`logs/flash_5.0-embed.txt`）：tool **13/13**（`logs/board_tools_v5.txt`）、
  memory **24/24**（`logs/board_memory_24_v5.txt`）、multi **10/10**（`logs/board_multi_v5.txt`，
  10 成功 / 0 失败，默认每题 reset）。
- 板端速度（decode-only，COM6）：「你好」ctx 19/2048 **2.08 tok/s**（prompt 9 | gen 8 | prefill 3381 ms |
  decode 3847 ms | 481 ms/token，`logs/board_speed_v5_hello.txt`）；「用三句话描述春天。」ctx 42/2048
  **2.05 tok/s**（prompt 14 | gen 26 | prefill 5214 ms | decode 12690 ms | 488 ms/token，
  `logs/board_speed_v5_spring.txt`）；与 4.0-embed 的 2.05–2.08 持平，不称更快。

## 与 4.0-embed 的关系

- 4.0-embed 的发布记录（含 QAT / soup / 最终 hybrid H 的历史）见
  [`board-qat.md`](board-qat.md)，原文保留不改。
- 5.0-embed 只把 4.0-embed 的 embedding 向 `v4/mlp_a1.5` 挪了 12%，非 embedding 仍是
  `4.0-20261018B/ctx32768/final`；没有 QAT 新训练。
- 旧 PC 4.0 / 旧板端 4.0-embed 仍可在 Release 里取到，便于回退。
