feng-30m 5.0-embed 板端模型说明
================================

本目录是 feng-30m v5.0 的 ESP32-S3 板端发布权重 5.0-embed：Q4 block-64 权重 + q2 KV，
用于 ESP32 实机，也用于 PC 上的 C 引擎（pc_chat_q2b8 / pc_kv_suite_q2b8 / pc_check）。
配套引擎为 v5.0（严格 C23、四个 tool），发布固件 291,312 B。

与 PC 的 v5/5.0 权重不是同一个模型
----------------------------------
- PC 发布权重 v5/5.0（= v4/mlp_a1.5，fp32，七项 296）供 transformers / Python 使用。
- 板端权重 5.0-embed（= v4/hybrid_B_embv5m12）是单独选型、导出的板端权重：
  4.0 底座的全部非 embedding 权重 + embedding 混入 12% 的 v5 增量
  （0.88 × v4/base_v319b6_deq + 0.12 × v4/mlp_a1.5，tied embedding/lm_head 一起换）。
- 不要把 v5/5.0 的 safetensors 直接导给 C 引擎或板端：v5 整模的 Q4 直导只有 22/27 + 4/4；
  发布用的 5.0-embed 在发布目录实测为 27/27 + 1(自由) + 长文召回 4/4。

文件与 sha256
-------------
model.bin        15,659,904 B  fea3a462f82419a14eff42780569ba3beb6ad0e9cfb0af1df2a9311905e0b849
tokenizer.bin       423,154 B  7c4eff87b2101327710f017a1536acd21f0f4531fb3fc4b90232520dfeb651f0
ref_logits.bin       65,536 B  392688aa5260ade83dd35ef7394bec66ef475605b2164ff9c2bd176a9c466ac9
export_info.json / ref_ids.json   导出元数据（ctx 2048、keep 200、Q4、quantize_embedding=true）

怎么用
------
1) 下载 GitHub Release 的 feng-30m-v5.0-embed-release.zip（模型）或
   feng-30m-v5.0-embed-firmware.zip（固件 + 模型 + 烧录脚本）。
2) 在 PC 上用 C 引擎：解压 feng-30m-v5.0-engine.zip 后，在仓库 / 引擎目录中运行
       .\pc\pc_chat_q2b8.exe board\model_export_5.0-embed
   （或把该目录当作参数指向本权重目录；详见 docs/USAGE.md 第 2 节）。
3) 在 ESP32-S3 上：按 docs/USAGE.md 第 4 节烧录
   model.bin → 0x110000，tokenizer.bin → 0x1000000；本机发布实测串口为 COM6。
   预编译固件（feng_30m.bin）→ 0x10000，bootloader/分区表按包内 flash.ps1。

发布验收（原始记录见 GitHub 仓库 docs/board-qat-5.0.md 与 logs/）
-----------------------------------------------------------------
- Q4 32 题矩阵：27/27 + 1(自由) + 长文召回 4/4（pc_kv_suite_q2b8）
- Q4 算术：21/21；pc_check：MATCH（n=16384，max|diff|=1.5036 ≤ 3.50，mean|diff|=0.57912）
- PC PPL-old 95.4345；h1 19/30；h2 15/30；heldout 86/200；longctx 107/128 (28/28/26/25)
- mt-suite raw：mt 8/10、mem12 11/12、seq 9/10
- 板端实机：tool 13/13、memory 24/24、multi 10/10；decode 2.05–2.08 tok/s（ctx 19–42）

与上一版 4.0-embed 的关系
-------------------------
Q4 矩阵、算术、pc_check、h1/h2、固件体积持平；longctx 108 → 107（少 1 题），
PPL 102.99 → 95.43、heldout 85 → 86、mt-suite raw 7/10 → 8/10、mem12 8/12 → 11/12。
详细选型记录与 trade-off 见 docs/board-qat-5.0.md、docs/CHANGELOG.md。

许可：Apache-2.0。
项目：https://github.com/jiaheng0815/feng-30m
