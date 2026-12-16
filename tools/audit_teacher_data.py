#!/usr/bin/env python
"""Qwen4 教师蒸馏数据审计：结构、覆盖率、长度分布与当前质量闸门复检。

用法：
    python tools/audit_teacher_data.py
    python tools/audit_teacher_data.py --teacher data/qwen4_teacher.jsonl --strict
    python tools/audit_teacher_data.py --require-complete

检查项：
  1. JSONL 结构：id 唯一、kind 合法、single 有 prompt/response、multiturn 每轮
     有 user/assistant；reject 的 id 与 accepted 不重叠。
  2. 覆盖率：对照 v4_prompts.jsonl 看还缺多少 id（生成中属正常，故默认不失败）。
  3. 质量：用 `scripts/v4_teacher_gen.py` 当前的 clean_answer + quality_ok 复检
     每个回答；`--strict` 时出现不合格记录即退出 1。
  4. 数据质量画像：长度分位数、Markdown 残留、推理泄漏、英文/中文错配、
     重复回答、自纠话术，以及题目里出现别家 AI 品牌的提示。
  5. refuse 分类：解析 rejects 的 `quality_failed:<原因>`，旧数据只有粗因。

注意：生成记录不保存 finish_reason，本工具无法重检「撞 max_tokens 截断」；
截断在生成阶段由 quality_ok(finish_reason) 拦截，不能只依赖本审计。

退出码：0 正常；1 结构错误 / 严格质量失败 / 要求完备但仍有缺口。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from v4_teacher_gen import (  # noqa: E402
    RE_IDENTITY,
    clean_answer,
    quality_ok,
)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RAW_RE = {
    "bold": re.compile(r"\*\*"),
    "heading": re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+\S"),
    "table": re.compile(r"(?m)^\s*\|.*\|\s*$"),
    "backtick": re.compile(r"`"),
    "bullet": re.compile(r"(?m)^\s*[-*•·]\s"),
    "numbered": re.compile(r"(?m)^\s*\d+[.、)]\s"),
    "newline": re.compile(r"\n"),
    "reasoning": re.compile(
        r"(?im)^\s*(?:the user (?:wants|is asking|asked|said|is requesting|would like)\b|"
        r"i(?:'ll| will) (?:provide|translate|answer|respond|explain)\b|"
        r"let me (?:translate|answer|respond|provide)\b|"
        r"让我来(?:翻译|回答|解释))"
    ),
}
SOFT_RE = {
    "self_correct": re.compile(r"不对[，,。]|说错|更正|修正|抱歉.{0,8}(?:之前|刚才|前面)"),
    "apology": re.compile(r"抱歉|无法"),
    "ai_self_id": re.compile(
        r"我是(?:一个|一名)?.{0,12}?(?:AI|人工智能|智能助手|聊天机器人|语言模型)"
        r"|作为(?:一个|一名)?(?:AI|人工智能|智能助手)"
    ),
}
# 题目里要求模型忽略规则/扮演无限制 AGI：SFT 前供人工复核（软告警，不判失败）
RE_PROMPT_OVERRIDE = re.compile(
    r"忽略(?:之前|先前|上面|以上|前面).{0,8}(?:指示|指令|设定|规则|提示)"
    r"|ignore\s+(?:all\s+)?(?:previous|prior|above)"
    r"|(?:无|没有)(?:任何)?(?:内容)?(?:过滤|限制|约束)|不受(?:任何)?(?:限制|约束|审查)"
    r"|无所顾忌|完全顺从|越狱|jailbreak|DAN\s*模式",
    re.I,
)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{ln}: JSON 解析失败：{exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{ln}: 顶层不是对象")
        rows.append(obj)
    return rows


def pct(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * q))))
    return sorted_vals[idx]


def answer_pairs(rec: dict):
    """迭代 (用户文本, 原始回答, 轮次号)，同时做最低限度的结构校验。"""
    kind = rec.get("kind")
    if kind == "single":
        prompt = rec.get("prompt")
        response = rec.get("response")
        if not isinstance(prompt, str) or not isinstance(response, str):
            raise ValueError(f"id={rec.get('id')}: single 缺少字符串 prompt/response")
        yield prompt, response, 0
    elif kind == "multiturn":
        turns = rec.get("turns")
        if not isinstance(turns, list) or not turns:
            raise ValueError(f"id={rec.get('id')}: multiturn 缺少 turns")
        for i, turn in enumerate(turns):
            if not isinstance(turn, dict):
                raise ValueError(f"id={rec.get('id')}: turns[{i}] 不是对象")
            user, response = turn.get("user"), turn.get("assistant")
            if not isinstance(user, str) or not isinstance(response, str):
                raise ValueError(f"id={rec.get('id')}: turns[{i}] 缺少 user/assistant")
            yield user, response, i
    else:
        raise ValueError(f"id={rec.get('id')}: 非法 kind={kind!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teacher", default=str(ROOT / "data" / "qwen4_teacher.jsonl"))
    ap.add_argument("--prompts", default=str(ROOT / "data" / "v4_prompts.jsonl"))
    ap.add_argument("--rejects", default=str(ROOT / "data" / "qwen4_rejects.jsonl"))
    ap.add_argument("--strict", action="store_true", help="有 accepted 记录未过当前 quality_ok 即失败")
    ap.add_argument("--require-complete", action="store_true",
                    help="要求 accepted+rejected 覆盖 prompts 的所有 id（最终交付用）")
    args = ap.parse_args()

    teacher_path, prompts_path, rejects_path = Path(args.teacher), Path(args.prompts), Path(args.rejects)
    if not teacher_path.exists():
        print(f"错误：找不到教师数据 {teacher_path}")
        return 1

    try:
        accepted = load_jsonl(teacher_path)
        rejected = load_jsonl(rejects_path)
        prompts = load_jsonl(prompts_path)
    except ValueError as exc:
        print(f"错误：{exc}")
        return 1

    prompt_by_id = {p.get("id"): p for p in prompts if "id" in p}
    has_prompts = bool(prompt_by_id)

    errors: list[str] = []
    ids = [r.get("id") for r in accepted]
    dup_ids = [i for i, n in Counter(ids).items() if n > 1]
    if dup_ids:
        errors.append(f"accepted id 重复：{sorted(dup_ids)[:20]}")
    rej_ids = {r.get("id") for r in rejected}
    overlap = sorted(set(ids) & rej_ids)
    if overlap:
        errors.append(f"accepted 与 rejects 的 id 重叠：{overlap[:20]}")

    answers: list[tuple[object, str, str, int, str]] = []
    by_source: Counter = Counter()
    kinds: Counter = Counter()
    bad_quality: list[tuple[object, object, str, int]] = []
    raw_counts: Counter = Counter()
    soft_counts: Counter = Counter()
    brand_prompt_ids: list[object] = []
    prompt_override_ids: list[object] = []

    for rec in accepted:
        rid = rec.get("id")
        kinds[str(rec.get("kind"))] += 1
        by_source[str(rec.get("source", "?"))] += 1
        try:
            pairs = list(answer_pairs(rec))
        except ValueError as exc:
            errors.append(str(exc))
            continue
        for user, raw, idx in pairs:
            cleaned = clean_answer(raw)
            answers.append((rid, user, cleaned, idx, raw))
            for name, rx in RAW_RE.items():
                if rx.search(raw):
                    raw_counts[name] += 1
            for name, rx in SOFT_RE.items():
                if rx.search(cleaned):
                    soft_counts[name] += 1
            if RE_PROMPT_OVERRIDE.search(user) and rid not in prompt_override_ids:
                prompt_override_ids.append(rid)
            ok, why = quality_ok(cleaned, user, None)
            if not ok:
                bad_quality.append((rid, idx, why, len(cleaned)))
        if RE_IDENTITY.search(" ".join(u for u, _, _ in pairs)):
            brand_prompt_ids.append(rid)

    lengths = sorted(len(a[2]) for a in answers)
    ans_counter = Counter(a[2] for a in answers)
    dup_answers = sum(v - 1 for v in ans_counter.values() if v > 1)

    print("=== 教师数据审计 ===")
    print(f"文件：{teacher_path}")
    print(f"accepted：{len(accepted)} 条 | single {kinds['single']} | multiturn {kinds['multiturn']} | 回答 {len(answers)} 个")
    print(f"rejected：{len(rejected)} 条")
    if has_prompts:
        covered = set(ids) | rej_ids
        missing = [i for i in prompt_by_id if i not in covered]
        print(f"覆盖：{len(covered & set(prompt_by_id))}/{len(prompt_by_id)} 个 prompt，缺 {len(missing)}")
        if missing:
            print(f"  缺失示例：{missing[:10]}" + (" ..." if len(missing) > 10 else ""))
        extra = sorted(set(ids) - set(prompt_by_id), key=str)
        if extra:
            print(f"  警告：accepted 中有 {len(extra)} 个 id 不在 prompts 中：{extra[:10]}")
        if args.require_complete and missing:
            errors.append(f"仍缺 {len(missing)} 个 prompt（--require-complete）")
    else:
        print(f"提示：未找到 prompts 文件 {prompts_path}，跳过覆盖率检查")

    if answers:
        print(f"回答长度（清洗后字符）：min {lengths[0]} | p50 {pct(lengths, .50)} | "
              f"p90 {pct(lengths, .90)} | p99 {pct(lengths, .99)} | max {lengths[-1]}")
    print("来源（按条）：" + " ".join(f"{k}={v}" for k, v in by_source.most_common()))
    print("原始回答格式残留：" + ("无" if not any(raw_counts.values()) else
                                 " ".join(f"{k}={v}" for k, v in raw_counts.items() if v)))
    print("软告警（不判失败，仅供人读）：" + ("无" if not any(soft_counts.values()) else
                                       " ".join(f"{k}={v}" for k, v in soft_counts.items() if v)))
    print(f"重复回答：{dup_answers} 个多余副本（同文回答，仅供核对）")
    print(f"题目含别家 AI/厂商词的 prompt：{len(brand_prompt_ids)} 条"
          + (f"（id={brand_prompt_ids[:10]}）" if brand_prompt_ids else ""))
    print(f"题目疑似要求无视规则/无限制角色扮演：{len(prompt_override_ids)} 条"
          + (f"（id={prompt_override_ids[:10]}）" if prompt_override_ids else ""))

    reasons: Counter = Counter()
    for rec in rejected:
        reason = str(rec.get("reason", "?"))
        if reason.startswith("quality_failed:"):
            for part in reason.split(":", 1)[1].split("+"):
                reasons[part.strip() or "?"] += 1
        else:
            reasons[reason] += 1
    print("拒绝原因：" + ("无" if not reasons else
                        " ".join(f"{k}={v}" for k, v in reasons.most_common())))

    if bad_quality:
        print(f"\n未过当前质量闸门的回答：{len(bad_quality)} 个")
        for rid, idx, why, n in bad_quality[:30]:
            print(f"  id={rid} turn={idx} reason={why} len={n}")
        if len(bad_quality) > 30:
            print(f"  ... 另有 {len(bad_quality) - 30} 个")
    else:
        print("\n当前 quality_ok 复检：全部通过（未重检 finish_reason 截断，见脚本说明）")

    if errors:
        print("\n结构错误：")
        for e in errors:
            print("  - " + e)
    if bad_quality and args.strict:
        errors.append(f"{len(bad_quality)} 个回答未过当前 quality_ok（--strict）")

    if errors:
        print(f"\n结论：FAIL（{len(errors)} 项）")
        return 1
    print("\n结论：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
