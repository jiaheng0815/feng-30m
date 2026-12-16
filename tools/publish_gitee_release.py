#!/usr/bin/env python
"""在 Gitee 上创建发行版（Release）并上传附件。

    set GITEE_TOKEN=xxxxxxxx            # PowerShell: $env:GITEE_TOKEN="xxxx"
python tools\\publish_gitee_release.py --tag v5.0 --notes-file dist\\notes-v5.0.md

令牌只从环境变量读取：
  1. `GITEE_TOKEN`（推荐）
  2. `GITEE_ACCESS_TOKEN`
  **不要把令牌写进本文件或 local_paths.json**——本文件是入库的。

为什么单独写这个脚本（而不是塞进 tools/publish_all.py）：
  创发行版是有额度、有公开影响的操作，值得显式跑一次。

Gitee 的两条硬限制（2026-10-17 实测）：
  - **单个附件 ≤ 100 MB**（免费账号），超了 API 直接拒
  - 单仓库附件总量 ≤ 1 GB
  所以 PC 包（118 MB）传不上去，只传三个板端/引擎包；PC 权重在说明里指向 Hugging Face
  与魔搭。
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
API = "https://gitee.com/api/v5"
OWNER_REPO = "fengjiaheng123/feng-30m"
MAX_ATTACH = 100 * 1024 * 1024          # Gitee 免费账号单附件上限

# 超过这条线的包不传（PC 权重 118 MB，走 HF / 魔搭）
SKIP_OVER = MAX_ATTACH


def load_token() -> str:
    """只从环境变量读取；缺失时由调用方明确失败。"""
    for key in ("GITEE_TOKEN", "GITEE_ACCESS_TOKEN"):
        tok = os.environ.get(key, "").strip()
        if tok:
            return tok
    return ""


def redact_secrets(value: object, token: str = "") -> str:
    """统一脱敏令牌原文、编码后的令牌以及 access_token 查询参数。"""
    text = str(value)
    if token:
        for secret in (token, urllib.parse.quote(token, safe=""),
                       urllib.parse.quote_plus(token)):
            text = text.replace(secret, "<已脱敏>")
    return re.sub(r"(?i)(access_token=)[^&\s\"'<>]+", r"\1<已脱敏>", text)


def post(url: str, data: bytes, headers: dict, token: str = "") -> tuple[int, dict | str]:
    try:
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=180) as r:
            body = r.read().decode("utf-8", "replace")
            try:
                return r.status, json.loads(body)
            except json.JSONDecodeError:
                return r.status, redact_secrets(body, token)
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", "replace")
            try:
                return e.code, json.loads(body)
            except json.JSONDecodeError:
                return e.code, redact_secrets(body, token)
        except Exception as read_error:
            return e.code, redact_secrets(f"{type(read_error).__name__}: {read_error}", token)
    except Exception as e:
        # urllib 的异常文本可能带完整请求 URL，绝不能把查询令牌抛进 traceback。
        return 0, redact_secrets(f"{type(e).__name__}: {e}", token)


def get(url: str, token: str) -> tuple[int, dict | list | str]:
    sep = "&" if "?" in url else "?"
    try:
        req = urllib.request.Request(f"{url}{sep}access_token={urllib.parse.quote(token)}")
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read().decode("utf-8", "replace")
            try:
                return r.status, json.loads(body)
            except json.JSONDecodeError:
                return r.status, redact_secrets(body, token)
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", "replace")
            try:
                return e.code, json.loads(body)
            except json.JSONDecodeError:
                return e.code, redact_secrets(body, token)
        except Exception as read_error:
            return e.code, redact_secrets(f"{type(read_error).__name__}: {read_error}", token)
    except Exception as e:
        return 0, redact_secrets(f"{type(e).__name__}: {e}", token)


def form_body(fields: dict[str, str]) -> tuple[str, bytes]:
    boundary = "----feng30m" + os.urandom(8).hex()
    out = b""
    for k, v in fields.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n"
                f"{v}\r\n").encode("utf-8")
    out += f"--{boundary}--\r\n".encode()
    return f"multipart/form-data; boundary={boundary}", out


def file_body(field: str, path: Path) -> tuple[str, bytes]:
    boundary = "----feng30m" + os.urandom(8).hex()
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; "
            f"filename=\"{path.name}\"\r\nContent-Type: {ctype}\r\n\r\n").encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode()
    return f"multipart/form-data; boundary={boundary}", head + path.read_bytes() + tail


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v5.0")
    ap.add_argument("--name", default="")
    ap.add_argument("--notes-file", default="")
    ap.add_argument("--dist", default="dist")
    ap.add_argument("--target", default="main")
    ap.add_argument("--skip-upload", action="store_true", help="只建发行版，不传附件")
    a = ap.parse_args()

    token = load_token()
    if not token:
        print("✗ 没有 Gitee 令牌。请设置环境变量 GITEE_TOKEN 或 GITEE_ACCESS_TOKEN。")
        print("  生成：Gitee → 头像 → 设置 → 安全设置 → 私人令牌 → 生成（勾 projects）")
        return 2

    body = Path(a.notes_file).read_text(encoding="utf-8") if a.notes_file else ""
    name = a.name or f"feng-30m {a.tag.lstrip('v')}"

    # 1) 建发行版（已存在就拿现成的）
    fields = {"tag_name": a.tag, "name": name, "body": body,
              "target_commitish": a.target, "prerelease": "false"}
    ctype, data = form_body({**fields, "access_token": token})
    code, resp = post(f"{API}/repos/{OWNER_REPO}/releases", data,
                      {"Content-Type": ctype}, token)
    if code in (200, 201):
        rid = resp["id"] if isinstance(resp, dict) else None
        url = resp.get("html_url", "") if isinstance(resp, dict) else ""
        print(f"✓ 发行版已创建：{redact_secrets(url, token)}")
    else:
        print(f"建发行版返回 {code}：{redact_secrets(resp, token)[:200]}")
        code2, lst = get(f"{API}/repos/{OWNER_REPO}/releases", token)
        rid = None
        if code2 == 200 and isinstance(lst, list):
            for rel in lst:
                if rel.get("tag_name") == a.tag:
                    rid = rel["id"]
                    print(f"  已存在同名发行版：{redact_secrets(rel.get('html_url', ''), token)}")
                    break
        if rid is None:
            return 1

    if a.skip_upload:
        return 0

    # 2) 传附件（>100 MB 的跳过并说明）
    dist = (ROOT / a.dist).resolve()
    files = sorted(dist.glob(f"*{a.tag}*.zip"))
    if not files:
        print(f"  ✗ {dist} 里没有 {a.tag} 的 zip")
        return 1
    failed = []
    for f in files:
        size = f.stat().st_size
        if size > SKIP_OVER:
            print(f"  跳过 {f.name}（{size/1048576:.1f} MB > Gitee 上限 100 MB）")
            continue
        ctype, data = file_body("file", f)
        url = (f"{API}/repos/{OWNER_REPO}/releases/{rid}/attach_files"
               f"?access_token={urllib.parse.quote(token)}")
        code, resp = post(url, data, {"Content-Type": ctype}, token)
        if code in (200, 201):
            print(f"  ✓ {f.name}（{size/1048576:.2f} MB）")
        else:
            print(f"  ✗ {f.name}：{code} {redact_secrets(resp, token)[:160]}")
            failed.append(f.name)

    code, rel = get(f"{API}/repos/{OWNER_REPO}/releases/tags/{a.tag}", token)
    if code == 200 and isinstance(rel, dict):
        print(f"\n完成：{redact_secrets(rel.get('html_url', ''), token)}")
    # 附件失败必须非零退出：否则自动化会把“release 缺附件”当成发布成功（A47）。
    if failed:
        print(f"\n✗ {len(failed)} 个附件上传失败：{', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
