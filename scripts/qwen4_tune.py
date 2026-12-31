#!/usr/bin/env python3
"""Benchmark Qwen4-35B-A3B llama-server configs on the current EPYC runner."""
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

WORK = Path("/home/runner/qwen4chat")
LLAMA = WORK / "llama" / "llama-server"
IQ2 = WORK / "model" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
IQ1 = WORK / "model" / "UD-IQ1_S" / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
PORT = 8080

PROMPT = (
    "请阅读下面这段材料，然后用大约一百五十字概括它的核心观点。"
    "混合专家模型通过在每一层设置多个前馈专家网络，并由门控网络根据输入动态选择少数几个专家参与计算，"
    "从而在保持模型总参数量很大的同时显著降低单次推理的激活参数量。近年来，稀疏混合专家架构被广泛应用于"
    "大语言模型，因为它在训练成本、推理吞吐和模型容量之间提供了较好的折中。然而，专家负载不均衡、通信开销、"
    "路由不稳定以及微调困难等问题仍然存在。工程实践中通常需要结合负载均衡损失、专家并行、容量因子调整以及"
    "量化压缩等手段，才能在有限硬件资源上获得理想的吞吐和延迟表现。"
)

CONFIGS = [
    {"name": "iq2xxs_t4_b512_ub128", "model": IQ2, "t": 4, "b": 512, "ub": 128, "mtp": 0},
    {"name": "iq2xxs_t4_b1024_ub256", "model": IQ2, "t": 4, "b": 1024, "ub": 256, "mtp": 0},
    {"name": "iq2xxs_t4_b2048_ub512", "model": IQ2, "t": 4, "b": 2048, "ub": 512, "mtp": 0},
    {"name": "iq2xxs_t3_b1024_ub256", "model": IQ2, "t": 3, "b": 1024, "ub": 256, "mtp": 0},
    {"name": "iq2xxs_t2_b1024_ub256", "model": IQ2, "t": 2, "b": 1024, "ub": 256, "mtp": 0},
    {"name": "iq2xxs_t4_b1024_ub256_mtp2", "model": IQ2, "t": 4, "b": 1024, "ub": 256, "mtp": 2},
    {"name": "iq2xxs_t4_b1024_ub256_mtp3", "model": IQ2, "t": 4, "b": 1024, "ub": 256, "mtp": 3},
    {"name": "iq1s_t4_b1024_ub256", "model": IQ1, "t": 4, "b": 1024, "ub": 256, "mtp": 0},
    {"name": "iq1s_t4_b1024_ub256_mtp2", "model": IQ1, "t": 4, "b": 1024, "ub": 256, "mtp": 2},
]


def post_chat(messages, max_tokens, timeout=900):
    payload = {
        "model": "bench",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_health(proc, timeout=240):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def run_config(c):
    res = {"name": c["name"], "t": c["t"], "b": c["b"], "ub": c["ub"], "mtp": c["mtp"]}
    if not Path(c["model"]).exists():
        res["error"] = f"missing model {c['model']}"
        return res
    log_path = WORK / "logs" / f"tune-{c['name']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(LLAMA), "-m", str(c["model"]), "--alias", "bench",
        "-c", "8192", "-b", str(c["b"]), "-ub", str(c["ub"]),
        "-t", str(c["t"]), "-tb", str(c["t"]), "-ngl", "0", "-np", "1",
        "-fa", "on", "--jinja", "--reasoning", "off",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    if c["mtp"]:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(c["mtp"])]
    res["cmd"] = " ".join(cmd)
    t_load = time.time()
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            if not wait_health(proc):
                res["error"] = "server failed to become healthy"
                return res
            res["load_s"] = round(time.time() - t_load, 1)
            # warmup
            post_chat([{"role": "user", "content": "你好"}], 8, timeout=300)
            # measured run (fresh prompt, no prompt cache)
            t0 = time.time()
            resp = post_chat([{"role": "user", "content": PROMPT}], 128, timeout=900)
            wall = time.time() - t0
            msg = resp["choices"][0]["message"]
            timings = resp.get("timings") or {}
            res["ok"] = bool((msg.get("content") or "").strip())
            res["wall_s"] = round(wall, 2)
            res["prompt_tps"] = round(timings.get("prompt_per_second", 0), 2)
            res["decode_tps"] = round(timings.get("predicted_per_second", 0), 2)
            res["predicted_n"] = timings.get("predicted_n")
            res["prompt_n"] = timings.get("prompt_n")
            res["draft_n"] = timings.get("draft_n")
            res["draft_n_accepted"] = timings.get("draft_n_accepted")
            res["usage"] = resp.get("usage")
            res["timings"] = timings
            res["preview"] = (msg.get("content") or "")[:60]
        except Exception as e:
            res["error"] = repr(e)
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            time.sleep(2)
    if "error" in res:
        try:
            lines = log_path.read_text(errors="replace").splitlines()[-12:]
            res["log_tail"] = "\n".join(lines)
        except Exception:
            pass
    return res


def main():
    out = Path("/home/runner/qwen4chat/tune-results.jsonl")
    results = []
    for c in CONFIGS:
        print(f"=== running {c['name']} ===", flush=True)
        r = run_config(c)
        print(json.dumps({k: v for k, v in r.items() if k not in ("cmd", "timings", "log_tail")}, ensure_ascii=False), flush=True)
        if "error" in r:
            print("ERROR:", r["error"], flush=True)
            print(r.get("log_tail", ""), flush=True)
        with open(out, "a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        results.append(r)
        time.sleep(3)

    lines = [
        "# Qwen4-35B-A3B CPU tuning results",
        "",
        "| config | threads | batch | ubatch | MTP | load s | prompt tok/s | decode tok/s | draft accepted | note |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        note = r.get("error", "ok" if r.get("ok") else "empty reply")
        acc = ""
        if r.get("draft_n"):
            acc = f"{r.get('draft_n_accepted')}/{r.get('draft_n')}"
        lines.append(
            f"| {r['name']} | {r['t']} | {r['b']} | {r['ub']} | {r['mtp'] or '-'} | {r.get('load_s','-')} | "
            f"{r.get('prompt_tps','-')} | {r.get('decode_tps','-')} | {acc or '-'} | {note} |"
        )
    md = "\n".join(lines) + "\n"
    Path("/home/runner/qwen4chat/tune-results.md").write_text(md)
    print(md, flush=True)


if __name__ == "__main__":
    main()
