"""
Quantization benchmark for local language models, using Ollama.

Research question:
    How do 4-bit, 8-bit and 16-bit versions of the same model differ in
    speed, memory use and accuracy, on a GPU and on a CPU?

Models:   Qwen2.5 Instruct 1.5B, 3B and 7B (q4_K_M, q8_0, fp16) from the
          Ollama library; see CONFIGS below for the exact 13 runs
Accuracy: 200 multiple-choice questions from ARC-Easy (test split)
Speed:    generation speed in tokens per second, 1 warm-up + 5 timed runs
Memory:   model size reported by Ollama and GPU memory used (nvidia-smi)

Uses only the Python standard library. Ollama must be running.
Run:  python quant_benchmark.py
Output: results_raw.json (all answers and settings) and results_summary.csv
"""

import csv
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

# ----------------------------- settings --------------------------------
HOST = "http://localhost:11434"
GPU_ONLY = ["gpu"]
BOTH = ["gpu", "cpu"]
# (size label, Ollama tag prefix, [(quantization, devices to test)])
# 6 GB of VRAM: 1.5B and 3B q4/q8 and 7B q4 fit fully on the GPU.
# 3B fp16 and 7B q8 are larger than 6 GB, so Ollama splits them between
# GPU and CPU. They are kept on purpose to show what happens at the limit.
CONFIGS = [
    ("1.5B", "qwen2.5:1.5b-instruct-",
     [("q4_K_M", BOTH), ("q8_0", BOTH), ("fp16", BOTH)]),
    ("3B", "qwen2.5:3b-instruct-",
     [("q4_K_M", BOTH), ("q8_0", GPU_ONLY), ("fp16", GPU_ONLY)]),
    ("7B", "qwen2.5:7b-instruct-",
     [("q4_K_M", BOTH), ("q8_0", GPU_ONLY)]),
]
# flat list of runs: (size label, full model tag, quantization, device)
RUNS = [
    (size, prefix + quant, quant, dev)
    for size, prefix, quants in CONFIGS
    for quant, devs in quants
    for dev in devs
]
N_QUESTIONS = 200          # must be a multiple of 100
SPEED_RUNS = 5             # measured speed runs per configuration
SPEED_TOKENS = 128         # tokens generated per speed run
SEED = 42
NUM_CTX = 2048             # same for every run so memory is comparable
SPEED_PROMPT = (
    "Write a detailed explanation of about 300 words on how a GPU differs "
    "from a CPU and why GPUs are used to train neural networks."
)
QUESTION_CACHE = "arc_easy_questions.json"
RAW_OUT = "results_raw.json"
SUMMARY_OUT = "results_summary.csv"
# -----------------------------------------------------------------------


def http_json(url, payload=None, timeout=1800):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def run_cmd(cmd):
    try:
        return subprocess.check_output(
            cmd, text=True, stderr=subprocess.STDOUT
        ).strip()
    except Exception as e:
        return f"unavailable ({e})"


def check_ollama():
    try:
        http_json(HOST + "/api/version", timeout=5)
    except Exception:
        sys.exit(
            "Cannot reach Ollama at " + HOST + ". Start the Ollama app "
            "(check the system tray) and run this script again."
        )
    tags = http_json(HOST + "/api/tags")
    have = {m["name"] for m in tags.get("models", [])}
    needed = sorted({tag for _, tag, _, _ in RUNS})
    missing = [m for m in needed if m not in have]
    if missing:
        print("These models are not downloaded yet:")
        for m in missing:
            print("   ollama pull " + m)
        sys.exit("Download them with the commands above, then run again.")


def load_questions():
    if os.path.exists(QUESTION_CACHE):
        with open(QUESTION_CACHE, encoding="utf-8") as f:
            return json.load(f)
    questions = []
    for i in range(N_QUESTIONS // 100):
        offset = i * 1100
        url = (
            "https://datasets-server.huggingface.co/rows"
            "?dataset=allenai%2Fai2_arc&config=ARC-Easy&split=test"
            f"&offset={offset}&length=100"
        )
        print(f"Downloading ARC-Easy questions (offset {offset})...")
        data = http_json(url, timeout=120)
        for item in data["rows"]:
            r = item["row"]
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            if r["answerKey"] not in labels:
                continue
            letters = "ABCDE"[: len(texts)]
            questions.append(
                {
                    "question": r["question"],
                    "texts": texts,
                    "letters": letters,
                    "answer": letters[labels.index(r["answerKey"])],
                }
            )
    with open(QUESTION_CACHE, "w", encoding="utf-8") as f:
        json.dump(questions, f)
    return questions


def make_prompt(q):
    options = "\n".join(f"{L}. {t}" for L, t in zip(q["letters"], q["texts"]))
    return (
        "Answer the following multiple-choice question. "
        "Reply with only the letter of the correct option.\n\n"
        f"Question: {q['question']}\n{options}\nAnswer:"
    )


def parse_letter(text, letters):
    for m in re.finditer(r"\b([A-E])\b", text.strip().upper()):
        if m.group(1) in letters:
            return m.group(1)
    return None


def chat(model, prompt, device, num_predict):
    options = {
        "temperature": 0,
        "seed": SEED,
        "num_ctx": NUM_CTX,
        "num_predict": num_predict,
    }
    if device == "cpu":
        options["num_gpu"] = 0  # no layers on the GPU
    elif FORCED_GPU_LAYERS is not None:
        options["num_gpu"] = FORCED_GPU_LAYERS  # fallback: fewer GPU layers
    return http_json(
        HOST + "/api/chat",
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": "15m",
            "options": options,
        },
    )


def unload_all():
    for m in http_json(HOST + "/api/ps").get("models", []):
        try:
            http_json(
                HOST + "/api/generate",
                {"model": m["name"], "keep_alive": 0},
                timeout=120,
            )
        except Exception:
            pass
    for _ in range(30):
        if not http_json(HOST + "/api/ps").get("models"):
            break
        time.sleep(1)
    time.sleep(3)


def get_ps(model):
    for m in http_json(HOST + "/api/ps").get("models", []):
        if m.get("name") == model or m.get("model") == model:
            return {"size": m.get("size"), "size_vram": m.get("size_vram")}
    return {"size": None, "size_vram": None}


def gpu_used_mib():
    out = run_cmd(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    )
    try:
        return int(out.splitlines()[0])
    except Exception:
        return None


def wilson(correct, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


FORCED_GPU_LAYERS = None  # set temporarily when a GPU run needs fewer layers


def run_with_fallback(size, model, quant, device, questions):
    """Run one configuration. If a GPU run fails to load (HTTP 500, usually
    not enough GPU memory), retry with fewer layers on the GPU."""
    global FORCED_GPU_LAYERS
    attempts = [None] if device == "cpu" else [None, 24, 18, 12, 6]
    last_error = None
    try:
        for layers in attempts:
            FORCED_GPU_LAYERS = layers
            try:
                res = run_config(size, model, quant, device, questions)
                res["gpu_layers_forced"] = layers
                return res, None
            except Exception as e:
                last_error = str(e)
                label = "auto" if layers is None else layers
                print(f"  attempt failed (GPU layers: {label}): {last_error}")
                try:
                    unload_all()
                except Exception:
                    pass
        return None, last_error
    finally:
        FORCED_GPU_LAYERS = None


def run_config(size, model, quant, device, questions):
    print(f"\n=== {model} on {device.upper()} ===")
    unload_all()
    base_gpu = gpu_used_mib()

    first = chat(model, "Say hello.", device, 8)  # loads the model
    load_s = first.get("load_duration", 0) / 1e9
    time.sleep(1)
    ps = get_ps(model)
    gpu_after_load = gpu_used_mib()

    chat(model, SPEED_PROMPT, device, SPEED_TOKENS)  # warm-up, discarded
    speeds = []
    for i in range(SPEED_RUNS):
        r = chat(model, SPEED_PROMPT, device, SPEED_TOKENS)
        tps = r["eval_count"] / (r["eval_duration"] / 1e9)
        speeds.append(tps)
        print(f"  speed run {i + 1}/{SPEED_RUNS}: {tps:.1f} tokens/s")
    gpu_after_speed = gpu_used_mib()

    correct = unparsed = 0
    latencies = []
    per_question = []
    for i, q in enumerate(questions, 1):
        t0 = time.time()
        r = chat(model, make_prompt(q), device, 8)
        latencies.append((time.time() - t0) * 1000)
        text = r["message"]["content"]
        pred = parse_letter(text, q["letters"])
        if pred is None:
            unparsed += 1
        ok = pred == q["answer"]
        correct += ok
        per_question.append({"pred": pred, "answer": q["answer"], "ok": ok})
        if i % 50 == 0:
            print(f"  accuracy questions {i}/{len(questions)}: {correct / i:.3f}")

    n = len(questions)
    lo, hi = wilson(correct, n)
    gpu_delta = None
    if base_gpu is not None and gpu_after_load is not None:
        peak = max(x for x in (gpu_after_load, gpu_after_speed) if x is not None)
        gpu_delta = peak - base_gpu
    gb = lambda b: None if b is None else round(b / 1e9, 2)
    return {
        "params": size,
        "device": device,
        "quant": quant,
        "model": model,
        "gpu_share_pct": (
            round(100 * ps["size_vram"] / ps["size"]) if ps["size"] else None
        ),
        "model_size_gb": gb(ps["size"]),
        "size_in_vram_gb": gb(ps["size_vram"]),
        "gpu_memory_increase_mib": gpu_delta,
        "load_time_s": round(load_s, 2),
        "tokens_per_s_mean": round(statistics.mean(speeds), 2),
        "tokens_per_s_sd": round(statistics.stdev(speeds), 2) if len(speeds) > 1 else 0.0,
        "tokens_per_s_min": round(min(speeds), 2),
        "tokens_per_s_max": round(max(speeds), 2),
        "accuracy": round(correct / n, 4),
        "accuracy_ci95_low": round(lo, 4),
        "accuracy_ci95_high": round(hi, 4),
        "n_questions": n,
        "unparsed_answers": unparsed,
        "avg_question_latency_ms": round(statistics.mean(latencies), 1),
        "speed_runs": [round(s, 2) for s in speeds],
        "per_question": per_question,
    }


def main():
    drive = os.path.splitdrive(os.path.abspath(os.getcwd()))[0].upper()
    if drive == "C:":
        sys.exit(
            "You are running from the C drive. Open PowerShell, run "
            "'cd D:\\ai-experiment' and start the script again, so that all "
            "result files are written to D."
        )
    check_ollama()
    questions = load_questions()
    print(f"Loaded {len(questions)} questions.")

    system_info = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "os": platform.platform(),
        "ollama_version": run_cmd(["ollama", "--version"]),
        "gpu": run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,power.limit",
                "--format=csv,noheader",
            ]
        ),
        "settings": {
            "runs": [f"{s} {q} {d}" for s, _, q, d in RUNS],
            "n_questions": N_QUESTIONS,
            "speed_runs": SPEED_RUNS,
            "speed_tokens": SPEED_TOKENS,
            "seed": SEED,
            "num_ctx": NUM_CTX,
            "temperature": 0,
        },
    }

    results = []
    if os.path.exists(RAW_OUT):  # resume after an interruption
        try:
            with open(RAW_OUT, encoding="utf-8") as f:
                results = json.load(f)["results"]
            print(f"Resuming: {len(results)} runs already finished.")
        except Exception:
            results = []
    done = {(r["model"], r["device"]) for r in results}
    failures = []
    for size, model, quant, device in RUNS:
        if (model, device) in done:
            continue
        res, err = run_with_fallback(size, model, quant, device, questions)
        if res is None:
            failures.append(f"{size} {quant} {device}: {err}")
            print("  FAILED. Moving on to the next run.")
            continue
        results.append(res)
        with open(RAW_OUT, "w", encoding="utf-8") as f:
            json.dump({"system": system_info, "results": results}, f, indent=1)
    try:
        unload_all()
    except Exception:
        pass
    if failures:
        print("\nRuns that failed (run the script again to retry them):")
        for line in failures:
            print("  " + line)

    cols = [
        "params", "device", "quant", "gpu_share_pct", "gpu_layers_forced",
        "model_size_gb", "size_in_vram_gb",
        "gpu_memory_increase_mib", "load_time_s", "tokens_per_s_mean",
        "tokens_per_s_sd", "tokens_per_s_min", "tokens_per_s_max",
        "accuracy", "accuracy_ci95_low", "accuracy_ci95_high",
        "n_questions", "unparsed_answers", "avg_question_latency_ms",
    ]
    with open(SUMMARY_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    print("\n" + "=" * 70)
    print(f"{'params':<7}{'device':<7}{'quant':<9}{'size GB':<9}{'VRAM GB':<9}"
          f"{'tok/s':<16}{'accuracy':<10}")
    for r in results:
        print(f"{r['params']:<7}{r['device']:<7}{r['quant']:<9}"
              f"{str(r['model_size_gb']):<9}"
              f"{str(r['size_in_vram_gb']):<9}"
              f"{r['tokens_per_s_mean']:<6}+-{r['tokens_per_s_sd']:<7}"
              f"{r['accuracy']:<10}")
    print("\nDone. Results written to " + SUMMARY_OUT + " and " + RAW_OUT + ".")


if __name__ == "__main__":
    main()
