"""Offline vLLM inference with adaptive majority voting. Keep evaluate.py next to this file.

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/ [--mode 2-3]

Modes: greedy (1 sample), 2-3 (default), 2-3-5 (two more samples if 3 give no majority).

The puzzle text is only passed to the model. No tools, solvers or lookups.
"""
import argparse, csv, glob, hashlib, json, os, platform, tempfile, time
from collections import Counter

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # the organisers' server has one GPU
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["VLLM_NO_USAGE_STATS"] = "1"              # vLLM must not phone home

from evaluate import extract_answer, normalize_answer

SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
MAX_TOKENS = 1024
SOFT_LIMIT_S = int(os.environ.get("SOFT_LIMIT_MIN", 75)) * 60   # after this: no more voting samples
TIME_LIMIT_S = 110 * 60                              # after this: no new chunks at all
CHUNK = 256
TEMPERATURE, TOP_P = 0.7, 0.95


def answer_of(text):
    try:
        return extract_answer(text)[:64]
    except IndexError:          # evaluate.py fails on an empty 'ANSWER: ' line
        return ""


def vote_key(ans):
    for kind in ("day", "direction", "time", "decimal"):
        k = normalize_answer(ans, kind)
        if k:
            return k
    return normalize_answer(ans, "word")


def agreed(samples):
    a, b = (vote_key(answer_of(s["text"])) for s in samples[:2])
    return bool(a) and a == b


def pick(samples):
    """Majority of non-empty answers. Ties: greedy sample first, otherwise the shortest trace."""
    keyed = [(vote_key(answer_of(s["text"])), s) for s in samples]
    counts = Counter(k for k, _ in keyed if k)
    if not counts:
        return ""
    best = max(counts.values())
    tied = [(k, s) for k, s in keyed if k and counts[k] == best]
    _, s = min(tied, key=lambda x: (x[1]["sample"] != 0, x[1]["n_tokens"]))
    return answer_of(s["text"])


def has_majority(samples):
    counts = Counter(k for k in (vote_key(answer_of(s["text"])) for s in samples) if k)
    return any(n >= 2 for n in counts.values())


def weight_hashes(roots):
    out = {}
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
            if p.endswith((".safetensors", ".bin", ".pt", ".gguf")):
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for block in iter(lambda: f.read(1 << 24), b""):
                        h.update(block)
                out[p] = h.hexdigest()
    return out


def prepare_model(base, adapter, dtype, tmp):
    """Merge the adapter on CPU (as the starter kit does) and count unique parameters."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    path = base
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        model.to(getattr(torch, dtype)).save_pretrained(tmp)
        tok.save_pretrained(tmp)
        path = tmp
    return tok, path, sum(p.numel() for p in model.parameters())


def run(llm, tok, rows, jobs, gens, t0, deadline):
    """jobs = [(row_index, sample_number)]"""
    from vllm import SamplingParams
    for b in range(0, len(jobs), CHUNK):
        if time.time() - t0 > deadline:
            print(f"time guard: skipping {len(jobs) - b} generations")
            return
        chunk = jobs[b:b + CHUNK]
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": rows[i]["question"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for i, _ in chunk]
        params = [SamplingParams(temperature=TEMPERATURE if s else 0.0, top_p=TOP_P if s else 1.0,
                                 seed=1000 * s + i, max_tokens=MAX_TOKENS) for i, s in chunk]
        for (i, s), out in zip(chunk, llm.generate(prompts, params)):
            o = out.outputs[0]
            gens.setdefault(rows[i]["id"], []).append(
                {"id": rows[i]["id"], "sample": s, "n_tokens": len(o.token_ids), "text": o.text})
        print(f"{b + len(chunk)}/{len(jobs)} generations, {(time.time() - t0) / 60:.1f} min")


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--mode", choices=["greedy", "2-3", "2-3-5"], default="2-3")
    args = ap.parse_args()

    import torch, transformers, vllm
    base = os.path.join(args.weights_dir, "base")
    adapter = os.path.join(args.weights_dir, "adapter")
    adapter = adapter if os.path.isdir(adapter) else None
    dtype = "bfloat16" if torch.cuda.get_device_capability(0) >= (8, 0) else "float16"
    rows = [json.loads(l) for l in open(args.input) if l.strip()]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["question"]))
    gens = {}

    with tempfile.TemporaryDirectory() as tmp:
        tok, path, n_params = prepare_model(base, adapter, dtype, tmp)
        llm = vllm.LLM(model=path, dtype=dtype, max_model_len=4096, gpu_memory_utilization=0.85,
                       enforce_eager=(dtype == "float16"), seed=0)
        print(f"loaded ({dtype}) in {time.time() - t0:.0f}s; {len(rows)} puzzles")

        # Greedy for everyone first, so every puzzle has an answer before any voting.
        run(llm, tok, rows, [(i, 0) for i in order], gens, t0, TIME_LIMIT_S)
        if args.mode != "greedy":
            run(llm, tok, rows, [(i, 1) for i in order], gens, t0, SOFT_LIMIT_S)
            hard = [i for i in order if len(gens.get(rows[i]["id"], [])) == 2 and not agreed(gens[rows[i]["id"]])]
            print(f"escalating {len(hard)} puzzles to 3 samples")
            run(llm, tok, rows, [(i, 2) for i in hard], gens, t0, SOFT_LIMIT_S)
        if args.mode == "2-3-5":
            hard = [i for i in hard if len(gens[rows[i]["id"]]) == 3 and not has_majority(gens[rows[i]["id"]])]
            print(f"escalating {len(hard)} puzzles to 5 samples")
            run(llm, tok, rows, [(i, s) for i in hard for s in (3, 4)], gens, t0, SOFT_LIMIT_S)

    os.makedirs(args.output_dir, exist_ok=True)
    answers = {k: pick(v) for k, v in gens.items()}
    with open(os.path.join(args.output_dir, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        w.writerows([r["id"], answers.get(r["id"], "")] for r in rows)
    with open(os.path.join(args.output_dir, "generations.jsonl"), "w") as f:
        for r in rows:
            for g in gens.get(r["id"], []):
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
    mean_tok = sum(g["n_tokens"] for v in gens.values() for g in v) / max(1, len(rows))
    info = {"mode": args.mode, "n_params": n_params, "base_model": base, "adapter": adapter,
            "weight_sha256": weight_hashes([base] + ([adapter] if adapter else [])),
            "n_puzzles": len(rows), "n_answered": len(gens), "mean_generated_tokens": mean_tok,
            "replicas": 1, "gpus": [torch.cuda.get_device_name(0)], "dtype": dtype,
            "torch": torch.__version__, "transformers": transformers.__version__, "vllm": vllm.__version__,
            "python": platform.python_version(), "wall_seconds": round(time.time() - t0, 1)}
    with open(os.path.join(args.output_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"parameters: {n_params:,} | mean tokens {mean_tok:.0f} | total {info['wall_seconds']}s")


if __name__ == "__main__":
    main()
