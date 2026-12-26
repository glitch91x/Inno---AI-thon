from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter

import torch
import torch.distributed as dist
import transformers
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer


def _to_text(completion) -> str:
    if isinstance(completion, list) and completion:
        last = completion[-1]
        return str(last.get("content", "")) if isinstance(last, dict) else str(last)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion or "")


class PerfCallback(TrainerCallback):
    def __init__(self):
        self.t_step = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero and (state.global_step % 5 == 0 or state.global_step == 1):
            dt = time.time() - self.t_step
            alloc = torch.cuda.memory_allocated() / 1e9
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(f"[perf] step={state.global_step}/{state.max_steps} | "
                  f"vram_alloc={alloc:.2f}GB peak={peak:.2f}GB | elapsed_block={dt:.1f}s", flush=True)
            self.t_step = time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit-dir", default="/kaggle/working/kit")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--resume-adapter", default=None,
                    help="optional existing LoRA adapter (e.g. on-policy RFT) to continue training in-place")
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--generation-batch-size", type=int, default=32)
    ap.add_argument("--max-comp-len", type=int, default=640)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--len-bonus", type=float, default=0.05)
    ap.add_argument("--len-target", type=int, default=350)
    ap.add_argument("--upsample-families", default="",
                    help="comma-separated family names to upsample (e.g. blood,direction,coding,scheduling)")
    ap.add_argument("--upsample-factor", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_start = time.time()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = int(os.environ.get("RANK", "0")) == 0

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if is_main:
        os.makedirs(args.out, exist_ok=True)

    sys.path.insert(0, args.kit_dir)
    import evaluate as ev
    import train_sft as sft

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    raw_rows = [json.loads(l) for l in open(args.train) if l.strip()]
    up_set = {f.strip() for f in args.upsample_families.split(",") if f.strip()}
    if up_set and args.upsample_factor > 1:
        pool = []
        for r in raw_rows:
            reps = args.upsample_factor if r["family"] in up_set else 1
            pool.extend([r] * reps)
    else:
        pool = raw_rows

    random.Random(args.seed).shuffle(pool)
    prompts_per_step = max(1, (args.micro_bs * args.grad_accum * world_size) // args.num_generations)
    n_prompts = min(len(pool), max(320, args.max_steps * prompts_per_step * 2))
    rows = pool[:n_prompts]

    ds_rows = [
        {
            "prompt": sft.build_prompt(tok, r["question"], thinking=False),
            "answer": r["answer"],
            "answer_type": r["answer_type"],
            "family": r["family"],
        }
        for r in rows
    ]
    train_ds = Dataset.from_list(ds_rows)
    if is_main:
        fam_dist = dict(sorted(Counter(r["family"] for r in rows).items()))
        print(f"Prepared {len(train_ds)} prompts | world_size={world_size} | "
              f"prompts/step={prompts_per_step} x G={args.num_generations} | "
              f"max_comp_len={args.max_comp_len} | len_bonus=+{args.len_bonus} (<={args.len_target} tok)", flush=True)
        print(f"Prompt family mix: {fam_dist}", flush=True)

    def accuracy_reward(completions, answer, answer_type, **kwargs):
        rewards = []
        for comp, gold_raw, atype in zip(completions, answer, answer_type):
            raw = ev.extract_answer(_to_text(comp))
            p = ev.normalize_answer(raw, atype)
            g = ev.normalize_answer(gold_raw, atype)
            rewards.append(1.0 if (p != "" and p == g) else 0.0)
        return rewards

    def format_reward(completions, **kwargs):
        rewards = []
        for comp in completions:
            raw = ev.extract_answer(_to_text(comp))
            valid = bool(raw) and len(raw) <= 64 and "\n" not in raw and "\r" not in raw
            rewards.append(0.1 if valid else 0.0)
        return rewards

    def length_bonus_reward(completions, answer, answer_type, **kwargs):
        rewards = []
        for comp, gold_raw, atype in zip(completions, answer, answer_type):
            text = _to_text(comp)
            raw = ev.extract_answer(text)
            p = ev.normalize_answer(raw, atype)
            g = ev.normalize_answer(gold_raw, atype)
            if p != "" and p == g:
                n_tok = len(tok.encode(text, add_special_tokens=False))
                rewards.append(args.len_bonus if n_tok <= args.len_target else 0.0)
            else:
                rewards.append(0.0)
        return rewards

    tf_ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if tf_ver >= (4, 56) else "torch_dtype"
    load_kw = {dtype_kw: torch.float16}
    if world_size == 1:
        load_kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    model.config.use_cache = False

    if args.resume_adapter:
        if is_main:
            print(f"Resuming trainable LoRA adapter in-place: {args.resume_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.resume_adapter, is_trainable=True)
        def _make_inputs_require_grad(module, inputs, output):
            if torch.is_grad_enabled() and isinstance(output, torch.Tensor):
                output.requires_grad_(True)
        model.get_input_embeddings().register_forward_hook(_make_inputs_require_grad)
        lora_cfg = None
    else:
        lora_cfg = LoraConfig(
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=0.0,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )

    grpo_args = GRPOConfig(
        output_dir=os.path.join(args.out, "ckpt"),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_bs,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        generation_batch_size=args.generation_batch_size,
        max_completion_length=args.max_comp_len,
        beta=args.beta,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=min(5, max(1, args.max_steps // 10)),
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        temperature=args.temperature,
        top_p=0.95,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_vllm=False,
        seed=args.seed,
    )

    torch.cuda.reset_peak_memory_stats()
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[accuracy_reward, format_reward, length_bonus_reward],
        args=grpo_args,
        train_dataset=train_ds,
        processing_class=tok,
        peft_config=lora_cfg,
        callbacks=[PerfCallback()],
    )

    if is_main:
        ref_mode = "None (PEFT disable_adapter KL anchor)" if getattr(trainer, "ref_model", None) is None else "separate ref_model copy"
        print(f"[init] beta={args.beta} | ref_model={ref_mode}", flush=True)
    out = trainer.train()
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    trainer.accelerator.wait_for_everyone()

    if trainer.is_world_process_zero():
        adapter_dir = os.path.join(args.out, "adapter")
        unwrapped = trainer.accelerator.unwrap_model(trainer.model)
        unwrapped.save_pretrained(adapter_dir)
        tok.save_pretrained(adapter_dir)

        logs_dir = sft.write_training_logs(
            args.out,
            args,
            trainer,
            t_start,
            extra={"train_loss": out.training_loss, "peak_vram_gb": round(peak_gb, 3)},
        )
        print(f"\nDONE in {time.time() - t_start:.1f}s | peak VRAM/gpu: {peak_gb:.2f} GB | logs: {logs_dir}", flush=True)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
