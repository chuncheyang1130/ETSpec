"""Open-ended generation for judge-scored benchmarks (WildBench creative writing).

Generates one response per task and writes it to <log_dir>/0.jsonl; nothing is scored here. Scoring is offline with an
LLM judge (tools/wildbench_judge.py), keyed by session_id.

Protocol (REAP, arXiv 2510.13999 App. C): reasoning disabled (generator_kwargs.enable_thinking=false), each model's own
default sampling (set by the cell: --set do_sample/temperature/top_p/top_k), at most 16,384 new tokens. A response that
hits the cap is kept as is (the judge sees the truncated text) and flagged `hit_cap`.

Optional judge-view stop (env WB_STOP_AT_JUDGE_VIEW=<words>, default 0 = off): the WildBench judge reads only the first
1000 space-separated words of a response (src/eval.py shorten(), --max_words_to_eval 1000), after dropping a leading
<think>...</think> block (tools/wildbench_judge.py clean()). With the variable set to 1000, generation stops once the
decoded response holds JUDGE_VIEW_MARGIN more spaces than that, unless a leading <think> block is still open. Tokens are
sampled one at a time, so stopping later never changes earlier ones: the text the judge reads is the same as with the
16,384-token cap, and only the stored length shrinks (flag `stopped_judge_view`). It saves the decode time of loops that
run on past what the judge reads.
"""
import gc
import json
import os
import re

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from tqdm import tqdm

from specdecodes.models.utils.wandb_logger import wandb_logger
from run.pipelines.utils.eval_utils import reset_kv
from .eval_acc import _run_warmup, _build_gen_kwargs, _init_perf, _accum_perf, _finalize_perf, _print_summary

MAX_NEW_TOKENS = 16384
JUDGE_VIEW_MARGIN = 16      # extra spaces past the judged words, so decode effects at the cut never reach them
_LEADING_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.S)   # = tools/wildbench_judge.py clean()
_OPEN_THINK = re.compile(r"^\s*<think>")


class _JudgeViewStop:
    """Stopping criterion: True once the response's judge view (first `words` words) is complete. Checked every `every`
    new tokens; returns a (batch,) bool tensor like transformers' StoppingCriteria."""

    def __init__(self, tokenizer, in_len, words, every=32):
        self.tokenizer, self.in_len, self.words, self.every = tokenizer, in_len, words, every
        self.fired = False

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[1] - self.in_len
        if n > 0 and n % self.every == 0 and not self.fired:
            text = self.tokenizer.decode(input_ids[0, self.in_len:], skip_special_tokens=True).strip()
            text = _LEADING_THINK.sub("", text, count=1)
            self.fired = not _OPEN_THINK.match(text) and text.count(" ") >= self.words + JUDGE_VIEW_MARGIN
        return torch.full((input_ids.shape[0],), self.fired, device=input_ids.device, dtype=torch.bool)


def _with_extra_criterion(generator, criterion):
    """Make generator.generate() append `criterion` to the stopping criteria it builds (instance-level, this module only)."""
    base = type(generator)._get_stopping_criteria

    def _get_stopping_criteria(*a, **k):
        crit = base(generator, *a, **k)
        if criterion[0] is not None:
            crit.append(criterion[0])
        return crit
    generator._get_stopping_criteria = _get_stopping_criteria


def run_writing_eval(generator, tokenizer, past_key_values, draft_past_key_values, args, dataset, log_dir, bench_name):
    _run_warmup(generator, tokenizer, past_key_values, draft_past_key_values, args,
                "Write a four-line poem about the sea.", max_new_tokens=64)

    enable_thinking = False
    if hasattr(args, 'generator_kwargs') and args.generator_kwargs:
        enable_thinking = bool(args.generator_kwargs.get('enable_thinking') or False)

    judge_view_words = int(os.environ.get("WB_STOP_AT_JUDGE_VIEW", "0") or 0)
    current_stop = [None]
    if judge_view_words > 0:
        _with_extra_criterion(generator, current_stop)
        print(f"[{bench_name}] judge-view stop ON: stop after {judge_view_words}+{JUDGE_VIEW_MARGIN} words "
              f"(cap {MAX_NEW_TOKENS} tokens still applies)")

    log_file = os.path.join(log_dir, "0.jsonl")
    perf = _init_perf()
    n_done = n_cap = n_short_cap = n_skip = n_view_stop = 0
    new_tokens = []
    device = "cuda:0" if generator.device == "auto" else generator.device

    for sample in tqdm(dataset, total=len(dataset), desc=f"Evaluating {bench_name}"):
        messages = sample["history"] + [{"role": "user", "content": sample["query"]}]
        tokenizer.use_default_system_prompt = True
        input_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", enable_thinking=enable_thinking
        ).to(device)
        in_len = input_ids.shape[1]
        max_new = min(MAX_NEW_TOKENS, args.max_length - in_len)
        if max_new <= 0:
            n_skip += 1
            print(f"[{bench_name}] SKIP {sample['session_id']}: prompt {in_len} tokens >= max_length {args.max_length}")
            continue
        n_short_cap += int(max_new < MAX_NEW_TOKENS)

        gen_kwargs = _build_gen_kwargs(args, past_key_values, draft_past_key_values, max_new_tokens=max_new)
        if judge_view_words > 0:
            current_stop[0] = _JudgeViewStop(tokenizer, in_len, judge_view_words)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            output_ids = generator.generate(input_ids, **gen_kwargs)
        reset_kv(past_key_values, draft_past_key_values)
        view_stop = bool(current_stop[0] is not None and current_stop[0].fired)
        n_view_stop += int(view_stop)

        out = output_ids[0][in_len:]
        n_new = int(out.shape[0])
        hit_cap = n_new >= max_new
        n_cap += int(hit_cap)
        new_tokens.append(n_new)
        response = tokenizer.decode(out, skip_special_tokens=True).strip()

        record = {**wandb_logger.log_data}
        record.update({
            "session_id": sample["session_id"],
            "history": sample["history"],
            "query": sample["query"],
            "checklist": sample["checklist"],
            "response": response,
            "input_tokens": int(in_len),
            "new_tokens": n_new,
            "max_new_tokens": int(max_new),
            "hit_cap": bool(hit_cap),
            "stopped_judge_view": view_stop,
            "peak_memory": torch.cuda.max_memory_reserved(generator.device) / (1024 ** 3),
        })
        _accum_perf(perf, record)
        with open(log_file, "a+") as f:
            json.dump(record, f)
            f.write("\n")
        n_done += 1

        del input_ids, output_ids
        gc.collect()
        torch.cuda.empty_cache()

    perf_stats = _finalize_perf(perf, generator)
    _print_summary(bench_name, perf_stats)
    mean_new = sum(new_tokens) / len(new_tokens) if new_tokens else 0.0
    print(f"\tResponses        : {n_done} written, {n_skip} skipped (prompt too long), {n_cap} hit the token cap, "
          f"{n_short_cap} with a cap below {MAX_NEW_TOKENS} (max_length {args.max_length})")
    print(f"\tMean new tokens  : {mean_new:.1f}")
    if judge_view_words > 0:
        print(f"\tJudge-view stop  : {n_view_stop} responses stopped after {judge_view_words}+{JUDGE_VIEW_MARGIN} words")
    return {
        **perf_stats,
        "n_responses": n_done,
        "n_skipped": n_skip,
        "n_hit_cap": n_cap,
        "n_short_cap": n_short_cap,
        "mean_new_tokens": float(mean_new),
        "n_stopped_judge_view": n_view_stop,
        "judge_view_words": judge_view_words,
    }
