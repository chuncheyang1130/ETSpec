"""Benchmark pipeline for accuracy evaluation."""

import os
import shutil
import json
import time
import logging
from tqdm import tqdm

from .benchmarks.registry import load_dataset, validate_benchmarks
from .benchmarks.evaluation.eval_acc import run_math_eval, run_code_eval, run_livecodebench_eval, run_mmlu_pro_eval, run_longbench_eval, run_loglikelihood_mc_eval
from .benchmarks.evaluation.eval_writing import run_writing_eval
from .utils.benchmark_utils import reset_seeds, cleanup_gpu, setup_benchmark_dir

BENCHMARK_EVALUATORS = {
    "gsm8k": run_math_eval,
    "aime": run_math_eval,
    "math-500": run_math_eval,
    "human-eval": run_code_eval,
    "mbpp": run_code_eval,
    "livecodebench": run_livecodebench_eval,
    "mmlu-pro": run_mmlu_pro_eval,
    # REAP's MC suite -- zero-shot log-likelihood, no generation
    "arc_challenge": run_loglikelihood_mc_eval,
    "arc_easy": run_loglikelihood_mc_eval,
    "boolq": run_loglikelihood_mc_eval,
    "hellaswag": run_loglikelihood_mc_eval,
    "mmlu": run_loglikelihood_mc_eval,
    "openbookqa": run_loglikelihood_mc_eval,
    "rte": run_loglikelihood_mc_eval,
    "winogrande": run_loglikelihood_mc_eval,
    "narrativeqa": run_longbench_eval,
    "qasper": run_longbench_eval,
    "multifieldqa_en": run_longbench_eval,
    "hotpotqa": run_longbench_eval,
    "2wikimqa": run_longbench_eval,
    "musique": run_longbench_eval,
    "gov_report": run_longbench_eval,
    "qmsum": run_longbench_eval,
    "multi_news": run_longbench_eval,
    "trec": run_longbench_eval,
    "triviaqa": run_longbench_eval,
    "samsum": run_longbench_eval,
    "passage_count": run_longbench_eval,
    "passage_retrieval_en": run_longbench_eval,
    "lcc": run_longbench_eval,
    "repobench_p": run_longbench_eval,
    # WildBench creative writing -- generation only, judged offline (tools/wildbench_judge.py)
    "wildbench-cw": run_writing_eval,
}

def main(
    builder,
    benchmarks=None,
    max_samples=None,
    query_version="llama",
    run_dir=None,
):
    """Run accuracy benchmarks on specified datasets."""
    reset_seeds(0)
    logging.basicConfig(level=os.environ.get("LOGLEVEL", "INFO").upper())
    
    builder.generator_profiling = True
    builder.profiling_verbose = False
    generator, tokenizer, past_kv, draft_past_kv = builder.build()
    args = builder.args
    
    # Validate benchmarks
    bench_list = benchmarks.split(",") if benchmarks is not None else []
    validate_benchmarks(bench_list)
    print(f"Benchmarks to run: {bench_list}")
    
    # Handle output directories
    if args.out_dir is not None:
        shutil.rmtree(args.out_dir, ignore_errors=True)
        print(f"Deleted old {args.out_dir}")
        os.makedirs(args.out_dir, exist_ok=True)
        
    # Run benchmarks
    log_dir_base = (
        os.path.abspath(os.path.expanduser(run_dir))
        if run_dir is not None
        else os.path.join(args.log_dir, time.strftime("%Y%m%d-%H%M%S"), "run_benchmark_acc")
    )
    for bench_name in tqdm(bench_list, desc="Running benchmarks"):
        reset_seeds(0)
        log_dir = setup_benchmark_dir(log_dir_base, bench_name, getattr(args, "settings_snapshot", None))
        print(f"Log directory: {log_dir}")
        
        dataset = load_dataset(bench_name, max_samples=max_samples, seed=0, shuffle=True, query_version=query_version)
        print(f"Running benchmark: {bench_name}, samples: {len(dataset)}")
        
        cleanup_gpu()
    
        # Evaluate
        eval_start = time.perf_counter()
        metrics_json = BENCHMARK_EVALUATORS[bench_name](generator, tokenizer, past_kv, draft_past_kv, args, dataset, log_dir, bench_name)
        eval_time_s = time.perf_counter() - eval_start
        
        cleanup_gpu()

        # Save results
        metrics_json["total_eval_time_s"] = round(eval_time_s, 3)
        metrics_json = {k: round(v, 3) if isinstance(v, float) else v for k, v in metrics_json.items()}
        with open(os.path.join(log_dir, "results.jsonl"), 'a') as f:
            json.dump({bench_name: metrics_json}, f, indent=4)
            f.write("\n")
