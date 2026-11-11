#!/usr/bin/env python3
"""Prefetch and verify the per-task checkpoints and the PaliGemma tokenizer listed in deploy_policy.yml.

  python policy/fmc3_no1/tools/fetch_checkpoints.py                 # all tasks
  python policy/fmc3_no1/tools/fetch_checkpoints.py click_bell      # some tasks
  python policy/fmc3_no1/tools/fetch_checkpoints.py --verify-only   # only check what is already there
Downloads go to checkpoint_cache_dir (default policy/fmc3_no1/checkpoints, or $FMC3_NO1_CHECKPOINT_DIR); every
file is checked against checkpoints.sha256. Run it with the policy environment (bash download_checkpoints.sh does).
"""

import argparse
import sys
from pathlib import Path

try:
    import filelock  # noqa: F401
    import huggingface_hub  # noqa: F401
    import yaml
except ImportError as exc:
    sys.exit(f"{exc}: run this with policy/fmc3_no1/.venv/bin/python (or bash policy/fmc3_no1/download_checkpoints.sh)")

POLICY_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_DIR))
import checkpoint_store as store  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="*", help="task names (default: all)")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load((POLICY_DIR / "deploy_policy.yml").read_text())
    table = cfg["task_models"]
    tasks = args.tasks or list(table)
    unknown = sorted(set(tasks) - set(table))
    if unknown:
        sys.exit(f"unknown task(s): {unknown}; known: {list(table)}")
    repo, revision = store.hf_source(cfg)
    print(f"checkpoints: {store.cache_dir(cfg)}  (source: {repo}@{revision})" if repo else
          f"checkpoints: {store.cache_dir(cfg)}  (no Hugging Face source configured)")
    bad = []
    for task in tasks:
        entry = table[task]
        ckpt_dir = store.cache_dir(cfg) / store.relpath(task, entry)
        try:
            if args.verify_only:
                problem = store.check_checkpoint(ckpt_dir, entry)
                if problem:
                    raise RuntimeError(problem)
                mismatched = store.verify_sha256(store.cache_dir(cfg), task, store.relpath(task, entry))
                if mismatched:
                    raise RuntimeError(f"{len(mismatched)} file(s) do not match {store.SHA256_LIST.name}, "
                                       f"e.g. {mismatched[0]}")
            else:
                ckpt_dir = store.ensure_checkpoint(cfg, task, entry)
            print(f"  ok       {task:22s} {ckpt_dir}")
        except Exception as exc:
            bad.append(task)
            print(f"  MISSING  {task:22s} {exc}")
    try:
        have_tok = (any(store.tokenizer_ok(p) for p in (store.tokenizer_path(), store.REPO_TOKENIZER,
                                                        store.cache_dir(cfg) / store.TOKENIZER_REL))
                    if args.verify_only else store.ensure_tokenizer(cfg))
    except Exception as exc:
        have_tok = False
        print(f"  {exc}")
    print(f"tokenizer: {'ok' if have_tok else 'MISSING'}")
    if bad or not have_tok:
        sys.exit(f"{len(bad)} checkpoint(s) missing or incomplete: {bad}" if bad else "PaliGemma tokenizer missing")


if __name__ == "__main__":
    main()
