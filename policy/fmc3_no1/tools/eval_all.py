#!/usr/bin/env python3
"""One-click evaluation of all tasks with the official protocol, followed by the official leaderboard score.

Each task is one unmodified run of scripts/eval_policy.py through policy/fmc3_no1/eval.sh
(setting random, deploy_policy.yml defaults: seed 0, 100 episodes, expert feasibility check on, CPU physics,
hybrid renderer, headless). Tasks run one per GPU at a time; several GPUs run tasks in parallel.

Score (RoboSynChallenge website): Overall = 0.75 SR + 0.20 AE + 0.05 IE, averaged over tasks, with
  AE = clip(1 - average action steps / H, 0, 1) x 100  (failed episodes count as the episode limit)
  IE = clip(1 - average inference time per episode / T, 0, 1) x 100
H and T are the website constants; item_assembly is scored with both H = 361 (website) and H = 500 (gym_config).

  bash policy/fmc3_no1/eval_all.sh                                   # all tasks, GPU 0, one after another
  bash policy/fmc3_no1/eval_all.sh --gpus 0,1,2,3                    # four tasks at a time
  bash policy/fmc3_no1/eval_all.sh --tasks click_bell,water_pouring -- --max_episodes 20
  bash policy/fmc3_no1/eval_all.sh --summary eval_result/fmc3_no1_all/<run>   # recompute the summary only
Everything after "--" is passed to eval.sh (i.e. to scripts/eval_policy.py as overrides).
"""

import argparse
import datetime
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = POLICY_DIR.parents[1]
POLICY_NAME = POLICY_DIR.name

# Website constants (live_pages-app.js): episode limit H and ACT per-episode inference time T on one RTX 5090.
WEBSITE_H = {"click_bell": 361, "drawer_open_place": 900, "mixer_operating": 500, "table_rearrangement": 361,
             "water_pouring": 500, "handle_basket": 500, "items_handover": 350, "item_assembly": 361,
             "manipulate_pipette": 1000, "sample_loading": 500}
WEBSITE_T = {"table_rearrangement": 0.0576, "click_bell": 0.0669, "water_pouring": 0.0659, "handle_basket": 0.072871,
             "items_handover": 0.073577, "drawer_open_place": 0.1737, "mixer_operating": 0.0746,
             "item_assembly": 0.076987, "manipulate_pipette": 0.038962, "sample_loading": 0.04592}
# Longest tasks first, so a multi-GPU run finishes sooner.
ORDER = ["sample_loading", "drawer_open_place", "handle_basket", "items_handover", "item_assembly", "mixer_operating",
         "water_pouring", "manipulate_pipette", "table_rearrangement", "click_bell"]


def log(message):
    print(f"[eval_all {datetime.datetime.now():%H:%M:%S}] {message}", flush=True)


def latest_metrics(out, task, setting, since=0.0):
    paths = glob.glob(str(out / task / POLICY_NAME / setting / "*" / "*" / "*" / "evaluation_metrics.json"))
    paths = [p for p in paths if os.path.getmtime(p) >= since]
    return max(paths, key=os.path.getmtime) if paths else None


def complete(path):
    try:
        data = json.loads(Path(path).read_text())
        return data["summary"]["episode_count"] == data["config"]["episode_count"]
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run_tasks(args, tasks, out):
    extra = list(args.extra)
    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    slots = {g: 0 for g in gpus}
    pending = list(tasks)
    running = {}  # task -> (proc, gpu, started, log file handle)
    attempts = {t: 0 for t in tasks}
    status, metrics_of, exits = {}, {}, {t: [] for t in tasks}
    last_start = 0.0
    (out / "logs").mkdir(parents=True, exist_ok=True)
    while pending or running:
        for task, (proc, gpu, started, fh) in list(running.items()):
            if proc.poll() is None:
                continue
            fh.close()
            slots[gpu] -= 1
            del running[task]
            exits[task].append(proc.returncode)
            metrics = latest_metrics(out, task, args.setting, since=started - 1)
            if metrics and complete(metrics):
                status[task] = "done"
                metrics_of[task] = metrics
                log(f"{task} finished (exit {proc.returncode}) -> {metrics}")
            elif attempts[task] <= args.retries:
                log(f"{task} ended without complete metrics (exit {proc.returncode}); retrying, see logs/{task}.log")
                pending.insert(0, task)
            else:
                status[task] = f"failed (exit {proc.returncode})"
                log(f"{task} failed (exit {proc.returncode}); see {out / 'logs' / (task + '.log')}")
        free = [g for g in gpus if slots[g] < args.per_gpu]
        if pending and free and time.time() - last_start >= args.stagger:
            task, gpu = pending.pop(0), min(free, key=lambda g: slots[g])
            attempts[task] += 1
            cmd = ["bash", str(POLICY_DIR / "eval.sh"), task, args.setting, str(gpu), "--headless", "True",
                   "--eval_result_dir", str(out)] + extra
            fh = open(out / "logs" / f"{task}.log", "a")
            fh.write(f"# attempt {attempts[task]}: {' '.join(cmd)}\n")
            fh.flush()
            running[task] = (subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                              stdin=subprocess.DEVNULL), gpu, time.time(), fh)
            slots[gpu] += 1
            last_start = time.time()
            log(f"started {task} on GPU {gpu} (attempt {attempts[task]})")
        time.sleep(5)
    return status, metrics_of, exits


def score(sr, avg_steps, H, avg_infer, T):
    ae = min(max(1.0 - avg_steps / H, 0.0), 1.0) * 100.0
    ie = min(max(1.0 - avg_infer / T, 0.0), 1.0) * 100.0
    return ae, ie, 0.75 * sr + 0.20 * ae + 0.05 * ie


def summarize(out, tasks, setting, metrics_of=None, exits=None):
    """metrics_of: this run's metrics per task (None = newest file in out, for --summary); exits: exit codes per attempt."""
    rows, overall, overall_web_h = [], [], []
    for task in tasks:
        path = latest_metrics(out, task, setting) if metrics_of is None else metrics_of.get(task)
        if not path or not complete(path):
            rows.append(dict(task=task, status="missing" if not path else "incomplete", metrics=path))
            continue
        data = json.loads(Path(path).read_text())
        s = data["summary"]
        h_code = int(data["config"]["timeout_action_steps"])
        sr = 100.0 * s["success_rate"]
        avg_infer = s.get("average_inference_time_per_episode_seconds") or 0.0
        ae, ie, ov = score(sr, s["average_action_steps"], h_code, avg_infer, WEBSITE_T[task])
        row = dict(task=task, status="done", episodes=s["episode_count"], successes=s["success_count"], SR=round(sr, 2),
                   avg_action_steps=round(s["average_action_steps"], 2), H=h_code, AE=round(ae, 2), IE=round(ie, 2),
                   Overall=round(ov, 2), avg_inference_per_episode_s=round(avg_infer, 4),
                   seeds_tried=data.get("feasibility_filter", {}).get("candidate_seed_attempt_count"),
                   checkpoint=data["config"].get("checkpoint_path"), metrics=path,
                   exit_codes=(exits or {}).get(task))
        overall.append(ov)
        if WEBSITE_H[task] != h_code:
            # The website scores every task with its own H (item_assembly: 361, gym_config: 500):
            # (a) its formula on this run: same SR, AE = clip(1 - average steps / H_website);
            # (b) if episodes were cut at H_website: a success needs fewer than H_website steps (EmbodiChain
            #     truncates when elapsed_steps >= H), failures count as H_website.
            hw = WEBSITE_H[task]
            ae_a, ie_a, ov_a = score(sr, s["average_action_steps"], hw, avg_infer, WEBSITE_T[task])
            eps = data.get("episodes", [])
            ok = [e["success"] and e["action_steps"] < hw for e in eps]
            sr_b = 100.0 * sum(ok) / len(eps)
            steps_b = sum(e["action_steps"] if o else hw for e, o in zip(eps, ok)) / len(eps)
            ae_b, ie_b, ov_b = score(sr_b, steps_b, hw, avg_infer, WEBSITE_T[task])
            row["website_H"] = dict(H=hw, website_formula=dict(SR=round(sr, 2), AE=round(ae_a, 2), Overall=round(ov_a, 2)),
                                    truncated_at_H=dict(SR=round(sr_b, 2), AE=round(ae_b, 2), Overall=round(ov_b, 2)))
            overall_web_h.append(ov_a)
        else:
            overall_web_h.append(ov)
        rows.append(row)
    done = [r for r in rows if r["status"] == "done"]
    mean = sum(overall) / len(overall) if overall else None
    mean_w = sum(overall_web_h) / len(overall_web_h) if overall_web_h else None
    summary = dict(policy=POLICY_NAME, setting=setting, generated=datetime.datetime.now().astimezone().isoformat(),
                   tasks=rows, tasks_done=len(done), tasks_total=len(tasks), mean_overall=mean,
                   mean_overall_website_H=mean_w,
                   formula="Overall = 0.75 SR + 0.20 AE + 0.05 IE; AE/IE from averages, clipped to [0, 100]")
    if mean is None:
        head = "No task has complete metrics yet."
    elif len(done) == len(tasks):
        head = f"All {len(tasks)} tasks complete. Mean Overall = {mean:.2f} (H from gym_config); {mean_w:.2f} with the website H values."
    else:
        head = (f"Only {len(done)}/{len(tasks)} tasks complete. Mean Overall of the completed tasks = {mean:.2f}; "
                f"counting the missing tasks as 0: {sum(overall) / len(tasks):.2f}.")
    summary["mean_overall_missing_as_zero"] = sum(overall) / len(tasks) if overall else 0.0
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = [f"# {POLICY_NAME} - official-protocol evaluation ({setting})", "", head,
             "", "| task | episodes | SR % | avg steps / H | AE | IE | Overall | website H |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["status"] != "done":
            lines.append(f"| {r['task']} | {r['status']} | | | | | | |")
            continue
        web = r.get("website_H")
        web_s = (f"H={web['H']}: Overall {web['website_formula']['Overall']:.2f} (website formula); "
                 f"{web['truncated_at_H']['Overall']:.2f} if cut at {web['H']} steps (SR {web['truncated_at_H']['SR']:.1f})"
                 if web else "same")
        codes = r.get("exit_codes")
        note = f" (runs: exit {', '.join(map(str, codes))})" if codes and (len(codes) > 1 or codes[-1] != 0) else ""
        lines.append(f"| {r['task']}{note} | {r['successes']}/{r['episodes']} | {r['SR']:.1f} | {r['avg_action_steps']:.1f} / {r['H']} | "
                     f"{r['AE']:.1f} | {r['IE']:.1f} | **{r['Overall']:.2f}** | {web_s} |")
    lines += ["", summary["formula"] + "; T = official ACT per-episode inference time on one RTX 5090.", ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="all", help="comma-separated task names (default: all tasks in deploy_policy.yml)")
    ap.add_argument("--setting", default="random")
    ap.add_argument("--gpus", default="0", help="comma-separated physical GPU indices to use")
    ap.add_argument("--per-gpu", type=int, default=1, help="tasks per GPU at the same time")
    ap.add_argument("--stagger", type=float, default=60.0, help="seconds between two starts (renderer initialisation)")
    ap.add_argument("--retries", type=int, default=1, help="re-runs of a task that exits without complete metrics")
    ap.add_argument("--out", default="", help="results directory (default eval_result/fmc3_no1_all/<timestamp>)")
    ap.add_argument("--summary", default="", help="only recompute the summary of an existing results directory")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="-- followed by overrides for eval.sh, e.g. -- --max_episodes 20")
    args = ap.parse_args()
    if args.extra and args.extra[0] == "--":
        args.extra = args.extra[1:]
    if not [g for g in args.gpus.split(",") if g.strip()] or args.per_gpu < 1:
        sys.exit("--gpus needs at least one GPU index and --per-gpu must be >= 1")

    try:
        import yaml  # the evaluation environment has PyYAML (scripts/eval_policy.py needs it)
    except ImportError as exc:
        sys.exit(f"{exc}: run this with policy/fmc3_no1/.venv/bin/python (or bash policy/fmc3_no1/eval_all.sh)")

    known = list(yaml.safe_load((POLICY_DIR / "deploy_policy.yml").read_text())["task_models"])
    tasks = [t for t in ORDER if t in known] + [t for t in known if t not in ORDER]
    if args.tasks != "all":
        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
        unknown = sorted(set(wanted) - set(known))
        if unknown:
            sys.exit(f"unknown task(s): {unknown}; known: {known}")
        tasks = [t for t in tasks if t in wanted]
    if args.summary:
        summary = summarize(Path(args.summary).resolve(), tasks, args.setting)
        if summary["tasks_done"] != len(tasks):
            sys.exit(f"incomplete: {summary['tasks_done']}/{len(tasks)} tasks have complete metrics")
        return
    out = Path(args.out).resolve() if args.out else REPO_ROOT / "eval_result" / f"{POLICY_NAME}_all" / f"{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}"
    out.mkdir(parents=True, exist_ok=True)
    log(f"{len(tasks)} task(s) on GPU(s) {args.gpus}; results in {out}")
    status, metrics_of, exits = run_tasks(args, tasks, out)
    summary = summarize(out, tasks, args.setting, metrics_of, exits)
    failed = [t for t, s in status.items() if s != "done"]
    if failed or summary["tasks_done"] != len(tasks):
        sys.exit(f"incomplete: {failed or 'see summary.md'}")


if __name__ == "__main__":
    main()
