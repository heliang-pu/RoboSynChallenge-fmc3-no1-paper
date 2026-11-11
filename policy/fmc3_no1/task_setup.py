"""Per-task setup around deploy_policy.get_model.

The official evaluator (scripts/eval_policy.py) passes the whole deploy_policy.yml (plus any ``--overrides``) to
``get_model`` as ``usr_args``; ``task_name`` is always set by then. ``prepare_task`` runs first and

1. fills ``train_config_name``, ``model_name``, ``checkpoint_id``, ``pi0_step``, ``prompt`` and (optional)
   ``gripper_action_scale`` from the task's entry in ``task_models`` (values given explicitly on the command line are
   kept);
2. checks that the downloaded checkpoint is present and matches checkpoints.sha256 (``checkpoint_root`` points at
   another local copy instead) and sets ``checkpoint_root`` / ``checkpoint_path``; nothing is downloaded here, the
   checkpoints are downloaded before the evaluation (download_checkpoints.sh);
3. copies the PaliGemma tokenizer that comes with the checkpoints into openpi's cache;
4. restricts JAX to the simulator's GPU (``gpu_id``) on multi-GPU hosts and sets its memory fraction, before the JAX
   backend initialises.
``finish_model`` then checks that JAX runs on a GPU and makes the model use the task's prompt.
"""

import os
from pathlib import Path

import checkpoint_store as store

# eval.sh sets this too; the default keeps a direct call of scripts/eval_policy.py working. Otherwise the simulator
# ends the process inside env.close(), before evaluation_metrics.json is written.
os.environ.setdefault("EMBODICHAIN_SIM_EXIT_PROCESS", "0")
XLA_MEM_FRACTION = "0.4"  # share of the GPU memory JAX preallocates (default 0.75), as in eval.sh

PER_TASK_KEYS = ("train_config_name", "model_name", "checkpoint_id", "pi0_step", "prompt", "gripper_action_scale")
OPTIONAL_KEYS = ("gripper_action_scale",)  # only set for tasks whose training data stores gripper opening fractions


def _log(message):
    print(f"[fmc3_no1] {message}", flush=True)


def _resolve_checkpoint(usr_args, task, entry):
    """(root, ckpt_dir) such that the adapter loads <root>/<train_config_name>/<model_name>/<checkpoint_id>."""
    if not store.is_auto(usr_args.get("checkpoint_root")):
        root = Path(usr_args["checkpoint_root"]).expanduser().resolve()
        sub = Path(str(usr_args["train_config_name"]), str(usr_args["model_name"]), str(usr_args["checkpoint_id"]))
        for base in (root, root / task):  # also accept the Hugging Face / cache layout, which starts with <task>/
            if (base / sub / "params").is_dir():
                return base, base / sub
        raise FileNotFoundError(f"checkpoint_root is set, but neither {root / sub}/params nor "
                                f"{root / task / sub}/params exists")
    for key in PER_TASK_KEYS[:3]:
        if str(usr_args[key]) != str(entry[key]):
            raise ValueError(f"{key}={usr_args[key]!r} differs from task_models ({entry[key]!r}); "
                             "set checkpoint_root to load a checkpoint other than the submitted one")
    ckpt_dir = store.ensure_checkpoint(usr_args, task, entry, log=_log, download=False)  # no downloads while evaluating
    return store.cache_dir(usr_args) / task, ckpt_dir


def _configure_jax(usr_args):
    """Restrict JAX to the simulator's GPU and limit its memory preallocation, before its backend initialises.

    DexSim uses gpu_id both as its Vulkan device and as its CUDA ordinal, so on multi-GPU hosts the simulator must see
    all GPUs and JAX has to be restricted separately; otherwise it would claim 75% of every visible GPU.
    """
    import jax
    from jax._src import xla_bridge

    if xla_bridge.backends_are_initialized():
        _log("JAX backend already initialised; device selection and memory fraction left as they are")
        return
    if not (os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION") or os.environ.get("XLA_CLIENT_MEM_FRACTION")):
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = XLA_MEM_FRACTION
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and "," not in visible:
        _log(f"CUDA_VISIBLE_DEVICES={visible!r} set by the caller; JAX uses the visible GPU")
        return
    # gpu_id counts within CUDA_VISIBLE_DEVICES when it is set, as for the simulator's CUDA device
    gpu = int(usr_args.get("gpu_id") or 0)
    jax.config.update("jax_cuda_visible_devices", str(gpu))
    _log(f"JAX restricted to GPU {gpu} (the simulator's gpu_id)")


def prepare_task(usr_args):
    task = usr_args.get("task_name")
    table = usr_args.get("task_models") or {}
    if task not in table:
        raise ValueError(f"fmc3_no1 has no checkpoint for task {task!r}; tasks in deploy_policy.yml: {sorted(table)}")
    entry = table[task]
    for key in PER_TASK_KEYS:
        if store.is_auto(usr_args.get(key)):
            usr_args[key] = entry.get(key) if key in OPTIONAL_KEYS else entry[key]
    root, ckpt_dir = _resolve_checkpoint(usr_args, task, entry)
    usr_args["checkpoint_root"] = str(root)
    usr_args["checkpoint_path"] = str(ckpt_dir)  # recorded in evaluation_metrics.json
    scale = usr_args.get("gripper_action_scale")
    _log(f"{task}: {usr_args['train_config_name']} / {usr_args['model_name']} / step {usr_args['checkpoint_id']}, "
         f"pi0_step {usr_args['pi0_step']}{'' if scale is None else f', gripper_action_scale {scale}'}, checkpoint {ckpt_dir}")
    _configure_jax(usr_args)
    store.ensure_tokenizer(usr_args, log=_log, download=False)


def finish_model(model, usr_args):
    import jax

    if jax.default_backend() != "gpu" and not os.environ.get("FMC3_NO1_ALLOW_CPU"):
        raise RuntimeError(f"JAX is running on {jax.default_backend()!r}, not on a GPU; inference would be far too slow. "
                           "Check the CUDA-enabled jax install (jax[cuda12]) or set FMC3_NO1_ALLOW_CPU=1 to force it.")

    # Each checkpoint covers one task and was trained and evaluated with this prompt: the instruction of the public
    # gym_config, except sample_loading, whose training prompt differs. Any other instruction would only take the
    # model out of distribution.
    prompt = str(usr_args["prompt"])
    set_language = model.set_language
    noted = []

    def set_task_prompt(instruction):
        if instruction != prompt and not noted:
            _log(f"environment instruction {instruction!r} differs from the task prompt; using {prompt!r}")
            noted.append(instruction)
        set_language(prompt)

    model.set_language = set_task_prompt
    _log(f"prompt: {prompt!r}")
