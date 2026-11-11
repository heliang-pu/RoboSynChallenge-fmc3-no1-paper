# ----------------------------------------------------------------------------
# Phoenix-MWA policy adapter for RoboSynChallenge (team fmc3-no1).
#
# The model runs in phoenix_worker.py under its own interpreter (setup_env.sh builds policy/phoenix/.venv_phoenix),
# driven over a stdio JSON pipe. Phoenix conditions on the current frame only, so there is no history to send back.
# Inference is serial: plan a 32-step chunk, execute phoenix_steps of it, plan again from the new observation.
#
# Rules after the model, all in this file and all applied inside eval() (the finals FAQ item 17 allows rules after the
# policy that read only obs, and smoothing inside policy/):
# - ActionGuard (phoenix_guard), on every action before env.step: joint limits, a per-step joint limit and the gripper
#   squeeze. The organizers send actions to the arms as they are (10 Hz through the AgileX SDK, no interpolation,
#   limiting or filtering, the SDK's default gripper force), so the policy does these itself.
# - The stall rule (phoenix_stall_*), on the model input: after no progress, the top camera is blacked out.
# - The nudge (phoenix_nudge), on the model output: the second chunk in a row that plans almost no motion is replaced
#   by a small move along the last motion direction.
#
# Unified eval interface:
#   get_model(usr_args) -> model
#   eval(env, model, obs) -> (obs, info, truncated, inference_times)
#   reset_model(model) -> None
# ----------------------------------------------------------------------------

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from policy.inference_timing import finish_inference
from policy.inference_timing import start_inference

POLICY_ROOT = Path(__file__).resolve().parent
REPO_ROOT = POLICY_ROOT.parents[1]
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
GRIPPER_DIMS = [6, 13]
ARM_DIMS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
# phoenix_stall_steps: no progress = every joint within STALL_RAD and both grippers within STALL_GRIPPER (opening
# fraction) of where they were that many env steps before
STALL_RAD = 0.02
STALL_GRIPPER = 0.05
FINGER_M = 0.05  # metres per finger of a fully open gripper (the simulator's travel)
# Per joint of one arm: the PiPER's, with joints 4-6 set for the real arm (FAQ item 21).
JOINT_LIMITS_RAD = np.array(
    [
        [-2.6179938, 2.6179938],
        [0.0, 3.1415926],
        [-2.9670597, 0.0],
        [-1.81, 1.81],
        [-1.35, 1.35],
        [-2.82, 2.82],
    ]
)
JOINT_LIMIT_MARGIN_RAD = 0.02
RESQUEEZE_DROP = 0.03  # after an empty close, squeeze again only for a command this much narrower
# phoenix_nudge (the model author's rule): when NUDGE_CHUNKS chunks in a row plan almost no motion -- every arm joint's
# range inside the chunk and its step from the last command below NUDGE_STILL_RAD, the grippers within
# NUDGE_STILL_GRIPPER (opening fraction) -- the last of them is replaced by a small move along the last clear motion
# direction (the joint that moved most goes NUDGE_RAD, the others in proportion; grippers as planned).
NUDGE_STILL_RAD = 0.01
NUDGE_STILL_GRIPPER = 0.02
NUDGE_CHUNKS = 2
NUDGE_RAD = 0.03


class ActionGuard:
    """Joint limits, a per-step joint limit and the gripper squeeze, applied to every action before env.step.

    Env units in and out: 14-D, joints in radians, grippers in metres per finger (0 closed .. 0.05 open); the measured
    state from the observation has the grippers as opening fractions (0 .. 1).

    ``start(state)`` at the start of every eval call (the arms may have moved meanwhile, e.g. under an operator): the
    first action may move at most ``max_step_rad`` from the measured joints, the next ones from the previous action.
    ``observe(state)`` after every env.step (the empty-close check reads the measured gripper).

    Squeeze: a gripper command below ``close_below`` (opening fraction) for ``close_steps`` steps in a row goes out as
    fully closed, so the gripper squeezes instead of stopping at about the object's width; it opens again once the
    command rises ``release_margin`` above the threshold. ``empty_below`` > 0: a
    squeezing gripper that closed below it held nothing, so it goes back to the model's opening.
    """

    def __init__(
        self,
        *,
        close_below: float = 0.0,
        close_steps: int = 2,
        release_margin: float = 0.05,
        empty_below: float = 0.0,
        max_step_rad: float = 0.3,
        joint_limits_rad: np.ndarray = JOINT_LIMITS_RAD,
    ) -> None:
        self.close_below = max(0.0, float(close_below))
        self.close_steps = max(1, int(close_steps))
        self.release_margin = max(0.0, float(release_margin))
        self.empty_below = max(0.0, float(empty_below))
        self.max_step_rad = float(max_step_rad)
        limits = np.asarray(joint_limits_rad, dtype=np.float64)
        both = np.concatenate([limits, limits])  # left arm, right arm
        self.low = both[:, 0] + JOINT_LIMIT_MARGIN_RAD
        self.high = both[:, 1] - JOINT_LIMIT_MARGIN_RAD
        self.reset()

    def reset(self) -> None:
        self._ref: np.ndarray | None = None
        self._measured: np.ndarray | None = None
        self._below = dict.fromkeys(GRIPPER_DIMS, 0)
        self._squeezing = dict.fromkeys(GRIPPER_DIMS, False)
        self._squeezed_for = dict.fromkeys(GRIPPER_DIMS, 0)
        self._missed_at: dict[int, float | None] = dict.fromkeys(GRIPPER_DIMS, None)

    def start(self, state) -> None:
        state = np.asarray(state, dtype=np.float64).reshape(-1)
        self._ref = state[ARM_DIMS].copy()
        self._measured = state

    def observe(self, state) -> None:
        self._measured = np.asarray(state, dtype=np.float64).reshape(-1)

    def __call__(self, action) -> np.ndarray:
        action = np.asarray(action, dtype=np.float64).reshape(-1).copy()
        arm = action[ARM_DIMS]
        limited = np.clip(arm, self.low, self.high)
        if self._ref is not None and self.max_step_rad > 0:
            limited = self._ref + np.clip(limited - self._ref, -self.max_step_rad, self.max_step_rad)
        action[ARM_DIMS] = limited
        self._ref = limited
        for dim in GRIPPER_DIMS:
            if self._squeeze(dim, float(action[dim]) / FINGER_M):
                action[dim] = 0.0
        return action.astype(np.float32)

    def _squeeze(self, dim: int, command: float) -> bool:
        """Whether gripper ``dim`` goes out fully closed for this command (an opening fraction)."""
        threshold, margin = self.close_below, self.release_margin
        if threshold <= 0.0:
            return False
        if command >= threshold + margin:  # opened: the next grasp may squeeze again
            self._missed_at[dim] = None
        self._below[dim] = self._below[dim] + 1 if command < threshold else 0
        if self._squeezing[dim]:
            self._squeezed_for[dim] += 1
            if (
                self.empty_below > 0.0
                and self._squeezed_for[dim] > 2
                and self._measured is not None
                and self._measured[dim] < self.empty_below
            ):
                self._squeezing[dim], self._missed_at[dim] = False, command
                return False
            self._squeezing[dim] = command < threshold + margin
        elif self._below[dim] >= self.close_steps and (
            self._missed_at[dim] is None or command < self._missed_at[dim] - RESQUEEZE_DROP
        ):
            self._squeezing[dim], self._squeezed_for[dim] = True, 0
        return self._squeezing[dim]


def _per_task(value, task: str, default):
    """A deploy_policy.yml setting given for every task, or per task ({task: value, default: value})."""
    if isinstance(value, dict):
        return value.get(task, value.get("default", default))
    return default if value in (None, "") else value


def guard_from_usr_args(usr_args: dict) -> ActionGuard | None:
    """The guard deploy_policy.yml's phoenix_guard_* settings describe for usr_args' task (None: phoenix_guard off)."""
    if str(usr_args.get("phoenix_guard", True)).lower() in ("false", "0", "no", "off"):
        return None
    task = str(usr_args.get("task_name") or "")
    return ActionGuard(
        close_below=float(_per_task(usr_args.get("phoenix_gripper_close_below"), task, 0.0)),
        close_steps=int(_per_task(usr_args.get("phoenix_gripper_close_steps"), task, 2)),
        release_margin=float(_per_task(usr_args.get("phoenix_gripper_release_margin"), task, 0.05)),
        empty_below=float(_per_task(usr_args.get("phoenix_gripper_empty_below"), task, 0.0)),
        max_step_rad=float(_per_task(usr_args.get("phoenix_max_step_rad"), task, 0.3)),
    )


def stalled(before: np.ndarray, after: np.ndarray) -> bool:
    """True when the arms made no progress from state ``before`` to state ``after`` (14-D, the units of qpos)."""
    moved = np.abs(np.asarray(after, dtype=np.float32) - np.asarray(before, dtype=np.float32))
    return bool(moved[ARM_DIMS].max() < STALL_RAD and moved[GRIPPER_DIMS].max() < STALL_GRIPPER)


def default_worker_python() -> str:
    """Phoenix's interpreter: $PHOENIX_PYTHON, else setup_env.sh's policy/phoenix/.venv_phoenix."""
    if os.environ.get("PHOENIX_PYTHON"):
        return os.environ["PHOENIX_PYTHON"]
    venv_python = POLICY_ROOT / ".venv_phoenix" / "bin" / "python"
    return str(venv_python) if venv_python.exists() else sys.executable


def repo_path(value) -> Path:
    """A deploy_policy.yml path: absolute, ~, or relative to the repository root."""
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def with_task_settings(usr_args: dict) -> dict:
    """usr_args with deploy_policy.yml's phoenix_task_settings[task_name] put over the defaults: each task's weights
    (checkpoint_dir, phoenix_step) and deploy settings. The organizers' real-robot names (Real_click_bell) mean the
    same tasks. There are no default weights: another task name is an error, unless checkpoint_dir is given."""
    task = str(usr_args.get("task_name") or "").removeprefix("Real_")
    table = usr_args.get("phoenix_task_settings") or {}
    settings = table.get(task) or {}
    if not settings and not usr_args.get("checkpoint_dir"):
        raise ValueError(
            f"task_name {usr_args.get('task_name')!r} has no weights: use one of {sorted(table)}, with or without Real_"
        )
    return {**usr_args, "task_name": task, **settings}


def _to_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _any_true(value) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(value.any().item())
    if isinstance(value, np.ndarray):
        return bool(value.any())
    return bool(value)


def _extract_image(obs, camera: str) -> np.ndarray:
    """One camera of env 0 as contiguous HWC uint8 RGB."""
    image = _to_numpy(obs["sensor"][camera]["color"])[0]
    if image.ndim != 3:
        raise ValueError(f"expected HWC image for {camera}, got {image.shape}")
    image = image[..., :3]
    if np.issubdtype(image.dtype, np.floating):
        if float(np.nanmax(image)) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255)
    return np.ascontiguousarray(image.astype(np.uint8))


def encode_obs(obs) -> dict[str, np.ndarray]:
    """Environment observation -> the arrays phoenix_worker.py reads (state = robot/qpos)."""
    encoded = {cam: _extract_image(obs, cam) for cam in CAMERAS}
    encoded["state"] = _to_numpy(obs["robot"]["qpos"])[0].astype(np.float32).reshape(-1)
    return encoded


def format_env_action(action, env) -> torch.Tensor:
    """Absolute 14-D joint target -> (1, D) tensor on the env device."""
    action_array = np.asarray(action, dtype=np.float32).reshape(-1)
    env_action_dim = int(np.prod(env.unwrapped.single_action_space.shape))
    if action_array.shape[0] < env_action_dim:
        raise ValueError(f"policy action has dim {action_array.shape[0]}, env expects {env_action_dim}")
    action_tensor = torch.as_tensor(action_array[:env_action_dim], dtype=torch.float32, device=env.unwrapped.device)
    return action_tensor.unsqueeze(0)


def worker_command(usr_args: dict, python_bin: str) -> list[str]:
    """The phoenix_worker.py command line for a deploy_policy.yml / --overrides dict."""
    if not str(usr_args.get("checkpoint_dir") or ""):
        raise ValueError("set checkpoint_dir (a weights folder)")
    run_dir = repo_path(usr_args["checkpoint_dir"])
    if not (run_dir / "config.yaml").is_file():
        raise FileNotFoundError(f"{run_dir} is not a weights folder (no config.yaml)")
    cmd = [python_bin, str(POLICY_ROOT / "phoenix_worker.py"), "--run-dir", str(run_dir), "--device", "cuda:0",
           "--step", str(int(usr_args.get("phoenix_step", 0) or 0)),
           "--replan-steps", str(int(usr_args.get("phoenix_steps", 10))),
           "--denoise-steps", str(int(usr_args.get("phoenix_denoise_steps", 5))),
           "--seed", str(int(usr_args.get("phoenix_seed", 0)))]  # fmt: skip
    for key, flag in (("phoenix_encoders", "--encoders"), ("phoenix_wan_base", "--wan-base")):
        if usr_args.get(key):
            cmd += [flag, str(repo_path(usr_args[key]))]
    return cmd


class PhoenixClient:
    """Drives phoenix_worker.py over a stdio JSON pipe."""

    def __init__(self, usr_args: dict):
        self.python_bin = default_worker_python()
        prompts = usr_args.get("phoenix_prompts") or {}
        # this task's prompt (the T5 cache is keyed by it), else the environment's instruction
        self.prompt = str(prompts.get(usr_args.get("task_name"), "") or "")
        # the model's gripper output is an opening fraction (0 closed, 1 open): the environment takes metres per finger
        self.gripper_scale = float(usr_args.get("phoenix_gripper_scale", 0.05))
        self.steps = int(usr_args.get("phoenix_steps", 10))
        # the model sees one frame, so where it predicts "wait" it gets the same frame back and may wait again: a chunk
        # requested after no progress over phoenix_stall_steps env steps is planned with cam_high black for
        # phoenix_stall_cover_chunks chunks, then one chunk as is, and again while there is no progress
        self.stall_steps = int(usr_args.get("phoenix_stall_steps", 0) or 0)
        self.cover_chunks = max(1, int(usr_args.get("phoenix_stall_cover_chunks", 2)))
        self.guard = guard_from_usr_args(usr_args)
        self.history: list[tuple[int, np.ndarray]] = []  # (env steps executed before the chunk, state then)
        self.executed = self.stalls = 0
        self.nudge = str(usr_args.get("phoenix_nudge", False)).lower() in ("1", "true", "yes", "on")
        self.nudged = self.still_chunks = 0
        self.last_motion: np.ndarray | None = None
        self.last_command: np.ndarray | None = None
        worker_env = os.environ.copy()
        # the simulator cannot be pinned with CUDA_VISIBLE_DEVICES; only the worker gets the mask
        worker_env["CUDA_VISIBLE_DEVICES"] = str(usr_args.get("phoenix_cuda_visible_devices", usr_args.get("gpu_id", 0)))
        worker_env.pop("PYTHONPATH", None)  # the evaluation environment's paths must not leak into the worker
        self.proc = subprocess.Popen(worker_command(usr_args, self.python_bin), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=None, text=True, bufsize=1, env=worker_env)  # fmt: skip
        atexit.register(self.close)
        self.info = self._rpc({"cmd": "info"})["info"]
        print(f"[phoenix] checkpoint={self.info['checkpoint']} step={self.info['step']} "
              f"steps/inference={self.info['replan_steps']} denoise={self.info['denoise_steps']} "
              f"seed={self.info['seed']} prompt={self.prompt or '(environment instruction)'}", flush=True)  # fmt: skip
        if self.guard is not None:
            g = self.guard
            print(f"[phoenix] guard: joint limits, at most {g.max_step_rad:g} rad per step, gripper below "
                  f"{g.close_below:g} after {g.close_steps} step(s) -> closed (release +{g.release_margin:g}, "
                  f"empty below {g.empty_below:g})", flush=True)  # fmt: skip
        if self.stall_steps > 0:
            print(f"[phoenix] stall: no progress over {self.stall_steps} steps -> cam_high black for "
                  f"{self.cover_chunks} chunk(s)", flush=True)  # fmt: skip
        if self.nudge:
            print(f"[phoenix] nudge: {NUDGE_CHUNKS} still chunks -> {NUDGE_RAD} rad on along the last motion",
                  flush=True)  # fmt: skip

    def close(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is None or proc.poll() is not None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
            proc.wait(timeout=10)

    def _rpc(self, payload: dict) -> dict:
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Phoenix worker exited; its traceback is on stderr above")
            line = line.strip()
            if not line:
                continue
            try:
                response = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not response.get("ok", False):
                raise RuntimeError(response.get("error", "Phoenix worker error"))
            return response

    def _cover(self, state: np.ndarray) -> bool:
        """Whether this chunk is planned with cam_high black (no progress over phoenix_stall_steps)."""
        if self.stall_steps <= 0:
            return False
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        before = [past for executed, past in self.history if executed <= self.executed - self.stall_steps]
        self.history.append((self.executed, state))
        self.executed += self.steps  # what runs of this chunk before the next request
        if not (before and stalled(before[-1], state)):
            self.stalls = 0
            return False
        self.stalls += 1
        return (self.stalls - 1) % (self.cover_chunks + 1) < self.cover_chunks

    def act(self, obs: dict[str, np.ndarray], instruction: str) -> list[np.ndarray]:
        """One replan chunk of absolute joint targets, grippers scaled for the environment."""
        if self._cover(obs["state"]):
            obs = {**obs, "cam_high": np.zeros_like(obs["cam_high"])}
        fd, path = tempfile.mkstemp(prefix="phoenix_obs_", suffix=".npz")
        os.close(fd)
        try:
            np.savez(path, **obs)
            response = self._rpc({"cmd": "act", "obs_path": path, "prompt": self.prompt or instruction})
        finally:
            os.remove(path)
        actions = np.asarray(response["actions"], dtype=np.float32)
        # the model's opening can go slightly outside 0..1, and the SDK does not check the range of what it sends
        actions[:, GRIPPER_DIMS] = np.clip(actions[:, GRIPPER_DIMS], 0.0, 1.0) * self.gripper_scale
        return self._after_plan(list(actions))

    def _after_plan(self, actions: list[np.ndarray]) -> list[np.ndarray]:
        """phoenix_nudge on the chunk about to run; keeps the last command and the last clear motion direction."""
        planned = np.asarray(actions, dtype=np.float64)
        arm = ARM_DIMS
        if self.nudge and self.last_command is not None and len(planned):
            scale = max(float(self.gripper_scale), 1e-9)
            inside = float(np.ptp(planned[:, arm], axis=0).max())
            step = float(np.abs(planned[0, arm] - self.last_command[arm]).max())
            grip_inside = float(np.ptp(planned[:, GRIPPER_DIMS], axis=0).max())
            grip_step = float(np.abs(planned[0, GRIPPER_DIMS] - self.last_command[GRIPPER_DIMS]).max())
            grip = max(grip_inside, grip_step) / scale
            still = inside < NUDGE_STILL_RAD and step < NUDGE_STILL_RAD and grip < NUDGE_STILL_GRIPPER
            self.still_chunks = self.still_chunks + 1 if still else 0
            if self.still_chunks >= NUDGE_CHUNKS and self.last_motion is not None:
                direction = self.last_motion / max(float(np.abs(self.last_motion).max()), 1e-9)
                ramp = (np.arange(1, len(planned) + 1) / len(planned))[:, None]
                planned = planned.copy()
                planned[:, arm] = self.last_command[arm] + NUDGE_RAD * ramp * direction
                self.still_chunks = 0
                self.nudged += 1
                print(f"[phoenix] nudge: {NUDGE_CHUNKS} still chunks, {NUDGE_RAD} rad on along the last motion",
                      flush=True)  # fmt: skip
        if len(planned):
            start = self.last_command if self.last_command is not None else planned[0]
            motion = planned[-1, arm] - start[arm]
            if float(np.abs(motion).max()) >= NUDGE_STILL_RAD:
                self.last_motion = motion
            self.last_command = planned[-1].copy()
        return list(planned.astype(np.float32))

    def reset(self) -> None:
        self.history, self.executed, self.stalls = [], 0, 0
        self.still_chunks, self.last_motion, self.last_command = 0, None, None
        if self.guard is not None:
            self.guard.reset()
        self._rpc({"cmd": "reset"})


def get_model(usr_args):
    return PhoenixClient(with_task_settings(usr_args))


def obs_state(obs) -> np.ndarray:
    """The measured 14-D state of an environment observation (grippers as opening fractions)."""
    return _to_numpy(obs["robot"]["qpos"])[0].astype(np.float64).reshape(-1)


def execute_chunk(env, actions, obs, guard=None):
    """Step through one chunk, stopping at success or termination; returns (obs, info, truncated)."""
    final_obs, info, truncated = obs, {}, False
    if guard is not None:
        guard.start(obs_state(obs))
    for action in actions:
        final_obs, _reward, terminated, truncated, info = env.step(
            format_env_action(action if guard is None else guard(action), env)
        )
        if guard is not None:
            guard.observe(obs_state(final_obs))
        if _any_true(env.get_wrapper_attr("is_task_success")()):
            break
        if _any_true(terminated) or _any_true(truncated):
            break
    return final_obs, info, truncated


def eval(env, model, obs):
    instruction = getattr(env, "_current_instruction", None) or ""
    inference_times: list[float] = []
    started_at = start_inference(None)  # includes obs serialization and the pipe
    actions = model.act(encode_obs(obs), instruction)
    finish_inference(started_at, inference_times, None)
    final_obs, info, truncated = execute_chunk(env, actions, obs, model.guard)
    return final_obs, info, truncated, inference_times


def reset_model(model):
    model.reset()
