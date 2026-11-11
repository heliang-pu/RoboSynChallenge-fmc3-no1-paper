#!/usr/bin/env python
"""Phoenix-MWA inference worker for policy/phoenix/deploy_policy.py: one JSON request per line on stdin.

Runs under setup_env.sh's interpreter (policy/phoenix/.venv_phoenix) with the upstream code policy/phoenix/Phoenix-MWA
on sys.path. Model build, strict restore and one inference follow upstream's eval/robotwin/joint96_robot37_policy.py
(build_runtime, Robot37Joint96Session._infer_action_chunk) with three differences: our prompt slot (18, from the
run's registry), our run's normalization stats, and the prompt's T5 features read from the run's text cache.

    {"cmd": "info"}                                   -> {"ok": true, "info": {...}}
    {"cmd": "act", "obs_path": npz, "prompt": str}    -> {"ok": true, "actions": [[14 floats] x replan_steps]}
    {"cmd": "reset"}                                  -> {"ok": true}

The npz holds cam_high / cam_left_wrist / cam_right_wrist (uint8 HWC RGB) and state (14: joints in radians, grippers
as opening fractions). Actions are absolute joint targets with gripper opening fractions (0 closed, 1 open); the
adapter clips and scales the grippers.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import time

POLICY_ROOT = Path(__file__).resolve().parent
UPSTREAM = POLICY_ROOT / "Phoenix-MWA"
sys.path[:0] = [str(UPSTREAM / "src"), str(UPSTREAM)]

import numpy as np  # noqa: E402
import torch  # noqa: E402

VALID_DIMS = [*range(6), 16, *range(40, 46), 56]
EMBODIMENT_ID = 18


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True,
                   help="a weights folder (config.yaml, dataset_stats.json, checkpoints/weights/)")  # fmt: skip
    p.add_argument("--step", type=int, default=0, help="weights slot of this step (0: the latest)")
    p.add_argument("--registry", type=Path, help="default: <run-dir>/embodiment_registry.json, else <run-dir>/..")
    p.add_argument("--text-cache", type=Path, help="default: <run-dir>/text_cache, else <run-dir>/../text_cache")
    p.add_argument("--encoders", type=Path, help="dir with csvae.pt and dino110k.pt (default: the paths in config)")
    p.add_argument("--wan-base", help="DIFFSYNTH_MODEL_BASE_PATH: Wan2.2 VAE + tokenizer (the DiT is not loaded)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--replan-steps", type=int, default=10)
    p.add_argument("--denoise-steps", type=int, default=5, help="of both the future video and the actions")
    p.add_argument("--seed", type=int, default=0, help="noise seed of every chunk (upstream: 0); negative: fresh noise")
    return p.parse_args(argv)


def beside(run_dir: Path, name: str, given: Path | None) -> Path:
    if given is not None:
        return given
    for root in (run_dir, run_dir.parent):
        if (root / name).exists():
            return root / name
    raise FileNotFoundError(f"no {name} in {run_dir} or its parent")


def weights_slot(run_dir: Path, step: int) -> tuple[Path, int]:
    manifest = json.loads((run_dir / "checkpoints/weights/weights_manifest.json").read_text())
    slots: dict[int, list[Path]] = {}
    for slot in manifest["slots"]:  # a step can be saved twice
        slots.setdefault(int(slot["step"]), []).append(run_dir / "checkpoints/weights" / Path(slot["path"]).name)
    step = step or max(slots)
    present = [path for path in slots.get(step, []) if path.is_file()]
    if not present:
        raise ValueError(f"no weights file of step {step} here; saved steps: {sorted(slots)}")
    return present[0], step


class Runtime:
    def __init__(self, args):
        from eval.robotwin.current_visual_adapter import configure_current_visual
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        from wam.model.modules.codecs.dino_csvae.provenance import bundled_config
        from wam.posttrain.guard import install_import_guard
        from wam.training.checkpoint import _load_joint96_checkpoint
        from wam.utils.config_resolvers import register_default_resolvers

        install_import_guard()
        register_default_resolvers()
        torch.set_num_threads(1)
        torch.manual_seed(max(args.seed, 0))  # the generator a negative --seed (fresh noise every chunk) draws from
        self.args = args
        self.device = torch.device(args.device)
        run_dir = args.run_dir.resolve()
        self.checkpoint, self.step = weights_slot(run_dir, args.step)
        self.stats = run_dir / "dataset_stats.json"
        self.registry = beside(run_dir, "embodiment_registry.json", args.registry)
        self.text_cache = beside(run_dir, "text_cache", args.text_cache)
        if args.wan_base:
            os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = args.wan_base
        os.environ["EMBODIMENT_REGISTRY"] = str(self.registry)

        cfg = OmegaConf.load(run_dir / "config.yaml")
        processor_cfg = cfg.data.train.processor
        model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=False))
        codec = model_cfg.joint_visual_codec
        if args.encoders:
            codec.csvae_checkpoint_path = str(args.encoders / "csvae.pt")
            codec.dino_kwargs.checkpoint_path = str(args.encoders / "dino110k.pt")
        model_cfg.joint_visual_codec = bundled_config(OmegaConf.to_container(codec, resolve=True))
        model_cfg.action_dit_config.embodiment_registry_path = str(self.registry)
        # as upstream build_runtime: inference-only switches, never the architecture or noise schedules
        model_cfg.load_text_encoder = False  # the prompts' T5 features come from the run's text cache
        model_cfg.mot_checkpoint_mixed_attn = False
        model_cfg.mot_compile_gradient_checkpointing = False
        model_cfg.mot_compile_mode = "off"
        model_cfg.video_dit_config.use_gradient_checkpointing = False
        model_cfg.action_dit_config.use_gradient_checkpointing = False

        self.processor = instantiate(processor_cfg).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(self.stats)))
        for field in ("action", "state"):
            if (~self.static_pad(field)).nonzero().flatten().tolist() != VALID_DIMS:
                raise ValueError(f"canonical80 mapping mismatch: {field}")

        print(f"[phoenix] loading {self.checkpoint}", file=sys.stderr, flush=True)
        payload = torch.load(self.checkpoint, map_location="cpu", mmap=True, weights_only=True)
        contract = payload["joint96_metadata"].get("soft_prompt", {}).get("training_contract", {})
        if contract.get("embodiment_id") != EMBODIMENT_ID:
            raise ValueError(f"not a slot-{EMBODIMENT_ID} checkpoint: {contract}")
        self.model = self.build(instantiate, model_cfg)
        _load_joint96_checkpoint(self.model, payload)  # strict: every policy tensor
        self.model.eval().requires_grad_(requires_grad=False)
        self.visual = configure_current_visual(self.model, "auto")
        self.action_pad = self.static_pad("action").unsqueeze(0).to(self.device)
        self.state_pad = self.static_pad("state").unsqueeze(0).to(self.device)
        self.contexts = {}
        self.calls = 0

    def build(self, instantiate, model_cfg):
        """upstream instantiate_checkpoint_model: skip only the Wan DiT initialization weights (restored strictly)."""
        import wam.model.factory as factory

        original = factory.load_wan22_ti2v_5b_components

        def checkpoint_only_components(**kwargs):
            kwargs["skip_dit_load_from_pretrain"] = True
            return original(**kwargs)

        factory.load_wan22_ti2v_5b_components = checkpoint_only_components
        try:
            return instantiate(model_cfg, model_dtype=torch.bfloat16, device=str(self.device))
        finally:
            factory.load_wan22_ti2v_5b_components = original

    def static_pad(self, field):
        merger = self.processor.action_state_merger
        mask = torch.ones(int(getattr(merger, f"{field}_target_dim")), dtype=torch.bool)
        for entry in getattr(merger, f"{field}_target_slices"):
            start, end = (int(v) for v in entry["target_slice"])
            mask[start:end] = False
        return mask

    def info(self):
        return {"checkpoint": str(self.checkpoint), "step": self.step, "stats": str(self.stats),
                "registry": str(self.registry), "embodiment_id": EMBODIMENT_ID, "action_horizon": 32,
                "replan_steps": self.args.replan_steps, "denoise_steps": self.args.denoise_steps,
                "seed": self.args.seed, "current_visual": self.visual["mode"]}  # fmt: skip

    def rgb(self, obs):
        """upstream current_rgb: the processor's transform, then resize/crop to 256 and [-1, 1] per view."""
        from wam.datasets.dataset_utils import CenterCrop
        from wam.datasets.dataset_utils import Normalize
        from wam.datasets.dataset_utils import ResizeSmallestSideAspectPreserving

        images = {}
        for meta in self.processor.shape_meta["images"]:
            image = np.asarray(obs[meta["key"]])
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"expected uint8 HWC RGB for {meta['key']}")
            images[meta["key"]] = torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0)
        views = self.processor._transform_images({"images": images})  # noqa: SLF001
        resize = ResizeSmallestSideAspectPreserving({"img_h": 256, "img_w": 256})
        crop = CenterCrop({"img_h": 256, "img_w": 256})
        norm = Normalize({"mean": 0.5, "std": 0.5})
        result = torch.stack([norm(crop(resize(v))).clamp(-1, 1)[0] for v in views]).unsqueeze(0)
        if result.shape != (1, 3, 3, 256, 256) or not torch.isfinite(result).all():
            raise ValueError("invalid current RGB geometry or values")
        return result.to(device=self.device, dtype=torch.bfloat16)

    def proprio(self, state):
        batch = {"state": {self.processor.shape_meta["state"][0]["key"]: torch.as_tensor(state).unsqueeze(0)}}
        batch = self.processor.action_state_transform(batch)
        batch = self.processor.normalizer.forward(batch)
        return self.processor.action_state_merger.forward(batch)["state"].to(device=self.device, dtype=torch.bfloat16)

    def context(self, instruction):
        from wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

        prompt = DEFAULT_PROMPT.format(task=instruction)
        if prompt not in self.contexts:
            path = self.text_cache / f"{hashlib.sha256(prompt.encode()).hexdigest()}.t5_len128.wan22ti2v5b.pt"
            if path.is_file():  # zero padding, all keys visible (upstream official_text_padding)
                row = torch.load(path, map_location="cpu")
                context = row["context"].clone()
                context[~row["mask"].bool()] = 0.0
                context, mask = context.unsqueeze(0), torch.ones((1, 128), dtype=torch.bool)
            else:
                raise KeyError(f"prompt {instruction!r} is not in {self.text_cache}")
            if context.shape != (1, 128, 4096) or not mask.bool().all():
                raise ValueError("unexpected T5 context shape or mask")
            self.contexts[prompt] = (context.to(self.device, torch.bfloat16), mask.to(self.device))
        return self.contexts[prompt]

    @torch.no_grad()
    def act(self, obs, instruction):
        from wam.inference.frame_joint import infer_frame_joint_window

        state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError(f"expected finite 14-D state, got {state.shape}")
        context, mask = self.context(instruction)
        seed = self.args.seed
        views = [meta["key"] for meta in self.processor.shape_meta["images"]]
        camera_is_pad = torch.zeros((1, len(views)), dtype=torch.bool, device=self.device)  # every view present
        result = infer_frame_joint_window(
            self.model, None, self.rgb(obs), num_frames=9, action_horizon=32,
            proprio=self.proprio(state), context=context, context_mask=mask,
            # upstream's eval seeds every chunk alike (0); None draws fresh noise from the global generator
            num_inference_steps=self.args.denoise_steps, seed=None if seed < 0 else seed, rand_device="cpu", tiled=False,
            video_layout="latent_horizontal", video_view_names="main|left|right",
            camera_is_pad=camera_is_pad,
            action_dim_is_pad=self.action_pad, proprio_dim_is_pad=self.state_pad,
            embodiment_ids=torch.tensor([EMBODIMENT_ID], dtype=torch.long, device=self.device),
            decode_video=False,  # the predicted future frames are not used
        )  # fmt: skip
        normalized = result["action"]
        if normalized.shape != (32, 80) or not torch.isfinite(normalized).all():
            raise ValueError("invalid normalized action chunk")
        batch = {"action": normalized.float().cpu().unsqueeze(0)}
        batch["state"] = batch["action"].new_zeros(batch["action"].shape)
        batch = self.processor.action_state_merger.backward(batch)
        batch = self.processor.normalizer.backward(batch)
        action = batch["action"][self.processor.shape_meta["action"][0]["key"]].numpy()[0].astype(np.float32)
        if action.shape != (32, 14) or not np.isfinite(action).all():
            raise ValueError("invalid native action chunk")
        self.calls += 1
        return action[: self.args.replan_steps]


def main():
    args = parse_args()
    # everything the model libraries print goes to stderr; stdout carries only the JSON replies
    stdout = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    runtime = Runtime(args)
    print(f"[phoenix] ready: {json.dumps(runtime.info())}", file=sys.stderr, flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            if request["cmd"] == "info":
                reply = {"ok": True, "info": runtime.info()}
            elif request["cmd"] == "act":
                with np.load(request["obs_path"]) as data:
                    obs = {k: data[k] for k in data.files}
                started = time.perf_counter()
                actions = runtime.act(obs, request["prompt"])
                reply = {"ok": True, "actions": actions.tolist(), "infer_s": time.perf_counter() - started}
            elif request["cmd"] == "reset":
                reply = {"ok": True}
            else:
                raise ValueError(f"unknown cmd {request['cmd']!r}")
        except Exception as exc:  # report and keep serving; the adapter raises it
            import traceback

            traceback.print_exc()
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        stdout.write(json.dumps(reply) + "\n")
    with contextlib.suppress(Exception):
        stdout.close()


if __name__ == "__main__":
    main()
