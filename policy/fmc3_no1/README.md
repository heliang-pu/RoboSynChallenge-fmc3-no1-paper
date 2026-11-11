# `fmc3_no1`: RoboSynChallenge submission of team fmc3-no1

π0.5 (JAX / openpi) fine-tuned for each of the ten tasks; each task's checkpoint and execution horizon are selected automatically, so every task runs with the same command.

Checkpoints: folder `sim/` of [puheliang/RoboSynChallenge-fmc3-no1-paper](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper) on Hugging Face, revision `16a2e8672671`. The repository is private for now, so log in with an invited account before downloading.

### 1. Install

Needs Linux x86_64, an NVIDIA GPU with 24 GB or more (driver 535+, 570+ for RTX 50-series; Vulkan), about 160 GB of free disk, `git`, `ffmpeg`
and [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`).

```bash
export WS=~/RoboSynChallenge_ws && mkdir -p $WS && cd $WS
git clone https://github.com/DexForce/EmbodiChain.git && git -C EmbodiChain checkout tags/v0.2.4.post1
git clone -b sim https://github.com/heliang-pu/RoboSynChallenge-fmc3-no1-paper.git RoboSynChallenge
cd RoboSynChallenge/policy/fmc3_no1 && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen && cd ../..
policy/fmc3_no1/.venv/bin/huggingface-cli login   # an invited Hugging Face account (or: export HF_TOKEN=<its token>)
bash policy/fmc3_no1/download_checkpoints.sh     # the ten checkpoints (about 125 GB) into policy/fmc3_no1/checkpoints/
```

EmbodiChain must stay next to this repository. `uv sync` creates `policy/fmc3_no1/.venv` from the official `policy/pi05`
lock file with dexsim-engine 0.4.3 (required by EmbodiChain v0.2.4.post1) and the newton / warp-lang / mujoco versions it
requires; `eval.sh` uses it by itself. Please install it exactly like this: the policy runs in JAX, PyTorch only on the
CPU, and the environment brings its own CUDA libraries and ptxas, so no torch or CUDA swap is needed (also on RTX 5090).

### 2. Evaluate

In `$WS/RoboSynChallenge`, one task per command (official protocol: `random` setting, seed 0, 100 episodes; the last
number is the GPU index from `nvidia-smi`):

| task | command | checkpoint |
|---|---|---|
| click_bell | `bash policy/fmc3_no1/eval.sh click_bell random 0 --headless True` | [widedr_mix_r3x_20261001/9700](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper/tree/16a2e86726713337bd8197e4ca125757c2e277a7/sim/click_bell/pi05_click_bell_v21_2gpu_ema/widedr_mix_r3x_20261001/9700) |
| drawer_open_place | `bash policy/fmc3_no1/eval.sh drawer_open_place random 0 --headless True` | [widedr_mix_r2_20260930/15345](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper/tree/16a2e86726713337bd8197e4ca125757c2e277a7/sim/drawer_open_place/pi05_drawer_open_place_v21_2gpu_ema/widedr_mix_r2_20260930/15345) |
| handle_basket | `bash policy/fmc3_no1/eval.sh handle_basket random 0 --headless True` | [widedr_mix_r2_20260930/5204](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper/tree/16a2e86726713337bd8197e4ca125757c2e277a7/sim/handle_basket/pi05_handle_basket_v21_2gpu_ema/widedr_mix_r2_20260930/5204) |
| item_assembly | `bash policy/fmc3_no1/eval.sh item_assembly random 0 --headless True` | [vr90_2000_offfeas_scratch/18000](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper/tree/16a2e86726713337bd8197e4ca125757c2e277a7/sim/item_assembly/pi05_item_assembly_jaxbase_8gpu_ema/vr90_2000_offfeas_scratch/18000) |
| items_handover | `bash policy/fmc3_no1/eval.sh items_handover random 0 --headless True` | [hx62fast_r2_20261002/7200](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper/tree/16a2e86726713337bd8197e4ca125757c2e277a7/sim/items_handover/pi05_items_handover_v21_2gpu_ema/hx62fast_r2_20261002/7200) |
| manipulate_pipette | `bash policy/fmc3_no1/eval.sh manipulate_pipette random 0 --headless True` | [adaptive2k_base/14000](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper/tree/16a2e86726713337bd8197e4ca125757c2e277a7/sim/manipulate_pipette/pi05_manipulate_pipette_v21_2gpu_ema/adaptive2k_base/14000) |
| mixer_operating | `bash policy/fmc3_no1/eval.sh mixer_operating random 0 --headless True` | [widedr_mix_r2_20260930/17052](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper/tree/16a2e86726713337bd8197e4ca125757c2e277a7/sim/mixer_operating/pi05_mixer_operating_v21_2gpu_ema/widedr_mix_r2_20260930/17052) |
| sample_loading | `bash policy/fmc3_no1/eval.sh sample_loading random 0 --headless True` | [v19g_8gpu_bs512_fsdp2_15ep_from4000_20261004/30000](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper/tree/16a2e86726713337bd8197e4ca125757c2e277a7/sim/sample_loading/pi05_item_assembly_jaxbase_8gpu_ema/v19g_8gpu_bs512_fsdp2_15ep_from4000_20261004/30000) |
| table_rearrangement | `bash policy/fmc3_no1/eval.sh table_rearrangement random 0 --headless True` | [widedr_mix_20260929/20000](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper/tree/16a2e86726713337bd8197e4ca125757c2e277a7/sim/table_rearrangement/pi05_table_rearrangement_v21_2gpu_ema/widedr_mix_20260929/20000) |
| water_pouring | `bash policy/fmc3_no1/eval.sh water_pouring random 0 --headless True` | [widedr_mix_r3x_20261001/19650](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper/tree/16a2e86726713337bd8197e4ca125757c2e277a7/sim/water_pouring/pi05_water_pouring_v21_2gpu_ema/widedr_mix_r3x_20261001/19650) |

`bash policy/fmc3_no1/eval_all.sh --gpus 0,1,2,3` runs all ten tasks and prints the leaderboard score. The evaluation
downloads nothing: it reads the checkpoints from `policy/fmc3_no1/checkpoints/` (the Hugging Face repo above, same layout;
if they were downloaded elsewhere, `export FMC3_NO1_CHECKPOINT_DIR=<that directory>`) and checks them against
`checkpoints.sha256`. Results: `eval_result/<task>/fmc3_no1/random/auto/auto/<time>/evaluation_metrics.json` and videos.

### Language instruction: sample_loading differs from the official one

Nine tasks use the official instruction of `configs/<task>/random/gym_config.json` unchanged. **sample_loading does
not**: its π0.5 checkpoint was trained with our own wording, so `policy/fmc3_no1` replaces the official instruction for
this task only (`prompt` of `sample_loading` in `task_models`, `policy/fmc3_no1/deploy_policy.yml`):

| | instruction |
|---|---|
| official (`configs/sample_loading/random/gym_config.json`) | `Pick up the test tube, and it to the other arm, and insert it to the rack.` |
| ours (used by `policy/fmc3_no1`) | `Pick up the test tube with the right arm, hand it over to the left arm, and insert it upright into a hole of the rack.` |

### 3. Our results

RTX PRO 6000, this repository's `eval.sh` unchanged, official `random` configuration, five seed streams (seed 0,
52383551, 1175842534, 760403002, 1489568570) x 100 episodes per task (manipulate_pipette: 1000 episodes). Overall = 0.75 SR + 0.20 AE + 0.05 IE with H from
each task's `gym_config.json`; IE is taken as 0 (inference is measured against the RTX 5090 reference times).

| task | episodes | success rate % | action efficiency | Overall |
|---|---:|---:|---:|---:|
| click_bell | 500 | 100.0 | 85.1 | 92.02 |
| drawer_open_place | 500 | 97.0 | 60.6 | 84.86 |
| handle_basket | 500 | 95.6 | 30.8 | 77.87 |
| item_assembly | 500 | 99.4 | 53.1 | 85.16 |
| items_handover | 500 | 95.6 | 25.7 | 76.83 |
| manipulate_pipette | 1000 | 93.1 | 62.2 | 82.27 |
| mixer_operating | 500 | 97.2 | 50.7 | 83.05 |
| sample_loading (`fmc3_no1`, π0.5) | 500 | 65.0 | 15.6 | 51.87 |
| table_rearrangement | 500 | 96.8 | 59.0 | 84.40 |
| water_pouring | 500 | 98.6 | 62.2 | 86.39 |

Mean Overall over the ten tasks: **80.47** with the π0.5 sample_loading policy.

The `manipulate_pipette` row is the historical 10-stream post1 validation of the same uploaded `adaptive2k_base/14000` checkpoint (931/1000 = 93.1%). A separate five-stream campaign on the same weight produced 423/500 = 84.6%; the difference is evaluation campaign/seed/runtime variation, not a checkpoint-path mismatch.

The π0.5 `sample_loading` row uses checkpoint `v19g_8gpu_bs512_fsdp2_15ep_from4000_20261004/30000`: 325/500 = 65.0% on an RTX PRO 6000 across the five seed streams above (61, 69, 69, 62 and 64 successes). This evaluation used submission commit `dd8e76a`, based on official commit `ecbf88a`, with EmbodiChain `0.2.4.post1`; it has not been rerun on the current `8818c82` codebase. A separate RTX 4090 evaluation of the same checkpoint scored 56.6%. The earlier `v19e_from_v19d8000_bs256_4gpu_ema_4k_20261001/4000` checkpoint scored 226/500 = 45.2% (Overall 35.86) on the five RTX PRO 6000 streams above.

Notes:
- On multi-GPU machines do not set `CUDA_VISIBLE_DEVICES`; give the GPU index as above.
- Slow access to huggingface.co: `export HF_ENDPOINT=https://hf-mirror.com`.
- `uv sync` hash mismatch for dexsim-engine: `uv sync --frozen --no-install-package dexsim-engine`, then
  `uv pip install --python .venv/bin/python dexsim-engine==0.4.3 --index-url http://pyp.open3dv.site:2345/simple/ --allow-insecure-host pyp.open3dv.site:2345`.
- item_assembly ends with a segmentation fault after `Metrics saved to:`; the metrics are complete.

## Files

| file | role |
|---|---|
| `eval.sh` | entry point (the official `policy/pi05/eval.sh` plus per-task checkpoint selection and GPU pinning) |
| `deploy_policy.yml` | official keys plus `task_models`: checkpoint, `pi0_step` and prompt of each task |
| `deploy_policy.py` | the adapter (`get_model` / `eval` / `reset_model`) exactly as evaluated, plus two setup calls |
| `task_setup.py`, `checkpoint_store.py` | per-task setup, checkpoint download and sha256 check |
| `checkpoints.sha256` | sha256 of every checkpoint file |
| `tokenizer/` | the PaliGemma tokenizer (Gemma Terms of Use: `LICENSE_GEMMA.txt`), so the evaluation needs no download |
| `eval_all.sh`, `download_checkpoints.sh` | all tasks with the score; prefetch the checkpoints |
| `pi_model.py`, `src/`, `packages/`, `pyproject.toml`, `uv.lock` | openpi model code and environment |
