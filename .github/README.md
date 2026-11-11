# WAM policy: team fmc3-no1

[中文](#中文) | [English](#english)

## 中文

决赛策略是一个 WAM（world action model，世界动作模型），每个任务一份权重。我们的代码全部在 `policy/phoenix/`，其余是官方代码（官方 `main` 的 `a485f91`），没有修改。唯一的例外是 `.github/README.md`：它是本文件的副本，只为了显示在 GitHub 仓库首页。

1. [安装](#1-安装)
2. [测试](#2-测试)
3. [接松灵 SDK](#3-接松灵-sdk)
4. [配置和常见问题](#4-配置和常见问题)

### 1. 安装

需要 Linux、RTX 5090（模型约占 16 GB 显存）、570 或更新的驱动、约 200 GB 磁盘，以及 `git`、[uv](https://docs.astral.sh/uv/) 和 Vulkan（仿真器要用）。本分支（`real`）是我们决赛（真机）提交的代码；权重在 [`puheliang/RoboSynChallenge-fmc3-no1-paper`](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper) 的 `real/`、`encoders/`、`wan_base/` 下。两个仓库目前是私有的，需要已获邀请的账号和 read token。

```bash
# 第 1 步：官方环境。已有官方环境时，只把本仓库下载到 EmbodiChain 旁边并激活环境
export WS=~/RoboSynChallenge_ws && mkdir -p $WS && cd $WS
git clone https://github.com/DexForce/EmbodiChain.git && git -C EmbodiChain checkout tags/v0.2.4.post1
git clone --depth 1 -b real https://github.com/heliang-pu/RoboSynChallenge-fmc3-no1-paper.git RoboSynChallenge
cd $WS/EmbodiChain && uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -e . --extra-index-url http://pyp.open3dv.site:2345/simple/ --trusted-host pyp.open3dv.site
cd $WS/RoboSynChallenge && uv pip install -e .

# 第 2 步：模型环境和全部权重（约 125 GB，中断后重跑会接着下载）
export HF_TOKEN=<有访问权限的 Hugging Face token>
bash policy/phoenix/setup_env.sh --download-checkpoints
```

- `setup_env.sh` 在下载权重之前打印的 `torch 2.7.1+cu128 (...)` 这一行要有 `available=True` 和 `sm_120`，5090 需要它。我们在同架构的 RTX PRO 6000 上跑通过第 2 步的环境和十个任务各一组仿真（权重是拷过去的，没有走下载），RTX 5090 没有跑过。
- 只拿 `policy/` 目录时，把它放到官方仓库的根目录，只做第 2 步。
- 网络慢时：`UV_DEFAULT_INDEX` 指定 PyPI 镜像，`TORCH_INDEX_URL` 或 `TORCH_FIND_LINKS` 指定 torch 的来源（必须带 cu128），`HF_ENDPOINT` 指定 Hugging Face 端点。

### 2. 测试

真机上的测试见第 3 节的[接好后怎么测](#接好后怎么测)。下面是仿真。先激活官方环境，权重和设置按任务名自动选择：

```bash
source ~/RoboSynChallenge_ws/EmbodiChain/.venv/bin/activate
cd ~/RoboSynChallenge_ws/RoboSynChallenge
bash policy/phoenix/eval.sh click_bell random 0
bash policy/phoenix/eval.sh drawer_open_place random 0
bash policy/phoenix/eval.sh handle_basket random 0
bash policy/phoenix/eval.sh item_assembly random 0
bash policy/phoenix/eval.sh items_handover random 0
bash policy/phoenix/eval.sh manipulate_pipette random 0
bash policy/phoenix/eval.sh mixer_operating random 0
bash policy/phoenix/eval.sh sample_loading random 0
bash policy/phoenix/eval.sh table_rearrangement random 0
bash policy/phoenix/eval.sh water_pouring random 0
```

先跑第一条。看到 `Metrics saved to` 就说明安装和流程都通了，这一组是否成功不影响判断。`item_assembly` 成功后进程可能以段错误（退出码 139）结束：这发生在结果写完之后，不带我们代码的官方专家轨迹也一样。

命令格式是 `eval.sh <task_name> <setting> [gpu_id] [--key value ...]`。`task_name` 是上面的小写名字，仿真配置按它查找，所以仿真里不能带 `Real_`。`setting` 是仿真场景，`random` 或 `clear`，模型不读取它。`gpu_id` 默认 0，多卡机器上用它指定显卡，不要设 `CUDA_VISIBLE_DEVICES`。要跑多组时加 `--max_episodes 100`。

结果在同一行 `Metrics saved to` 给出的 `evaluation_metrics.json` 里，`summary.success_rate` 是成功率。这些权重是为真机决赛准备的，仿真成功率不代表真机表现。

### 3. 接松灵 SDK

我们的代码（`policy/phoenix/`）里没有 SDK 和相机代码。机器人侧的程序连接机械臂和相机，写一个 `env` 传给策略，接口和仿真相同（决赛 FAQ 第 37 条）。

- **已经有和仿真接口一致的真机 env**：不用再写。核对[这几处错了不会报错](#这几处错了不会报错)那张表和[连接和 SDK 设置](#连接和-sdk-设置)，按[接好后怎么测](#接好后怎么测)测试，再用[主循环](#主循环)或 [`eval.sh`](#用-evalsh-跑真机) 运行。
- **要自己写 env**：从上到下按本节做，用[主循环](#主循环)运行。

机器人侧的 Python 环境用 Python 3.10 或更新，装 SDK 和相机驱动，还要有 `numpy`、`torch`、`pyyaml`，不需要显卡。从仓库根目录运行，并把它加入 `PYTHONPATH`。模型进程由 `get_model` 自动用 `policy/phoenix/.venv_phoenix` 启动，要在同一台机器上。用哪张显卡由 `deploy_policy.yml` 的 `phoenix_cuda_visible_devices` 决定（默认 0）。一个进程只跑一个任务，程序退出时模型进程也会退出。

#### 主循环

```python
import yaml
from policy.phoenix import eval as policy_eval, get_model, reset_model

usr_args = yaml.safe_load(open("policy/phoenix/deploy_policy.yml"))  # 加载整个配置，只改任务名
usr_args["task_name"] = "click_bell"                                 # 也可以写 Real_click_bell
model = get_model(usr_args)                                          # 启动模型进程，约 40 秒

for episode in range(num_episodes):
    obs, info = env.reset()                                          # 机械臂在起始姿态，夹爪闭合
    reset_model(model)                                               # 每组都要调用
    while True:
        obs, info, truncated, times = policy_eval(env, model, obs)   # 推理一次，执行 20 步
        if truncated or env.get_wrapper_attr("is_task_success")():
            break
```

推理一次约 0.4–0.7 秒（第一次约 2–6 秒）。这段时间不发命令，机械臂走到最后的目标后停住。结束后不再调用 `eval`，机械臂保持最后的目标。不要调用机械臂的 `disable()` 或 `reset()`，程序退出时也不要：pyAgxArm 仓库的 `docs/piper/piper_api.md` 说明抬起的关节会立刻掉下来。

我们的测试几乎都是人工按键结束的。任务完成或失败之后继续跑的情况几乎没有测过，策略不会自己停，机械臂会继续动，这段时间要有人守着急停。

需要立刻停止发送时，在 `env.step` 里抛异常，异常会原样从 `eval` 传出，模型不用重新加载。不要用信号打断等待模型的 `eval`：模型的回复会留在管道里，下一次 `eval` 可能执行旧的动作。

#### env 的写法

以 pyAgxArm 为例。下面只说明单位和调用，不是我们实际运行的代码：

```python
def step(self, action):                 # torch.float32，形状 (1, 14)
    a = action[0].detach().cpu().tolist()
    self.left.move_j(a[0:6])            # 左臂 J1–J6，弧度
    self.left_gripper.move_gripper_m(value=2 * a[6], force=1.0)
    self.right.move_j(a[7:13])          # 右臂 J1–J6，弧度
    self.right_gripper.move_gripper_m(value=2 * a[13], force=1.0)
    self.steps += 1
    ...                                 # 等到这次调用开始后满 0.1 秒，再读观测。发送前要查故障（见下表）
    return self.read_obs(), 0.0, False, self.steps >= 1000, {"elapsed_steps": torch.tensor([self.steps])}

def read_obs(self):                     # 先读相机，再读关节
    def opening(gripper):               # 开口比例：0 闭合，1 全开
        return min(abs(gripper.get_gripper_status().msg.value) / 0.1, 1.0)
    qpos = [*self.left.get_joint_angles().msg, opening(self.left_gripper),
            *self.right.get_joint_angles().msg, opening(self.right_gripper)]
    return {
        "robot": {"qpos": np.array([qpos], dtype=np.float32)},  # 形状 (1, 14)
        "sensor": {                     # 每路形状 (1, 480, 640, 3)，uint8，RGB，numpy 或 torch
            "cam_high": {"color": cam_high},
            "cam_left_wrist": {"color": cam_left_wrist},
            "cam_right_wrist": {"color": cam_right_wrist},
        },
    }
```

`env` 还要有：`env.unwrapped.single_action_space.shape` 为 `(14,)`，`env.unwrapped.device` 为 `"cpu"`，`env.get_wrapper_attr("is_task_success")` 返回一个函数（由人判定时，没结束就返回 False；结果要保持到下一次 `env.reset`，不能读一次就清掉）。不继承 `gymnasium.Env` 时，`unwrapped` 可以是 `self`，`get_wrapper_attr(name)` 可以是 `getattr(self, name)`。

#### 这几处错了不会报错

| 项目 | 要求 |
|---|---|
| 夹爪动作 | 每根手指的米数，0 闭合，0.05 全开（100 mm），策略已经裁剪到这个范围。`move_gripper_m` 要两指总宽度，所以要乘 2，全开是 `move_gripper_m(0.1)` |
| 夹爪观测 | 开口比例 0–1，等于宽度（米）除以 0.1，不是米 |
| 节拍 | 策略没有时钟。每次 `env.step` 从调用开始算要用满 0.1 秒，不然一个动作块（一次推理得到的 20 个动作）会在几毫秒内发完。不要用固定节拍（`next_t += 0.1`）：推理后它落后几帧，这几帧会连发出去，机械臂直接冲向最后一帧 |
| 图像 | RGB（`rs.format.rgb8`），640×480，每步取最新帧（我们每路相机一个后台线程），不缩放、不翻转。左右腕不能接反 |
| 结束一组 | 让 `env.step` 返回 `truncated=True`（第 1000 步或工作人员手动结束），或让 `is_task_success()` 返回真。策略不数步数。只返回 `terminated=True` 时 `eval` 提前返回，但调用方看不到它，接着推理、发动作，机械臂继续动 |
| 故障 | 机械臂掉线（读数停在旧值）、急停、发生碰撞或相机停帧时，策略不报错，SDK 通常也不报错，另一条臂会接着动。在 `env.step` 发送前检查，有问题就抛异常（数值是我们用的）：读数的 `.timestamp` 和 `time.time()` 比较，超过 0.25 秒后再等 1 秒还没有新读数就停；相机超过 0.5 秒没有新帧就停；`get_arm_status().msg` 的 `arm_status` 为 1（急停）、7（碰撞）立刻停，为 5、6、8–15 或 `ctrl_mode` 为 2、6、7 持续 0.2 秒才停（刚使能时可能短暂读到 6），2、3、4 只是警告 |

仿真和真机用同一个接口、同一份代码，策略不区分两者：发出的夹爪动作就是模型输出的开口比例（裁到 0–1）乘 0.05，关节是弧度，不换算。夹爪动作的单位和仿真相同（手指关节 `joint7` 的行程是 0–0.05 米），和 SDK 不同，所以真机 env 要乘 2。如果真机 env 已经定了别的单位（当成 0–1 比例时全开只有 5 mm，当成 SDK 宽度直接传时只有 50 mm，都不报错），或者夹爪观测不是开口比例，请告诉我们，由我们改代码。不要自己改 `phoenix_gripper_scale`：夹爪闭合规则按 0.05 计算，改了它会悄悄失效。

#### 连接和 SDK 设置

这十份权重在我们的测试台（两条 PiPER 臂，固件 S-V1.8-8 和 S-V1.8-9，100 mm 夹爪，三路 D435）上用 pyAgxArm 1.0.0（commit `841a625`）测过，设置如下。和这些不同时我们没有测过，请告诉我们。测试台用的是我们自己的适配器，规则和这份 `deploy_policy.py` 相同，只有动作块第一步的限幅不同：测试台从上一条命令算，这份代码从观测算。这份代码本身只在仿真、回放和模拟总线上跑过，还没有驱动过机械臂。

- **连接**：`firmeware_version`（SDK 的拼写）按固件填，不填也可以，这里用到的调用发的帧相同。夹爪在 `connect()` 之前创建：`gripper = arm.init_effector(arm.OPTIONS.EFFECTOR.AGX_GRIPPER)`。连接后等反馈到齐：第一帧之前 `get_joint_angles()`、`get_gripper_status()`、`get_arm_status()` 都返回 `None`，只到部分帧时其余关节读成 0，我们在第一帧后再等 50 ms。然后先 `arm.move_j(当前关节)`，再循环 `arm.enable()` 直到返回 True。
- **运动**：用 `move_j`，不用 `move_js`。速度 50 %：不调用 `set_speed_percent` 时就是 50；不带参数调用是 100，SDK 文档的示例传的也是 100。SDK 软件限位保持关闭（默认）。
- **夹爪**：100 mm 行程（`get_gripper_teaching_pendant_param().msg.max_range_config` 读数为 0.1），力 1 N（`move_gripper_m` 的默认值）。
- **不要再加**：每步一帧。关节限位、每步最多 0.3 rad（动作块第一步从观测算起）和夹爪闭合规则已经在策略里做了。除了夹爪乘 2，机器人侧不要再加插值、限幅或滤波。
- **推理后的第一帧**：按上表也等满 0.1 秒。测试台上它没有等满，第二帧紧接着发出；严格每帧 0.1 秒的情况我们没有在机械臂上跑过，衔接处抖动明显时请告诉我们。
- **相机**：D435 彩色流，640×480，30 fps。没有设置任何 `rs.option`，曝光和白平衡保持相机默认。

用 piper_sdk（`C_PiperInterface_V2`）时物理量相同。关节每步先 `MotionCtrl_2(0x01, 0x01, 50, 0x00)`，再 `JointCtrl(*[round(math.degrees(q) * 1000) for q in joints])`，单位 0.001 度。夹爪 `GripperCtrl(round(width * 1e6), 1000, 0x01, 0)`，`width` 是两指总宽度（米），单位 0.001 mm，力和状态码不能省略，默认值是力 0 和失能。读数是 `GetArmJointMsgs().joint_state.joint_1` 到 `joint_6` 和 `GetArmGripperMsgs().gripper_state.grippers_angle`，单位同上，第一帧之前全部读 0，也要等。我们在模拟总线上核对过命令的 CAN 帧相同，但这些权重没有用 piper_sdk 测过。

#### 起始姿态

固定不变，和仿真的 `init_qpos` 相同，十个任务一样，夹爪闭合。按 `qpos` 的顺序是：

```text
[-0.05918411, 0.00076794, -0.12870058, -0.13548991, 0.29586821, 0.13372713, 0.0,
  0.08932595, 0.00970403, -0.21027726, -0.08838347, 0.39285615, 0.08686504, 0.0]
```

`gym_config.json` 的 `init_qpos` 是 16 维、左右交替，不能按前 6 个、后 6 个读。策略让 J2 不低于 0.02，我们测试时两臂 J2 也从 0.02 起步，其余相同。仍然按上面的数起步：差值在第 1 项的容差内，第一步 J2 会动这么多。

上一组一结束主循环就会调用 `env.reset`，这时不能让机械臂自己动。要等工作人员确认后再回位。回位不经过策略的任何规则，也不避让东西，所以夹着的东西要先取走，场景要在回位之后摆好（我们分两次确认，夹爪先张开，回位用 50 Hz 的平滑轨迹，平均约 0.8 rad/s，峰值约 1.5 rad/s）。场景摆好并再次确认后，夹爪闭合，等 1 秒（人手离开画面），读第一帧 `obs` 再返回。这时机械臂要已经停稳，第一步的限幅和前 20 步的规划都从这一帧算起。

#### 接好后怎么测

回起始姿态时机械臂就会动，所以从第 1 项起要有人守着急停。这些命令不经过策略的限位，写错了会直接发给机械臂。

1. **读数**：机械臂在起始姿态时，`qpos` 和上面的 14 个数相差不超过约 0.03 rad（夹爪约 0.05）。
2. **夹爪**：在起始姿态读一次关节（`get_joint_angles().msg` 是 SDK 原地更新的列表，要复制），之后每帧都用 `env.step` 发这组关节，只改夹爪命令，每个值重复约 2 秒，手离开手指。先只改 `action[0, 6]`（左夹爪），用眼睛确认动的是左手，`cam_left_wrist` 里的手指在动，`cam_right_wrist` 里的不动；只看 `qpos` 查不出左右接反。然后两只一起：发 0.05 时实际张开约 100 mm，`qpos[0, 6]`、`qpos[0, 13]` 约 1.0；发 0.025 时约 50 mm、约 0.5；发 0 时闭合、约 0。
3. **节拍**：同样的命令，连续 20 次 `env.step` 用时约 2 秒，读数的 `.timestamp` 和图像每次都更新。然后停 1 秒（相当于一次推理），再调用 5 次，每次仍要约 0.1 秒。
4. **相机**：颜色正常，`cam_high` 里左臂在画面左侧。
5. **不动机械臂跑一次策略**：把 `env.step` 临时换成只记录、不发送，调用一次 `eval`。`env.step` 应被调用 20 次，第一个动作的关节和起始姿态相差不超过约 0.1 rad。相差很多时不要上机，先查 `qpos` 的顺序和单位。
6. **真正运动**：先跑 `click_bell`。调用 `eval` 后机械臂先静止几秒（第一次推理），然后没有提示就开始动，推理时的停顿不是结束。我们测试时它前 2 秒只动右臂（J2 抬 1.2–1.9 rad，最快约 1.5 rad/s；另一条臂只有第一步 J2 的抬升），两个夹爪全程闭合。

#### 用 eval.sh 跑真机

`eval.sh` 调用的官方 `scripts/eval_policy.py` 是为仿真写的，自己写 env 时用上面的主循环更简单。要走这个脚本时：

- 命令加 `--eval_expert_check false`。它默认开启，env 没有 `create_demo_action_list` 时，第一组就会 reset 100 次，然后报错。
- 把 `configs/<task_name>/<setting>/gym_config.json` 的 `max_episode_steps` 设成 1000。它优先于 `deploy_policy.yml` 的 `max_steps`，现有配置大多更小。任务名带 `Real_` 时要有对应的配置目录。
- env 要继承 `gymnasium.Env`，接受 `cfg` 和 `action_config`。`reset(seed=..., options=...)` 返回 `(obs, info)`，`env.step` 返回的 `info["elapsed_steps"]` 是这一组已执行的步数，要有 `.item()`。
- 注册：把 `gym_config.json` 的 `id` 写成 `你的模块:ClickBell`（模块在 `PYTHONPATH` 里），模块里写 `gym.register("ClickBell", entry_point=..., disable_env_checker=True)`。这样不用改官方脚本，也不会被仿真 env 覆盖。

### 4. 配置和常见问题

所有配置都在 `policy/phoenix/deploy_policy.yml`，每个任务的权重、指令和夹爪阈值都已配好，不用改。需要时在命令行用 `--key value` 覆盖（`checkpoint_dir` 和 `phoenix_step` 除外，它们按任务写在 `phoenix_task_settings` 里）。

夹爪闭合规则：模型的命令（开口比例）低于任务的阈值时，夹爪发完全闭合；命令回到“阈值 + 0.05”才张开。`handle_basket`、`item_assembly`、`mixer_operating`、`sample_loading` 设了 `phoenix_gripper_empty_below`，读到没夹东西时约第 4 步回到模型的开口。所以一组开始时夹爪先保持闭合是正常的。

卡住时：30 步没有进展，接下来 2 个动作块把顶部相机画面置黑再规划（`deploy_policy.yml` 的 `phoenix_stall_steps`，0 为关）。另有一条推动规则 `phoenix_nudge`（连续第 2 个几乎不动的动作块换成沿上次运动方向 0.03 rad 的小幅移动），默认关闭：每个动作块换新噪声后，测试中没有再出现过卡住。

| 现象 | 处理 |
|---|---|
| `not the CUDA 12.8 build of torch` | 确认 `TORCH_INDEX_URL` 指向带 cu128 的源，重跑 `setup_env.sh` |
| 下载权重时报 401、403 或 404 | `HF_TOKEN` 的账号还没有开通权限 |
| `Unknown scheme for proxy URL` | `unset ALL_PROXY all_proxy` 后重跑 |
| `task_name '...' has no weights` | 用第 2 节的任务名（可以带 `Real_`），并加载整个 `deploy_policy.yml` |
| `Phoenix Python not found`、`Phoenix-MWA missing`、`No module named 'eval'`、`is not a weights folder` | 运行 `bash policy/phoenix/setup_env.sh --download-checkpoints` |
| `Phoenix worker exited`、`BrokenPipeError` | 模型进程退出了，具体错误在同一个终端里 |
| `CUDA out of memory` | 模型要约 16 GB 空闲显存，跑仿真时连仿真器共约 24 GB |
| `eval` 一直不返回 | 模型进程没有回复，`eval` 没有超时。看同一个终端里模型进程的报错 |
| `No module named 'policy'` | 从仓库根目录运行，并把它加入 `PYTHONPATH` |
| 夹爪能闭合，但张不到 100 mm | 夹爪动作的单位不对，见第 3 节；也查 `max_range_config` |
| 一侧夹爪不动 | `enable()` 之后查 `get_gripper_status().msg.foc_status.driver_enable_status`。我们遇到过上电后驱动没有使能（固件 S-V1.8-8），这时 `move_gripper_m` 不起作用。发状态码 3 可以恢复：我们在开始前以当前开口为目标，每 50 ms 发一次，直到使能，最多 1 秒。pyAgxArm 没有公开调用（`reset_gripper()` 发的是 2，会失能），我们用 `gripper._send_msg(ArmMsgGripperCtrl(value=当前宽度（0.001 mm）, force=1000, status_code=3))`；piper_sdk 是 `GripperCtrl(当前宽度（0.001 mm）, 1000, 0x03, 0)`。不要放进控制循环 |
| 机械臂不动，也不报错 | CAN 接口关闭、急停或示教模式下 SDK 不报错。查 `get_arm_status().msg` 和读数的 `.timestamp` |

## English

Our final-round policy is a world action model (WAM), with one set of weights per task. All our code is in `policy/phoenix/`; the rest is the official code (official `main` at `a485f91`), unchanged. The one exception is `.github/README.md`, a copy of this file, only so that it shows on the GitHub repository page.

1. [Installation](#1-installation)
2. [Testing](#2-testing)
3. [Connecting the AgileX SDK](#3-connecting-the-agilex-sdk)
4. [Configuration and troubleshooting](#4-configuration-and-troubleshooting)

### 1. Installation

You need Linux, an RTX 5090 (the model uses about 16 GB), driver 570 or newer, about 200 GB of disk, `git`, [uv](https://docs.astral.sh/uv/) and Vulkan (for the simulator). This branch (`real`) is our final-round (real-robot) submission; its weights are under `real/`, `encoders/` and `wan_base/` of [`puheliang/RoboSynChallenge-fmc3-no1-paper`](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper). Both repositories are private for now: use an invited account and a read token.

```bash
# Step 1: the official environment. If you already have it, put this repository next to EmbodiChain and activate the environment
export WS=~/RoboSynChallenge_ws && mkdir -p $WS && cd $WS
git clone https://github.com/DexForce/EmbodiChain.git && git -C EmbodiChain checkout tags/v0.2.4.post1
git clone --depth 1 -b real https://github.com/heliang-pu/RoboSynChallenge-fmc3-no1-paper.git RoboSynChallenge
cd $WS/EmbodiChain && uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -e . --extra-index-url http://pyp.open3dv.site:2345/simple/ --trusted-host pyp.open3dv.site
cd $WS/RoboSynChallenge && uv pip install -e .

# Step 2: the model environment and all weights (about 125 GB; rerun to resume)
export HF_TOKEN=<a Hugging Face token with access>
bash policy/phoenix/setup_env.sh --download-checkpoints
```

- The `torch 2.7.1+cu128 (...)` line that `setup_env.sh` prints before downloading the weights must show `available=True` and `sm_120`, which an RTX 5090 needs. On an RTX PRO 6000 of the same architecture we ran the model environment of step 2 and one simulated episode of each of the ten tasks (with the weights copied, not downloaded). We have not run on an RTX 5090.
- With only the `policy/` directory, put it at the root of the official repository and do step 2 only.
- Behind a slow network: `UV_DEFAULT_INDEX` selects a PyPI mirror, `TORCH_INDEX_URL` or `TORCH_FIND_LINKS` the source of torch (it must carry cu128), and `HF_ENDPOINT` the Hugging Face endpoint.

### 2. Testing

For the real robot, see [How to test it](#how-to-test-it) in section 3. The rest of this section is simulation. Activate the official environment; the weights and settings follow from the task name:

```bash
source ~/RoboSynChallenge_ws/EmbodiChain/.venv/bin/activate
cd ~/RoboSynChallenge_ws/RoboSynChallenge
bash policy/phoenix/eval.sh click_bell random 0
bash policy/phoenix/eval.sh drawer_open_place random 0
bash policy/phoenix/eval.sh handle_basket random 0
bash policy/phoenix/eval.sh item_assembly random 0
bash policy/phoenix/eval.sh items_handover random 0
bash policy/phoenix/eval.sh manipulate_pipette random 0
bash policy/phoenix/eval.sh mixer_operating random 0
bash policy/phoenix/eval.sh sample_loading random 0
bash policy/phoenix/eval.sh table_rearrangement random 0
bash policy/phoenix/eval.sh water_pouring random 0
```

Run the first one first. `Metrics saved to` means the installation and the flow work, whether or not this episode succeeded. `item_assembly` can end with a segmentation fault (exit code 139) after a success: it comes after the results are written, and the official expert plan without our code does the same.

The command is `eval.sh <task_name> <setting> [gpu_id] [--key value ...]`. `task_name` is a lower-case name from above; the simulation configs are looked up by it, so simulation runs cannot use `Real_`. `setting` is the simulation scene, `random` or `clear`, which the model does not read. `gpu_id` defaults to 0; on multi-GPU machines use it, not `CUDA_VISIBLE_DEVICES`. Add `--max_episodes 100` to run more episodes.

Results are in the `evaluation_metrics.json` named on the `Metrics saved to` line, where `summary.success_rate` is the success rate. These weights were prepared for the real-robot finals, so a simulation success rate says nothing about real-robot performance.

### 3. Connecting the AgileX SDK

Our code (`policy/phoenix/`) holds no SDK or camera code. The robot-side program connects the arms and cameras and passes an `env` to the policy, with the same interface as in simulation (final-round FAQ item 37).

- **You already have a real-robot env with the simulation's interface:** nothing to write. Check the table of [mistakes that raise no error](#mistakes-that-raise-no-error) and [Connecting and SDK settings](#connecting-and-sdk-settings), follow [How to test it](#how-to-test-it), then run through the [Main loop](#main-loop) or [`eval.sh`](#running-the-real-robot-through-evalsh).
- **You are writing an env:** go through this section from the top and run through the [Main loop](#main-loop).

The robot-side Python environment needs Python 3.10 or newer, the SDK and camera drivers, plus `numpy`, `torch` and `pyyaml`. It needs no GPU. Run from the repository root, which must also be on `PYTHONPATH`. `get_model` starts the model process with `policy/phoenix/.venv_phoenix`, on the same machine. `phoenix_cuda_visible_devices` in `deploy_policy.yml` picks the GPU (default 0). One process runs one task, and the model process exits with the program.

#### Main loop

```python
import yaml
from policy.phoenix import eval as policy_eval, get_model, reset_model

usr_args = yaml.safe_load(open("policy/phoenix/deploy_policy.yml"))  # load the whole file, change only the task name
usr_args["task_name"] = "click_bell"                                 # Real_click_bell also works
model = get_model(usr_args)                                          # starts the model process, about 40 s

for episode in range(num_episodes):
    obs, info = env.reset()                                          # arms at the start pose, grippers closed
    reset_model(model)                                               # every episode
    while True:
        obs, info, truncated, times = policy_eval(env, model, obs)   # infers once, executes 20 steps
        if truncated or env.get_wrapper_attr("is_task_success")():
            break
```

One inference takes about 0.4–0.7 s (about 2–6 s the first time). No commands go out meanwhile; the arms reach the last target and stop. Afterwards, stop calling `eval`; the arms hold the last target. Do not call the arm's `disable()` or `reset()`, at program exit either: `docs/piper/piper_api.md` in the pyAgxArm repository says raised joints fall at once.

In our tests an operator ended almost every episode by key. Running on after the task is done or failed has hardly been tested. The policy does not stop by itself and the arms keep moving, so someone must stay at the emergency stop.

To stop sending at once, raise an exception in `env.step`; it comes out of `eval` as it is, and the model need not be reloaded. Do not interrupt `eval` with a signal while it waits for the model: the reply stays in the pipe, and the next `eval` can execute old actions.

#### Writing env

With pyAgxArm as the example. This only shows the units and the calls; it is not the code we ran:

```python
def step(self, action):                 # torch.float32, shape (1, 14)
    a = action[0].detach().cpu().tolist()
    self.left.move_j(a[0:6])            # left arm J1–J6, radians
    self.left_gripper.move_gripper_m(value=2 * a[6], force=1.0)
    self.right.move_j(a[7:13])          # right arm J1–J6, radians
    self.right_gripper.move_gripper_m(value=2 * a[13], force=1.0)
    self.steps += 1
    ...                                 # wait until 0.1 s after this call began, then read; check for faults before sending (table below)
    return self.read_obs(), 0.0, False, self.steps >= 1000, {"elapsed_steps": torch.tensor([self.steps])}

def read_obs(self):                     # cameras first, then joints
    def opening(gripper):               # opening fraction: 0 closed, 1 fully open
        return min(abs(gripper.get_gripper_status().msg.value) / 0.1, 1.0)
    qpos = [*self.left.get_joint_angles().msg, opening(self.left_gripper),
            *self.right.get_joint_angles().msg, opening(self.right_gripper)]
    return {
        "robot": {"qpos": np.array([qpos], dtype=np.float32)},  # shape (1, 14)
        "sensor": {                     # each of shape (1, 480, 640, 3), uint8, RGB, numpy or torch
            "cam_high": {"color": cam_high},
            "cam_left_wrist": {"color": cam_left_wrist},
            "cam_right_wrist": {"color": cam_right_wrist},
        },
    }
```

`env` also needs: `env.unwrapped.single_action_space.shape` equal to `(14,)`, `env.unwrapped.device` equal to `"cpu"`, and `env.get_wrapper_attr("is_task_success")` returning a function (when a person judges success, it returns False until the episode ends; the result must stay until the next `env.reset`, not clear when read). Without `gymnasium.Env`, `unwrapped` can be `self` and `get_wrapper_attr(name)` can be `getattr(self, name)`.

#### Mistakes that raise no error

| Item | Requirement |
|---|---|
| Gripper action | Metres per finger: 0 closed, 0.05 fully open (100 mm); the policy already clips to this range. `move_gripper_m` takes the total width, so multiply by 2: fully open is `move_gripper_m(0.1)` |
| Gripper observation | An opening fraction, 0–1: the width in metres divided by 0.1, not metres |
| Timing | The policy has no clock. Each `env.step` must last 0.1 s from the moment it is called, or a whole chunk (the 20 actions of one inference) goes out within milliseconds. Do not use a fixed-rate clock (`next_t += 0.1`): after an inference it is several frames behind and sends them all at once, and the arms rush to the last one |
| Images | RGB (`rs.format.rgb8`), 640×480, the newest frame at each step (we run one background thread per camera), no resize or flip. The two wrists must not be swapped |
| Ending an episode | Make `env.step` return `truncated=True` (at step 1000, or when the staff end it by hand) or make `is_task_success()` true. The policy does not count steps. With `terminated=True` alone, `eval` returns early but the caller cannot see why, so it infers and sends again and the arms keep moving |
| Faults | If an arm drops off the bus (the readings stay old), hits an emergency stop or collides, or a camera stalls, the policy raises no error, the SDK usually raises none, and the other arm keeps moving. Check before sending in `env.step` and raise an exception on a problem (the numbers are ours): compare the readings' `.timestamp` with `time.time()`, and past 0.25 s wait 1 s more for a newer one, then stop; stop when a camera has had no new frame for 0.5 s; in `get_arm_status().msg`, stop at once on `arm_status` 1 (emergency stop) or 7 (collision), and after 0.2 s on `arm_status` 5, 6, 8–15 or `ctrl_mode` 2, 6, 7 (6 can show briefly right after enabling); `arm_status` 2, 3, 4 are only warnings |

The simulation and the real robot use the same interface and the same code; the policy does not tell them apart: the gripper action it sends is the model's opening fraction (clipped to 0–1) times 0.05, and the joints are radians, unconverted. The gripper action's unit is the simulation's (the finger joint `joint7` travels 0–0.05 m), which differs from the SDK's, so the real-robot env must multiply by 2. If the real-robot env has already fixed another unit (read as a 0–1 fraction, fully open is only 5 mm; passed straight to the SDK as a width, only 50 mm; neither raises an error), or the gripper observation is not an opening fraction, please tell us and we will change our code. Do not change `phoenix_gripper_scale` yourself: the gripper-close rule calculates with 0.05, so changing it silently breaks the rule.

#### Connecting and SDK settings

These ten sets of weights were tested on our bench (two PiPER arms on firmware S-V1.8-8 and S-V1.8-9, 100 mm grippers, three D435) through pyAgxArm 1.0.0 (commit `841a625`) with the settings below. Anything else we have not tested, so please tell us. The bench uses our own adapter, with the same rules as this `deploy_policy.py` except the limit on a chunk's first step: the bench counts from the last command, this code from the observation. This code itself has only run in simulation, on replays and on a simulated bus; it has not driven the arms yet.

- **Connecting:** fill `firmeware_version` (the SDK's spelling) by firmware, or leave it out: the calls used here send the same frames. Create the gripper before `connect()`: `gripper = arm.init_effector(arm.OPTIONS.EFFECTOR.AGX_GRIPPER)`. After connecting, wait for all feedback: `get_joint_angles()`, `get_gripper_status()` and `get_arm_status()` all return `None` before the first frame, and joints not heard yet read 0, so we wait 50 ms after the first frame. Then `arm.move_j(the current joints)`, then loop on `arm.enable()` until it returns True.
- **Motion:** `move_j`, not `move_js`. Speed 50 %: that is the value if `set_speed_percent` is never called; called with no argument it sets 100, and the SDK documents' examples also pass 100. Keep the SDK's software limits off (the default).
- **Gripper:** 100 mm stroke (`get_gripper_teaching_pendant_param().msg.max_range_config` reads 0.1), force 1 N (the default of `move_gripper_m`).
- **Add nothing else:** one frame per step. The joint limits, at most 0.3 rad per step (the first step of a chunk counts from the observation) and the gripper-close rule are already in the policy. Apart from multiplying the gripper by 2, add no interpolation, limiting or filtering on the robot side.
- **The first frame after an inference:** wait the full 0.1 s for it too, as the table says. On the bench it did not wait, and the second frame followed at once; we have not run a strict 0.1 s per frame on the arms, so if the joins between chunks jerk visibly, please tell us.
- **Cameras:** D435 colour stream, 640×480, 30 fps. We set no `rs.option`, so exposure and white balance stay at the camera's defaults.

With piper_sdk (`C_PiperInterface_V2`) the physical quantities are the same. For joints, at each step `MotionCtrl_2(0x01, 0x01, 50, 0x00)`, then `JointCtrl(*[round(math.degrees(q) * 1000) for q in joints])`, in 0.001 degrees. For the gripper, `GripperCtrl(round(width * 1e6), 1000, 0x01, 0)`, with `width` the total width in metres, in 0.001 mm; keep the force and the status code, whose defaults are zero force and disable. The readings are `GetArmJointMsgs().joint_state.joint_1` to `joint_6` and `GetArmGripperMsgs().gripper_state.grippers_angle`, in the same units; they all read 0 before the first frame, so wait there too. We checked on a simulated bus that the command frames are the same, but these weights have not been tested through piper_sdk.

#### Start pose

Fixed, the same as the simulation's `init_qpos` and the same for all ten tasks, with the grippers closed. In the order of `qpos`:

```text
[-0.05918411, 0.00076794, -0.12870058, -0.13548991, 0.29586821, 0.13372713, 0.0,
  0.08932595, 0.00970403, -0.21027726, -0.08838347, 0.39285615, 0.08686504, 0.0]
```

`init_qpos` in `gym_config.json` is 16-D and alternates left and right. Do not read it as the first six and the next six. The policy keeps J2 at 0.02 or above, and in our tests J2 of both arms also started at 0.02, with the rest the same. Still start from the numbers above: the difference is within check 1's tolerance, and J2 moves by that much in the first step.

The main loop calls `env.reset` as soon as an episode ends, and the arms must not move by themselves at that moment. Move them back only after the staff confirm. This move passes none of the policy's rules and avoids nothing, so take out anything still held first and set the scene after it (we confirm twice, open the grippers first, and move back along a smooth 50 Hz trajectory at about 0.8 rad/s on average, 1.5 rad/s at its peak). Once the scene is set and confirmed again, close the grippers, wait 1 s (hands out of view), read the first `obs` and return. The arms must be at rest by then, because the first step's limit and the plan for the first 20 steps both start from that frame.

#### How to test it

The arms move as soon as they go to the start pose, so someone must be at the emergency stop from check 1 on. These commands bypass the policy's limits, and a mistake goes straight to the arms.

1. **Readings:** at the start pose, `qpos` is within about 0.03 rad (grippers about 0.05) of the 14 numbers above.
2. **Gripper:** at the start pose, read the joints once (`get_joint_angles().msg` is a list the SDK updates in place, so copy it), then send those same joints through `env.step` at every frame, changing only the gripper command and repeating each value for about 2 s, with hands off the fingers. First change only `action[0, 6]` (the left gripper) and check by eye that the left one moves: the fingers move in `cam_left_wrist` and not in `cam_right_wrist`. `qpos` alone cannot show swapped sides. Then both together: with 0.05 the gripper opens about 100 mm and `qpos[0, 6]`, `qpos[0, 13]` read about 1.0; with 0.025, about 50 mm and about 0.5; with 0, closed and about 0.
3. **Timing:** with the same command, 20 `env.step` calls in a row take about 2 s, and the readings' `.timestamp` and the images update every time. Then pause 1 s (like an inference) and call it 5 more times; each must still take about 0.1 s.
4. **Cameras:** normal colours; in `cam_high` the left arm is on the left of the image.
5. **Run the policy once without moving the arms:** temporarily replace `env.step` with a version that records and does not send, and call `eval` once. `env.step` should be called 20 times, and the first action's joints should be within about 0.1 rad of the start pose. If they are far off, do not move the arms: check the order and units of `qpos` first.
6. **Real motion:** run `click_bell` first. After `eval` is called the arms stay still for a few seconds (the first inference), then start moving without warning, and the pauses during inference do not mean it has ended. In our tests it moves only the right arm for the first 2 s (J2 rises 1.2–1.9 rad, at up to about 1.5 rad/s; the other arm only has the J2 lift in the first step) and both grippers stay closed throughout.

#### Running the real robot through eval.sh

The official `scripts/eval_policy.py` that `eval.sh` calls is written for simulation; when you write an env, the main loop above is simpler. To go through this script:

- Add `--eval_expert_check false` to the command. It is on by default, and an env without `create_demo_action_list` resets 100 times in the first episode and then raises an error.
- Set `max_episode_steps` in `configs/<task_name>/<setting>/gym_config.json` to 1000. It takes precedence over `max_steps` in `deploy_policy.yml`, and most current configs have less. A task name with `Real_` needs a config folder of that name.
- The env must inherit `gymnasium.Env` and accept `cfg` and `action_config`. `reset(seed=..., options=...)` returns `(obs, info)`, and `info["elapsed_steps"]` from `env.step` is the number of steps in this episode, with `.item()`.
- Registering: write the `id` in `gym_config.json` as `your_module:ClickBell` (with the module on `PYTHONPATH`), and in the module `gym.register("ClickBell", entry_point=..., disable_env_checker=True)`. This needs no change to the official script, and the simulator env does not override it.

### 4. Configuration and troubleshooting

Everything is in `policy/phoenix/deploy_policy.yml`, with each task's weights, instruction and gripper thresholds already set. It needs no change. Use `--key value` on the command line to override an item (except `checkpoint_dir` and `phoenix_step`, which are set per task in `phoenix_task_settings`).

The gripper-close rule: when the model's command (an opening fraction) is below the task's threshold, the gripper is sent fully closed; it opens only when the command reaches "threshold + 0.05". `handle_basket`, `item_assembly`, `mixer_operating` and `sample_loading` set `phoenix_gripper_empty_below`, so a gripper that reads as empty goes back to the model's opening at about step 4. So grippers staying closed at first in an episode is normal.

When stuck: after 30 steps without progress, the next 2 chunks are planned with the top camera black (`phoenix_stall_steps` in `deploy_policy.yml`, 0 turns it off). A nudge rule, `phoenix_nudge` (the second chunk in a row that plans almost no motion is replaced by a 0.03 rad move along the last motion direction), is off by default: with fresh noise for every chunk, no stall has occurred in our tests.

| Symptom | Fix |
|---|---|
| `not the CUDA 12.8 build of torch` | point `TORCH_INDEX_URL` at a source with cu128 and rerun `setup_env.sh` |
| 401, 403 or 404 while downloading the weights | the account of `HF_TOKEN` has no access yet |
| `Unknown scheme for proxy URL` | `unset ALL_PROXY all_proxy` and rerun |
| `task_name '...' has no weights` | use a task name from section 2 (`Real_` is allowed) and load the whole `deploy_policy.yml` |
| `Phoenix Python not found`, `Phoenix-MWA missing`, `No module named 'eval'`, `is not a weights folder` | `bash policy/phoenix/setup_env.sh --download-checkpoints` |
| `Phoenix worker exited`, `BrokenPipeError` | the model process exited; the actual error is in the same terminal |
| `CUDA out of memory` | the model needs about 16 GB free, about 24 GB with the simulator |
| `eval` does not return | the model process does not answer, and `eval` has no timeout. Read the model process's errors in the same terminal |
| `No module named 'policy'` | run from the repository root and put it on `PYTHONPATH` |
| the gripper closes but does not reach 100 mm | wrong unit for the gripper action, see section 3; also check `max_range_config` |
| one gripper does not move | after `enable()`, check `get_gripper_status().msg.foc_status.driver_enable_status`. We saw a gripper come up with its driver disabled (firmware S-V1.8-8), and `move_gripper_m` then has no effect. Status code 3 brings it back: before starting, we send it every 50 ms with the current opening as the target until enabled, for at most 1 s. pyAgxArm has no public call for it (`reset_gripper()` sends 2, which disables), so we use `gripper._send_msg(ArmMsgGripperCtrl(value=current width in 0.001 mm, force=1000, status_code=3))`; in piper_sdk it is `GripperCtrl(current width in 0.001 mm, 1000, 0x03, 0)`. Keep it out of the control loop |
| the arms do not move and nothing raises an error | with the CAN interface down, under an emergency stop or in teach mode, the SDK raises no error. Check `get_arm_status().msg` and the readings' `.timestamp` |
