# RoboSynChallenge — team fmc3-no1: code for the paper

[中文](#中文) | [English](#english)

## 中文

fmc3-no1 队 RoboSynChallenge 论文的代码。两轮比赛的提交各占一个分支；权重都在 Hugging Face 仓库
[`puheliang/RoboSynChallenge-fmc3-no1-paper`](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper)。

| 分支 | 内容 | 权重 |
|---|---|---|
| [`sim`](../../tree/sim) | 初赛（仿真）提交：π0.5，十个任务各一个模型。安装和评测见该分支的 `README.md` | `sim/` |
| [`real`](../../tree/real) | 决赛（真机）提交：WAM（world action model，世界动作模型）策略，十个任务各一个模型，加动作后处理规则。安装和运行见该分支的 `policy/phoenix/README.md` | `real/`、`encoders/`、`wan_base/` |

```bash
git clone -b sim  https://github.com/heliang-pu/RoboSynChallenge-fmc3-no1-paper.git   # 初赛
git clone -b real https://github.com/heliang-pu/RoboSynChallenge-fmc3-no1-paper.git   # 决赛
```

两个仓库目前是私有的。

## English

Code of team fmc3-no1's RoboSynChallenge paper. Each round's submission is one branch; all weights are in the Hugging Face
repository [`puheliang/RoboSynChallenge-fmc3-no1-paper`](https://huggingface.co/puheliang/RoboSynChallenge-fmc3-no1-paper).

| Branch | Contents | Weights |
|---|---|---|
| [`sim`](../../tree/sim) | preliminary-round (simulation) submission: π0.5, one model per task for the ten tasks. Setup and evaluation: `README.md` on that branch | `sim/` |
| [`real`](../../tree/real) | final-round (real-robot) submission: a WAM (world action model) policy, one model per task for the ten tasks, plus action post-processing rules. Setup and use: `policy/phoenix/README.md` on that branch | `real/`, `encoders/`, `wan_base/` |

```bash
git clone -b sim  https://github.com/heliang-pu/RoboSynChallenge-fmc3-no1-paper.git   # preliminary round
git clone -b real https://github.com/heliang-pu/RoboSynChallenge-fmc3-no1-paper.git   # final round
```

Both repositories are private for now.
