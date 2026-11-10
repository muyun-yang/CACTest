# CACTest

小组实验总仓库。各成员在独立方法仓库日常维护，这里通过 Git submodule 引用选定提交，GitHub 显示为“方法目录 @ 提交号”。

| 子模块 | 独立仓库 | 方法负责人 |
|---|---|---|
| self_consistency | https://github.com/muyun-yang/self-consistency | Muyun |
| budget_forcing | https://github.com/ml7523/budget-forcing | Yuetong |
| adaptive_restart | https://github.com/bowenwan6/adaptive-restart | Bowen |
| shared_state_builder | https://github.com/ml7523/shared-state-builder | Yuetong（共用数据生成） |

`shared_state_builder` 负责生成所有方法共用的截断推理状态，不执行 BF、Continue 或 Branch 动作。其他成员可按相同方式接入自己的方法仓库。

## 克隆

```bash
git clone --recurse-submodules git@github.com:muyun-yang/CACTest.git
cd CACTest
```

已有 checkout 在保存本地修改并拉取总仓库后执行：

```bash
git submodule update --init --recursive
```

如果之前克隆过普通目录或 subtree 版本，先备份修改；迁移遇到目录残留时可重新克隆到新目录。
私有子仓库的权限独立管理：组员需要对应方法仓库访问权限，只有 CACTest 权限不能打开或下载私有子模块代码。

## 共用截断状态数据

先在 `shared_state_builder` 中用 Qwen3-14B BF16 的普通 Single 推理生成完整 token 轨迹，再选择截断点。它输出 `trajectories.jsonl`、供各 action 共用的 `states.jsonl`，以及**不传给 action** 的 `labels.jsonl`。每个 state 保存精确的 `prompt_ids`/`prefix_ids` 和 `total_budget`、`spent_tokens`、`remaining_tokens`。各方法应读取同一份 `states.jsonl` 和同一组 `state_id`，并使用相同模型 checkpoint、tokenizer 与动作协议。

公开子仓库不复制整份 MATH-500 测试文件；首次运行会从固定版本的 Hugging Face 地址下载，并校验 SHA-256。安装、运行和 `--resume` 说明见[生成器 README](https://github.com/ml7523/shared-state-builder#readme)。正式 14B BF16 生成需要能装下该模型的 GPU；先确认资源再运行。

本次也把 `budget_forcing` 子模块指向支持这些 state 的版本。它的 `run_action(backend, state, action="continue" | "budget_forcing", protocol=..., seed=...)` 接收上述 token ID 和剩余预算，返回统一的 `status`、`done`、`final_answer`、`finish_reason`、新增及累计 token 成本和 traces。具体协议及已知接口差异见 [BF action 文档](https://github.com/ml7523/budget-forcing/blob/main/docs/SHARED_ACTION_INTERFACE.md)。生成器只创建 state，BF 子模块才执行 action；两者分别更新指针。

## 更新 SC 引用

先在独立 SC 仓库提交并推送，随后在 CACTest 根目录执行：

```bash
git pull --ff-only origin main
git -C self_consistency fetch origin main
git -C self_consistency checkout origin/main
git add self_consistency
git commit -m "Update SC version"
git push origin main
```

checkout 前保存子模块内的修改。总仓库固定一个具体提交，不会自动跟随独立仓库的新提交。
SC 的安装、测试和运行说明见子模块 README；本总仓库不使用 subtree 同步。

Budget Forcing、Adaptive/Restart 和共用数据生成器的安装与运行说明分别见对应子模块的 README。更新其他引用时，用相应目录替换上例的 self_consistency，并确认对应仓库的目标分支或提交。
