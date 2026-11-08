# CACTest

小组实验总仓库。各成员在独立方法仓库日常维护，这里通过 Git submodule 引用选定提交，GitHub 显示为“方法目录 @ 提交号”。

| 子模块 | 独立仓库 | 方法负责人 |
|---|---|---|
| self_consistency | https://github.com/muyun-yang/self-consistency | Muyun |
| budget_forcing | https://github.com/ml7523/budget-forcing | Yuetong |
| adaptive_restart | https://github.com/bowenwan6/adaptive-restart | Bowen |

其他成员可按相同方式接入自己的方法仓库。

## 克隆

```bash
git clone --recurse-submodules git@github.com:muyun-yang/CACTest.git
cd CACTest/self_consistency
```

已有 checkout 在保存本地修改并拉取总仓库后执行：

```bash
git submodule update --init --recursive
```

如果之前克隆过普通目录或 subtree 版本，先备份修改；迁移遇到目录残留时可重新克隆到新目录。
私有子仓库的权限独立管理：组员需要对应方法仓库访问权限，只有 CACTest 权限不能打开或下载私有子模块代码。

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

Budget Forcing 和 Adaptive/Restart 的安装与运行说明分别见对应子模块的 README。更新其他方法引用时，用相应目录替换上例的 self_consistency，并确认对应仓库的目标分支或提交。
