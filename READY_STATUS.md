# T10 正式提交状态

## 已完成的文件

- `deliverables/T10_SLLM_Final_Paper.pdf`：IEEEtran 双栏，11页总长；
  正文10页，参考文献从第11页开始，首页有 GitHub URL。
- `deliverables/T10_SLLM_Final_Presentation.pdf`：17页黑白最终格式演示；
  首尾页有 GitHub URL，包含 field map、方法、结果、限制、团队分工和 AI 使用。
- `sources/paper/` 是旧版 LaTeX 快照，尚未同步最终 Overleaf 源码；
  `sources/presentation/` 提供可编辑 LaTeX；
  演示 PDF 是官方接受的格式，不要求必须另交 PPTX。
- 根 README、原创顶层文件 MIT LICENSE、dataset/checkpoint notices。
- 固定 SC 题单、三预算完整原始记录、CPU 重评与敏感性分析、固定依赖。
- 本地 `code_snapshots/` 中的已知方法源代码和 pin，用于团队审阅；
  队友私有源代码不会自动上传到公开仓库。
- `COMPUTE_LEDGER.csv`、提交 comment 模板、演讲时间建议和哈希清单。

## 仍然不能诚实标记“全部满足”的事项

1. **私有子仓库。** 匿名检查：CACTest、SC、shared-state-builder 为200；
   BF和Adaptive为404。队友必须公开最终方法代码，或授权等价的公开发布，
   并给出其代码license。公开总仓库不等于所有子模块可公开复现。
2. **Chen代码。** 已确认还没拿到最终controller代码、配置和实验日志。
   不会用旧0.6B controller或虚构实现冒充论文里4B/14B实验。
3. **BF最终原始记录。** 现有可读仓库里没有与最后14B/train-200表完全对应
   的raw archive和环境manifest。PPT数值不是独立日志核验。
4. **严格共同设置。** 当前SC/BF/Adaptive不是全部同hardware/backend、
   相同completion协议的已核实实验；SC同批题full-budget Single尚未运行。
   需要组员提供已有匹配实验，或补跑对应reference。文中已写清限制，
   但限制说明不能代替课程要求的一套严格共同设置。
5. **完整环境与compute。** SC固定环境已有；其他方法的最终完整版本锁、
   GPU数量/硬件、training和collection GPU-hours仍需补齐。
   4.35小时是SC成功engine时间，不是全组总GPU-hours。
6. **作者核对与个人贡献。** 每位作者确认自己段落、贡献与AI声明；
   每个人从自己的GitHub账号提交自己的工作，不能由代理冒名补commit。

这些是实质性缺口，不会通过删掉DRAFT、改文件名或把checkbox勾上消失。
PDF本身可以打开和上传；目前不能保证整体项目已满足所有复现与比较要求。

## 正式提交规则（已读取官方PDF）

- 截止：**2026年12月18日（周五）23:59 ET**。
- 地点：CourseWorks → Assignments → Final Project Submissions。
- 一名成员代表T10提交，其他成员不重复提交。
- 上传 `T10_SLLM_Final_Paper.pdf` 与 `T10_SLLM_Final_Presentation.pdf`；
  必须与GitHub `deliverables/` 的文件字节一致。
- comment填写公开仓库URL；没有tracking dashboard就不虚构链接。
- 论文正文8–10页不含参考文献；IEEE conference LaTeX；首页仓库URL。
- 演示10分钟+5分钟Q&A，所有成员参与；首尾仓库URL。
- 仓库公开、README可复现、固定依赖/seed、LICENSE、无超过100MB文件。
- 逐方法报告GPU类型、数量、总GPU-hours，速度比较要同系统同GPU。
- README和演示模板可调整，正式要求不能用模板自由度替代。

## 给队友的一段话

“我已经把论文PDF、最终格式演示PDF、README、SC代码/原始结果/CPU诊断、
LaTeX源码和提交comment整理好了。正式要求是公开仓库且所有方法能复现。
麻烦Yuetong/Bowen公开或授权发布最终方法版本，补最终raw logs和环境/compute；
Chen补controller代码/config/log。我们还要确认共同设置和reference是否齐全，
然后由一人把与GitHub deliverables完全相同的两份PDF提交到CourseWorks。”
