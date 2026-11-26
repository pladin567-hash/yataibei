# 亚太杯 2026 · B 题小组仓库

本组选择 2026 年 APMCM 英文赛 B 题，研究转炉炼钢过程中的炉口火焰光谱与烟气监测数据。赛题、规范、往年资料和参考论文从以下目录进入。

| 目录 | 内容 |
| --- | --- |
| [赛题相关](赛题相关/) | B 题英文原题、中文译文、10 炉 XLSB 和数据校验表 |
| [赛事相关](赛事相关/) | 组委会参赛规则、纪律与提交方式、报名通知、章程，以及队内整理的写作核对要点和 B 题背景 |
| [优秀论文合集](优秀论文合集/) | 2015 至 2026 年间 11 个年份、39 道题的原题与对照译文、已取得的附件，以及 55 篇公开优秀或获奖论文。可查[赛题收录清单](优秀论文合集/赛题收录清单.csv)和[论文收录清单](优秀论文合集/论文收录清单.csv)。 |
| [B题参考论文](B题参考论文/) | 主对话整理的 B 题 v11 中文和英文参考论文，同一篇论文的两个语种，仅供队内学习 |

## 本届 B 题数据

下载或同步后，使用 [赛题相关／数据](赛题相关/数据/)中的 10 个工作簿。附件 01 对应炉号 `6B03205`，已替换为 **2026 年 11 月 26 日 11:26:20** 组委会发布的更正版。其 SHA-256 为 `8c73aaefadb9c8d8c3f83b193d9b4583dcfdfb239446c69b7eacd4120820783c`。其余 9 个工作簿来自原赛题包。[本届赛题发布](https://m.saikr.com/contest/notice_detail/50845) · [B 题数据更正公告](https://m.saikr.com/contest/notice_detail/50876) · [数据校验表](赛题相关/数据校验.csv)

## 写作和提交

比赛于北京时间 **2026 年 11 月 30 日 09:00** 截止。参赛规则原件和提交说明原件在 [赛事相关](赛事相关/)；摘要、控制页、命名及 AI 使用记录可在同目录的写作核对要点中逐条核对。模板、控制页及单独的格式说明的官方入口由开物平台提供，下载页面要求登录。[组委会参赛规则](https://www.apmcm.org/detail/2513) · [纪律和提交方式](https://m.saikr.com/contest/notice_detail/50843) · [格式、模板与控制页公告](https://m.saikr.com/contest/notice_detail/50844) · [AI 工具使用规定](https://m.saikr.com/contest/notice_detail/50212)

## 往届资料

- 目录按「年份／赛项／题号」排列。每题的原题、已取得的附件和论文分别放在「原题」「数据」「优秀论文」。题面以组委会原件为准。
- 2025 年英文赛是 A、B、C、D 四题，夏季中文赛是 A、B、C 三题。2022 年「一月场」沿用组委会的届次命名，实际于 2023 年 1 月举行。
- 2025 年英文赛四题校订了中文题面，书目和大型源数据表保留原样供右栏对照。其余往届题目的对照译文标为机器初译，阅读时请与右侧原页核查公式、数字和术语。
- 2018 年英文赛 A 题的 Excel 和动作记录使用一致的匿名编号。处理范围与原件来源见该题数据目录的说明。
- 2015 年 B、C 题的外部数据入口见原题及组委会更正公告。归档未取得可核验的官方数据文件。[2015 B 题数据公告](https://m.saikr.com/c/nd/3397) · [2015 赛题发布](https://www.apmcm.org/detail/2313)
- 往届论文来自组委会公开优秀论文包和已核验的公开获奖稿，仅供队内参赛学习，引用时注明出处。[往届赛题](https://www.apmcm.org/list/problems) · [组委会优秀论文汇总](https://m.saikr.com/contest/notice_detail/48433) · [往届获奖名单](https://www.apmcm.org/list/prize)

## Git 协作

`main` 放三人确认后的论文和代码。`一号`、`二号`、`三号` 各保留一条个人分支。

1. 开始一轮讨论前，先在自己的分支同步最新 `main`。改完一个实验版本就单独提交并推送，例如「第一问 v1」「第一问 v2」「第二问 v1」。已有草稿 PR 会随推送更新。用新提交继续修改可保留旧版的记录。
2. 在 GitHub 向 `main` 开一份草稿 PR。`Commits` 页列出各次提交。点对应提交查看这一次的差异，再点 `Browse files` 可查看当时的文件版本。`Files changed` 显示分支当前相对 `main` 的差异。
3. 晚上讨论各版后，把选中的段落、参数和代码整理到其中一条已有个人分支的最后一条提交。提交名可用「晚间定稿」，并记录所采用的来源提交。混合方案时，把未采用的内容恢复到选定版本，用新提交保存结果。
4. 定稿流程启用后，在 GitHub Actions 手动运行「创建定稿 PR」，填写个人分支和定稿提交的完整 SHA。若该分支仍有草稿 PR，勾选关闭原草稿。旧 PR 的讨论和提交链接会随定稿 PR 留档。三人在新 PR 上分别点 `Approve`，符合分支规则后由一人手动合并。

### 方案自动对照

「草稿方案对照」读取三条个人分支对 `main` 的开放 PR，把每次提交的固定链接写进 PR 评论。有人打开、更新或关闭草稿，或 `main` 更新时，报告会随之刷新。

- Markdown 与 LaTeX 按标题识别段落。Word 和其他二进制文件可比较是否修改了同一文件。
- JSON 与 TOML 按字段对照参数值。数据清单按附件编号显示文件名、版本和 SHA-256 变化，工作簿改动也进入报告。
- 两个快照对同一处给出不同结果时，评论会列出各自的提交。不同个人分支同时更改数据与参数时，会提示使用同一数据版本复跑。模型优劣由实际实验结果决定。
- 定稿流程会核对选定提交里的 10 个 XLSB 与数据清单完全对应，再核对 SHA-256。仓库尚未约定通用建模运行入口，当前的数据检查覆盖版本与文件完整性。

### 首次启用

仓库管理员需要为 `main` 启用仓库规则集，要求通过 PR 合并、三位有写权限的队员都批准、推新改动后清除旧批准，并留空绕过名单。保持自动合并关闭，在 GitHub Actions 设置中允许机器人创建 PR。这个配置的首次合入同样需要三人确认所审查的提交。合入后共用检查覆盖三条个人分支。

定稿流程会在创建 PR 前检查三票规则是否生效、可写成员是否仍为登记的三人，以及选定分支 SHA、当前 `main` 和 B 题数据能否核对。分支保护由 GitHub 的规则集执行。 [GitHub 仓库规则集](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/available-rules-for-rulesets) · [Actions 创建 PR 设置](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/enabling-features-for-your-repository/managing-github-actions-settings-for-a-repository#preventing-github-actions-from-creating-or-approving-pull-requests)

```bash
git clone https://github.com/pladin567-hash/yataibei.git
cd yataibei
git switch main
git pull --ff-only origin main
git switch --track origin/一号
```

首次检出个人分支时，把「一号」换成自己的分支名。已检出过可用 `git switch 一号` 切回。

本地可用 Python 3.11 或更新版本预览最近推到三条分支的提交和数据检查。

```bash
git fetch origin
python -X utf8 .github/scripts/team_review.py local
python -X utf8 .github/scripts/team_review.py verify-data
```
