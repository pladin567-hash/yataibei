# 2026 亚太杯 B 题论文框架

主文件为 [main.tex](main.tex)。首页的参赛编号、标题、摘要和关键词分别由文件开头的四个命令填写。正文使用 A4、12 磅，中文正文优先宋体、标题使用黑体，拉丁字母优先 Times New Roman。没有这些字体的系统使用 LaTeX 配套字体。编号和正文页码在页眉统一显示。

最新编译稿固定为 [B题论文.pdf](B题论文.pdf)。改动论文源稿、插图或附录代码后，在本目录执行下面的构建命令。它会运行两遍 XeLaTeX，并更新 PDF 和构建记录 `pdf-build.json`。提交时将两者和源稿放进同一个 PR。

```bash
python -X utf8 build_pdf.py
python -X utf8 build_pdf.py --check
```

GitHub Actions 核对提交中的 PDF 与源稿。核对通过后，会把对应的 PDF 上传为 `apmcm-b-paper-pdf`。

B 题正式题面有三问。当前合稿含第一问[光谱筛查与连续重建](q1.tex)、第二问[吹氧与烟气过程](q2.tex)和第三问[实时烟气预测](q3.tex)。第一问原始留点及宽缺口盲测见[第一问复算](代码/复算/README.md)。第二问的冻结掩码、信号重建、第三问十炉预测及结果见[二、三问复算](代码/二三问/README.md)。图 1 根据本届 B 题的设备及信号关系重绘。[B 题英文原题](../赛题相关/原题/2026_B题_英文原题.pdf)

本仓库的下列命令保留时间筛查与邻谱修正的对照基线，可用于原始读取及双线性插值复算。第一问主方案的筛查、补值与验证步骤见正文及附录。运行基线前需安装 `numpy scipy python-calamine`，第二个参数可改为本机的输出目录。

```bash
python "代码/q1_reconstruct.py" "../赛题相关/数据" "../制作记录/第一问复算"
python "代码/q1_validation.py" "../制作记录/第一问复算" "../制作记录/第一问复算/遮蔽与峰形.json"
python "代码/q1_injection.py" "../制作记录/第一问复算" "../制作记录/第一问复算/注入恢复.json"
python "代码/q1_surface_checks.py" "../制作记录/第一问复算" "../制作记录/第一问复算/分轴留点.json"
```

每个炉次的补点清单包含修复路径，复核清单包含未自动删除的候选连通区。NPZ 的 `surface_censored` 标记含饱和角点的插值单元，形状为时间采样数减一乘波长通道数减一。安装 `matplotlib` 后，可用 `代码/q1_validation_plot.py` 读取遮蔽与峰形 JSON，重绘 `figures/q1-peak-validation.png`。

这份框架用中文供队内起草。英文赛的正式版按组委会规则执行。[组委会写作与提交规范](https://m.saikr.com/contest/notice_detail/50844)
