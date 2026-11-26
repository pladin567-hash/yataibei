# 2026 亚太杯 B 题论文框架

主文件为 [main.tex](main.tex)。首页的参赛编号、标题、摘要和关键词分别由文件开头的四个命令填写。正文使用 A4、12 磅，中文正文优先宋体、标题使用黑体，拉丁字母优先 Times New Roman。没有这些字体的系统使用 LaTeX 配套字体。编号和正文页码在页眉统一显示。

在本目录连续运行两次 XeLaTeX，确认 PDF 书签、页码及附录导航完整。

```bash
xelatex -halt-on-error main.tex
xelatex -halt-on-error main.tex
```

B 题正式题面有三问。问题分析保留了队内要求的第四问备用位。第一问的模型、十炉曲面和验证在 [q1.tex](q1.tex)，由主文件加载。第二、三问留给后续合稿。图 1 根据本届 B 题的设备及信号关系重绘。[B 题英文原题](../赛题相关/原题/2026_B题_英文原题.pdf)

在本目录安装 `numpy scipy python-calamine` 后，可运行以下命令，从十份官方附件重新生成结果、掩码和补全清单。第二个参数可改为本机的任意输出目录。

```bash
python "代码/q1_reconstruct.py" "../赛题相关/数据" "../制作记录/第一问复算"
```

这份框架用中文供队内起草。英文赛的正式版按组委会规则执行。[组委会写作与提交规范](https://m.saikr.com/contest/notice_detail/50844)
