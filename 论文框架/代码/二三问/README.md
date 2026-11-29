# 第二问与第三问复算

依赖为 Python 3.11+、NumPy、SciPy、Matplotlib、scikit-learn、threadpoolctl 和 python-calamine。代码默认读取仓库的 `赛题相关/数据`。论文附录收录完整程序，复算入口如下。

## 第二问

`数据/十炉筛查与复核逐点.csv` 是筛查冻结点，保留多证据分段筛查和多尺度评分复核各自的标记。其散列与 `数据/筛查结果冻结.json` 一起核对。`q2_primary_screen.py` 读取原始 XLSB 和选型参考逐点复算主筛查。辅助复核沿用冻结标记。回填程序复用原来的误差容限和布点种子。在本目录依次运行：

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B q2_primary_screen.py
foreach ($program in @('mask_all.py','blind_repair.py','targeted_repair.py','risk_gate.py','validate_gap_edges.py')) {
  python -B "补值复算/$program"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
python -B q2_process.py
~~~

补值输出保存在 `补值复算/复算输出`。用于合稿的核对副本位于 `数据`。`q2_process.py` 由该副本生成工艺曲线、排放及供氧响应统计。

## 第三问

由第二问得到事件时差后，运行 `python -B q3_ensemble.py`。它核对十份 XLSB 的哈希，在十次外层留一中分别训练单炉模型，选择光谱残差修正，并重计联合工况。既有联合工况逐点结果位于 `数据/气体可用工况_十折预测.csv`。评分取可核实测目标。图表由 `python -B make_paper_tables.py` 生成。

联合工况的十折全程预测可按下面的入口另行复算。候选时差使用此次侧边验证冻结的事件文件。该过程按预测发布时能收到的原表烟气读数建模。

~~~powershell
$j = Resolve-Path '第三问联合复算'
$workbooks = Resolve-Path '../../../赛题相关/数据'
$common = @('--v1',"$j/资料",'--v2',"$j/范围",'--data',$workbooks)
python -B "$j/forecast_local.py" @common --previous "$j/对照" --phase optical --outer single --out "$j/复算输出/主体"
python -B "$j/forecast_startup.py" @common --tail "$j/复算输出/主体" --full-model gas_optical_residual --out "$j/复算输出/全程"
~~~

固定 6C02108 共同测试的复算沿用上面的 `$j` 和 `$common`，在每组八炉拟合后只用该组的验证炉校准：

~~~powershell
$test = "$j/复算输出/固定一炉对照"
$tail = "$test/双留炉40秒起光谱预测"
$full = "$test/双留炉全程预测"
python -B "$j/forecast_local.py" @common --previous "$j/对照" --phase optical --outer double --delay 0 --out $tail
python -B "$j/forecast_startup.py" @common --tail $tail --full-model gas_optical_residual --out $full
python -B "$j/compare_fixed_heat.py" --source $test --out "$test/共同测试" --test-heat 6C02108
~~~

整篇 PDF 由论文目录的 `build_pdf.py` 更新。
