# 复算日频研究

报告见 [DAILY_REPORT](DAILY_REPORT.md)，每个 R 编号的事前规则、结论与汇总文件在本目录。R60 使用 v2。只需要查看结果时直接读各版的 results.md 和 JSON。历史研究结束后不自动重复运行。

## 环境

本机为 Python 3.12，DuckDB 1.5.2、NumPy 1.26.4、pandas 2.3.3、PyArrow 22.0.0、SciPy 1.17.0、LightGBM 4.6.0、Matplotlib 3.10.8、pytest 9.0.2。使用 [既有输入](DATA.md)，只读 SQL 和 Parquet。日期和板块定义由 r53_volume_reversal.py 提供。用户原始行情、候选表、逐日聚合及直接输出留在本地，GitHub 仅保存代码、研究文档、图和紧凑数值。未使用券商或交易权限。

## 原运行顺序

从仓库根目录运行。每行仅用于复算，前置输出存在时直接使用。训练 20 个月，每个折首前严格完成三日标签。大部分程序依赖 scratch 下早期版本产生的候选或日表。R58、R60、R61、R64、R67 有本版研究因子时可用 --reuse-features。

```powershell
python research/r57_rolling.py
python research/r58_timing.py
python research/r59_sign.py
python research/r60_anchor.py
python research/r61_participation.py
python research/r62_common.py
python research/r63_breadth.py
python research/r64_cashflow.py
python research/r65_defensive.py
python research/r66_bound.py
python research/r67_inventory.py
python research/r68_uncertainty.py
python research/r69_clock.py
python research/plot_daily_report.py
python -m pytest -q research/test_daily_reversal.py
```

单独运行 plot_daily_report.py 只依赖仓库内的数值汇总和本机中文字体。测试用手造输入检查公式与时间块逻辑，不对行情做校验。每次运行历史计算都会重写对应本地研究输出；旧版本日表须与签发版程序配套。

## 文件依赖

- R57 产生十年候选和市场状态。R58、R59、R60 分别据此计算新增字段。R60 的价格与盈利候选用于 R61、R64 和 R67。R63 独立计算共同压力。
- R62 只取 R61 的逐日读数。R65 对 R64 的风险目标模型添加两个同池对照。R66 用 R65 的原会话状态与报价，R68 对七份日表同步抽样。R69 用 R64 原候选与 R65 的共同日。
- R57、R58、R60、R61、R64、R67 的年度候选按各卡条件在统一宽市场上求机会数。各臂收益只按该卡交易池计算。r57_rolling.py 中按日期聚合，三日主标签的完整交集与辅助分母分开。R67 的弱市不作预测。R61 对原有排名做事后 OLS，不把残差放回策略。

本地交互版由 python research/build_daily_report.py 生成，另用 Python 的 Markdown 与 Beautiful Soup 4。两幅图和全部 81 行内嵌，打开 research/DAILY_REPORT.html 即可离线阅读。文中通向原卡与程序的链接指向 GitHub 研究分支。

## 微盘反转机制专题 R70–R78

[正文](MECHANISM_REPORT.md) 和 [离线阅读版](MECHANISM_REPORT.html) 采用相同的汇总。离线阅读版含七个弱段、十六折内外估计、同档对照的年度分解与状态切换，以及两种固定预算下的条件上界。直接打开 HTML 即可。运行研究需要本地已存在的原项目行情、日历、上一批研究候选与日表。仅看报告、重建图和离线页面不需要股票输入。

|工作|新增依赖与边界|
|---|---|
|[R70](R70-v2.md) 非对称风险|R64 的年度结果、R65 共同日、R69 冻结名单，先前的交易日历和日线。|
|[R71](R71-v2.md) 融资构成|原日期与板块、日线及原融资字段。无配对，程序的 --built 只在本机已有冻结公式结果时使用。|
|[R72](R72-v2.md) 交易时钟|R60 的年度回撤池，加双日换手与基准窗口，--built 可复用本地研究输出。|
|[R73](R73-v2.md) 个股弹性|R64 年度池与既有 R57 状态。先生成滚动结果，其共同日报价供 R76–77 使用。|
|[R74](R74-v2.md) 财务与资金|R60 年度池与点时年报，--built 只跳过生成研究特征，固定效应按预案迭代至上限仍未收敛。|
|[R75](R75-v2.md) 规模组|独立组收益，沿用 R57 日历与 R73 折期函数。--built 复用各档已有报价。|
|[R76](R76-v2.md) 排序与 [R77](R77-v1.md) 配额|输入既有 R73 的 scored.parquet，R77 另用 R76 的共同日。R71 的循环抽样函数被沿用。|
|[R78](R78-v1.md) 数学界|仅用 R77 日表的两个三日报价、日期序号及原日历。[证书](R78-certificate.md)按整数复核平方界，读取原 R78 数值供比较。|

在已完成的本机环境从根目录按依赖复算。每个脚本会重新写出自己对应的结果；不需要复算时直接阅读 JSON。线程限制使用 threadpoolctl，固定效应另用 SciPy 稀疏矩阵。不得从预览版或核算上界中提取交易动作。

```powershell
python research/r70_asymmetry.py
python research/r71_margin.py
python research/r72_inventory.py
python research/r73_transfer.py
python research/r74_flexibility.py
python research/r75_size.py
python research/r76_rank.py
python research/r77_quota.py
python research/r78_bound.py
python research/r78_certificate.py
```

仅重建专题报告与手造算例测试时使用以下命令。图表和 HTML 由已提交的文本与数值直接生成，离线版的外部参考、卡片与 JSON 链接需要联网或仓库访问权。

```powershell
python research/plot_mechanisms.py
python research/build_mechanism_report.py
python -m pytest -q research
```
