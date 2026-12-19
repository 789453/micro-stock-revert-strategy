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
