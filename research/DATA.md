# A 股研究字段与读取入口

DataEver 根目录为 D:/Trading/data_ever_26_3_14/data。用只读连接或直接只读 Parquet，按实验卡取用指定字段。沿用[用户原则 P0](PRINCIPLES.md#p0-行情与数据默认正确禁止检验和预处理)。卡片应写明形成日期、标签成熟日、执行日、输入字段及取得时点。

| 用途 | 直接输入 | 经济与时间口径 |
|---|---|---|
| 长日频形成和价格路径 | silver/stock_daily.parquet、silver/stock_daily_basic.parquet；按 ts_code、trade_date 使用 open、high、low、close、pre_close、amount、circ_mv、turnover_rate 等卡中字段 | 当日收盘后形成；次开前跳空、次开后路径和收盘间收益分别定义。市值按卡片指定的前一可用时点排序 |
| 研究会话与市场状态 | [现有日期集](../archive/a-share/research/history/2026-12-09/research/r28_calendar.json)、silver/index_daily_selected.parquet | 三日窗口用指定交易会话。时期边界与保留期见[计划](../PLAN.md) |
| 资金与消息 | silver/stock_moneyflow.parquet；短库 stock.moneyflow、stock.fina_indicator，及卡中明确的披露文本 | 成交单分类仅作代理；形成以当时可知时点为准，区分业绩所属期、发布日期和可行动日 |
| 行业与股票状态 | silver/stock_sw_member.parquet、silver/stock_basic_snapshot.parquet、短库 stock.sw_member | 快照只用于其对应时点；其行业归属不能倒推十年前。交易板块和规模组另作对照。无法估计的归因明确标记 |
| 后置执行 | silver/stock_stk_limit.parquet、silver/stock_suspend_d.parquet；research_2024_2026 下的 research_stock_daily_features_2024_2026.duckdb、research_multifreq_2024_2026.duckdb | stock.price_limit、stock.suspend 及 minute.bars_5m 按各自时钟使用。价格路径、成交代理、实际模拟账本分别陈述 |

字段单位沿用输入。具体版本的字段选择与结果资格由对应实验卡说明。

## 本批日频扩展

- R57–R69 的日线另用 vol，daily_basic 另用 pe_ttm、pb、ps_ttm、turnover_rate。moneyflow 取 buy_sm_amount、sell_sm_amount。单位抵消与历史窗口按各卡。
- R64 从既有 silver/stock_fina_indicator.parquet 直接用 ts_code、ann_date、end_date、ocf_to_debt、debt_to_assets。年末先按当时可见的最近年度，再按其已披露版本取值，日期严格早于 T−3。
- 原始文件只读。本地 scratch/rNN 为该轮研究产生的年度公式结果、名单或日聚合。复算依赖见 [REPRODUCE](REPRODUCE.md)。

## R70–R78 日频专题

- R70、R72、R75 沿用上述行情和交易板块、既有会话及日频研究结果。R71 直接按 ts_code、trade_date 使用同一 silver 下 stock_margin_detail.parquet 的 rzye、rzmre、rzche，研究时钟滞后一交易日收盘。
- R74 使用 stock_fina_indicator.parquet 的 netdebt 和 roe_dt，披露版本时钟同 R64。R73、R76–78 只依赖前序研究输出，具体输入见各卡及[复算说明](REPRODUCE.md)。
