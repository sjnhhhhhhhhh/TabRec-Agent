# TableRAG ??????????

> ???schema-first ?????501 ?????4911 ? chunk??
> ?? 3 ?????????????????????????? benchmark ???

## ????

- Recall@1?0.667
- Recall@3?0.667
- Recall@5?1.000
- MRR?0.750

## ????

### ?? 0

- Query?哪个子目的综合单价最高？
- Gold workbook?生产制造 表格 (594).xlsx
- Gold rank?1

| Rank | Workbook | Score | Sheet | Row range |
|---:|---|---:|---|---|
| 1 | 生产制造 表格 (594).xlsx | 0.706081 | Sheet79 | 5-24 |
| 2 | 建筑工程清单报价表（全套自动计算）1.xlsx | 0.562176 | 报价总说明  | 39-64, 13-44 |
| 3 | 工程项目单价构成分析表.xlsx | 0.093377 | 工程项目单价构成分析表 | 57-88, 109-140, 83-114 |

### ?? 1

- Query?序号为5的项目，人工费和材料费的总和是多少？
- Gold workbook?生产制造 表格 (594).xlsx
- Gold rank?1

| Rank | Workbook | Score | Sheet | Row range |
|---:|---|---:|---|---|
| 1 | 生产制造 表格 (594).xlsx | 0.964104 | Sheet79 | 5-24 |
| 2 | 1216 (2).xlsx | 0.951900 | Sheet1 | 56-80, 4-35, 30-61 |
| 3 | 1706967909341.xlsx | 0.927861 | Sheet0 | 5-18 |

### ?? 2

- Query?请问序号为4的项目编码是什么？
- Gold workbook?生产制造 表格 (594).xlsx
- Gold rank?Top-3 ???

| Rank | Workbook | Score | Sheet | Row range |
|---:|---|---:|---|---|
| 1 | 分部分项 清单.xlsx | 0.834039 | Sheet1 | 2-33, 28-54 |
| 2 | 3ListofStandards.xlsx | 0.799441 | Bid List 3 | 4-35, 56-67, 30-61 |
| 3 | 1216 (2).xlsx | 0.779772 | Sheet1 | 56-80, 30-61, 4-35 |
