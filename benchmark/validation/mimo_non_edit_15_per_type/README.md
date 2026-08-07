# MiMoTable Non-Edit Validation Set

This validation set was sampled from `benchmark/data`.

## Selection Rules

- Exclude any sample whose `meta_operation_list` contains `Edit`.
- Use disjoint categories to avoid duplicate samples.
- Category priority: `Visualize > Reasoning > Compare > Calculate > Lookup`.
- Select `15` samples per category with fixed seed `20260719`.
- For non-Visualize categories, sample 8 Chinese and 7 English examples when possible.
- `Visualize` examples come from the Chinese split because the English split in this local data does not contain `Visualize` tasks.

## Files

- `all.jsonl`: all selected validation samples.
- `by_type/lookup.jsonl`
- `by_type/calculate.jsonl`
- `by_type/compare.jsonl`
- `by_type/reasoning.jsonl`
- `by_type/visualize.jsonl`
- `summary.json`: machine-readable summary.

## Counts

| Category | Count | Language Split |
|---|---:|---|
| `Visualize` | 15 | chinese: 15 |
| `Reasoning` | 15 | english: 7, chinese: 8 |
| `Compare` | 15 | chinese: 8, english: 7 |
| `Calculate` | 15 | english: 7, chinese: 8 |
| `Lookup` | 15 | english: 7, chinese: 8 |


Total selected: `75`.

## Notes

This is a small development validation set, not a final benchmark. It is enough for smoke testing retrieval, MainAgent routing, and subagent output format. For a final report, consider expanding to 30-50 samples per category or evaluating on the full non-Edit subset.
