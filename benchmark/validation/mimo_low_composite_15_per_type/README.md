# MiMoTable Low-Composite Validation Set

This validation set is intended for early TabRec Agent experiments where we want fewer compound tasks.

Selection rules:

- Exclude any sample whose `meta_operation_list` contains `Edit`.
- Keep exact low-composite operation combinations only:
  - Lookup: `Lookup`
  - Calculate: `Lookup + Calculate`
  - Compare: `Lookup + Compare`
  - Reasoning: `Reasoning`
  - Visualize: `Lookup + Visualize` or `Visualize`
- Prefer simpler table difficulty, then lower question difficulty.
- Select 15 samples per category.

Note: Visualize samples are still chart-generation tasks; this split only removes extra Calculate/Compare/Reasoning requirements from visualization examples where possible.
