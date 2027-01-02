# Weight Management Coexistence Review Checklist

Follow this checklist for PRs adding or updating unified weight backend branches
during legacy/unified coexistence (RFC #9874 section 9.5):

- Describe which legacy branches can be removed after migration.
- Keep original legacy statements intact inside the legacy branch.
- Preserve existing behavior tests and add tests covering unified behavior.
- Model code reads the selector only through
  `weight_management.components.using_unified_weights()` or the structure-construction
  context query, without direct `od_config.weight_backend` access.
- Register each function that calls a backend selector or construction context
  query in `SELECTOR_CALL_LIMITS` in
  `tests/diffusion/weight_management/coexistence/registry.py`. Map
  `path::qualified_name` to the number of calls in that function.
- Do not add entries to the frozen allowlists in `registry.py`.
