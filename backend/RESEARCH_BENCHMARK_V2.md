# Research Benchmark v2

## Purpose

Version 2 adds deterministic scoring for fact correctness and source/configuration
attribution. It is additive: the existing live Tavily + Ollama benchmark remains
unchanged.

## Dataset validation

The frozen fixture is
`tests/fixtures/research_benchmark_v2.json`.

- **Lenovo LOQ 15IRX9 / 83DV00FXUS:** Lenovo PSREF identifies the exact part
  number and configuration. The TechRadar review is classified as family-level
  context because it discusses multiple GPU variants without proving this exact
  part number. It must not establish exact-SKU facts.
- **Acer Nitro V 16 / ANV16-41-R5J0:** Acer's product page identifies the exact
  part number; RTINGS explicitly identifies its tested unit as ANV16-41-R5J0.
  This is the strongest exact-configuration official + independent pair.
- **Dell G16 7630 / GN763089XGY001OMNZ:** Dell's order-code page establishes the
  scored configuration. The Notebookcheck review is retained as family-level
  context because the exact Dell order code is not established by that review.
  Battery capacity is deliberately not scored because the selected Dell order
  page does not establish it.

Prices are excluded from frozen ground truth. Live price freshness belongs in a
separate time-sensitive retrieval test.

## Exact-SKU isolation in the live laptop pipeline

The laptop evidence pipeline now assigns every extracted page one of three scopes:

- **exact:** the page contains the canonical SKU identifier extracted from an
  official manufacturer page for that candidate;
- **family:** the page has usable candidate-family context but does not contain
  that canonical SKU;
- **unverified:** no unique SKU could be established from official evidence, or
  the official page yielded conflicting SKU identifiers.

Only exact-scope official, independent-review, and retailer observations can
satisfy the laptop quality gate. Family-level observations are retained and
passed to synthesis as context, but the synthesis instructions prohibit using
them to establish exact-SKU specifications or prices. If an official page does
not yield a concrete SKU identifier, the pipeline fails closed rather than
assuming that a family name is an exact configuration.

The SKU heuristic intentionally rejects whitespace-separated family names and
common CPU/GPU model identifiers. This is a conservative first implementation;
additional manufacturer-specific part-number formats should be added only with
tests and verified examples.

## Scoring

Run the scorer with the frozen benchmark object and a list of observations.
Each observation must include:

- `candidate_key`
- `model_number`
- `field`
- `value`
- `source_url`
- `source_role`

Metrics are separated:

- **Accuracy:** correct / (correct + wrong)
- **Coverage:** (correct + wrong) / applicable expected facts
- **Unknown rate:** unknown / applicable expected facts
- **Attribution accuracy:** facts with exact candidate identity, exact source URL,
  matching source role, supported field, and exact-configuration source scope /
  facts with attempted attribution
- **Unsupported claim count:** observations failing any attribution requirement

A fact can be factually correct but attribution-invalid. The two scores must not
be conflated.

## Run tests

From `backend`:

```powershell
python -m pytest tests/test_research_benchmark.py tests/test_research_benchmark_v2.py -q
```

The v2 scorer is deterministic and does not call Tavily, Ollama, or cloud AI.
The fixture is a small regression dataset, not proof of broad research quality.
Expand it with additional devices and research domains before making general
research-readiness claims.
