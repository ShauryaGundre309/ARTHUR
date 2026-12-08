# Laptop research extraction benchmark

Run from the `backend` directory with the virtual environment active:

```powershell
python run_research_benchmark.py
```

The benchmark uses Tavily to retrieve six fixed reference pages and local Ollama
to extract evidence. It does not call the OpenAI cloud provider. Tavily results
retain up to 60,000 characters per page; failed or unusually short pages are
retried through Tavily Search raw-content mode, and the fallback is accepted only
when it returns the exact requested URL. The same extraction and deterministic source-grounding code is
used by AI/ML laptop research missions.

## Reference systems

- Lenovo LOQ 15 Gen 9 / LOQ 15IRX9 (83DV00FXUS)
- Acer Nitro V 16 (ANV16-41 family)
- Dell G16 7630

The runner records each page's URL and source role. A model response cannot
assign its own source role, invent a URL, or borrow a model identifier from
another page. Each candidate-to-page mapping in this fixed benchmark is
predefined; mission research instead obtains those associations from the
role-separated search tool.

## Extraction rules

- Every source page is processed independently. Long pages are split into
  overlapping, paragraph-aware chunks (6,500 characters by default), so late-page
  specifications are not discarded just because they occur after the first 12,000
  characters.
- The LLM sees one chunk at a time. Each proposed value must be supported by the
  exact chunk that produced it, while the model identifier is validated against
  the complete page. Duplicate observations from overlapping chunks are removed.
- Official specifications and independent reviews may establish hardware
  fields. Retailer pages may establish price only.
- CPU/GPU identifiers and each claimed value must be present in the same
  extracted source page.
- Null-like strings such as `"null"`, `"unknown"`, and `"N/A"` are not
  observations.
- A display is complete only when both resolution and refresh rate are
  supported. A resolution without refresh rate remains partial/unknown.
- Missing data remains unknown. The extractor does not fill it from model
  memory or another candidate's page.

## Scoring

For each of eight fields per laptop, the report marks a result as:

- `correct`: the complete extracted value matches the frozen reference.
- `wrong`: the extracted value conflicts with the reference, or invents a
  value where the reference deliberately says unknown.
- `unknown`: a known reference field was not extracted completely.
- `not_applicable`: the field is intentionally not scored (price in this
  static benchmark).

The report also records retrieval method, fallback attempts, original page length,
chunk count, and per-source extraction diagnostics. These diagnostics distinguish
provider retrieval failures from model extraction failures.

The report gives:
- **accuracy** = correct / (correct + wrong), excluding unknowns;
- **coverage** = (correct + wrong) / applicable benchmark fields;
- **unknown rate** = unknown / applicable benchmark fields.

Partial display extractions are reported separately and count as unknown rather
than wrong. Price is deliberately not scored because retailer prices change.
This is a small regression benchmark, not proof of general research quality or
source authority. Review and manufacturer pages may cover different
configurations; live laptop missions therefore require matching CPU, GPU, and
at least one additional field across the official and independent sources
before a recommendation can pass the quality gate.
