# Laptop research extraction benchmark

Run from the `backend` directory with the virtual environment active:

```powershell
python run_research_benchmark.py
```

The runner extracts source pages using the configured Tavily key, asks local Ollama
to extract structured observations, validates each observation against its actual
source text, and prints a field-by-field score for three fixed reference systems:

- Lenovo LOQ 15IRX9 (83DV01BHIN)
- Acer Nitro V16 (ANV16-41 platform)
- Dell G16 7630

For each of eight fields per laptop, the report marks the result as:

- `correct`: extracted value matches the frozen reference value.
- `wrong`: extracted value conflicts with the reference, or invents a value
  where the reference deliberately says unknown.
- `unknown`: the extractor did not provide a value for a known reference field.

The report gives:
- **accuracy** = correct / (correct + wrong), excluding unknowns;
- **coverage** = (correct + wrong) / all benchmark fields;
- **unknown rate** = unknown / all benchmark fields.

Price is deliberately expected to be unknown in this static benchmark because
retailer prices change. This is a small regression benchmark, not proof of
general research quality or source authority. The source URLs are included in
the output so benchmark failures can be investigated.
