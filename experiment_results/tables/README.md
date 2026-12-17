# Generated paper tables

Regenerate with `python 11_generate_tables.py`. Requires NumPy, pandas and SciPy, but no GPU.

Use `\usepackage{booktabs}` in the paper preamble, then e.g. `\input{experiment_results/tables/behavioural_classification.tex}`. Each file includes a table float, caption, label, and note. `representational_category_costs.tex`, `representational_fie_by_layer.tex`, `mooney_amplification.tex`, `scrambled_fie_by_layer.tex` and `scrambled_behaviour.tex` span both columns (`table*`) and report category costs, FIEs, Mooney amplification and the scrambled control with 95% confidence intervals. Other tables are single-column. Copy the `.tex` files into your paper project as needed.

CSV companions retain unrounded values, including Welch t, df, and p for FIE. `provenance.json` records sources and image splits. Separation and FIE are recomputed; decoding is imported from the saved CV CSV, whose dataset provenance must be checked when substituting a different activation file. The generator does not rerun probes.
