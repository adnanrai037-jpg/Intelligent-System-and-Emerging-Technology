# ML results (held-out patients)

Chosen model: **Gradient Boosting**

| Model | Accuracy | Macro-F1 | Crit. precision | Crit. recall | Crit. F1 | Episode sens. | False alerts / patient-day |
|---|---|---|---|---|---|---|---|
| Rule baseline (NEWS2-style) | 0.902 | 0.731 | 0.702 | 0.886 | 0.783 | 1.000 | 1.38 |
| Logistic Regression | 0.857 | 0.550 | 0.437 | 0.819 | 0.570 | 0.843 | 1.96 |
| Random Forest | 0.965 | 0.857 | 0.803 | 0.938 | 0.865 | 0.986 | 0.35 |
| Gradient Boosting | 0.969 | 0.874 | 0.841 | 0.935 | 0.885 | 0.986 | 0.34 |
| Isolation Forest (unsupervised) | 0.916 | 0.615 | 0.502 | 0.554 | 0.527 | 0.814 | 1.08 |
