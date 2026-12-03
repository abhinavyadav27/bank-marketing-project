# Bank Marketing Data Drift Report

Generated: 2026-12-03T16:29:28.845500

Drifted features: 3

| feature   |   ks_statistic |   p_value | drift_detected   |
|:----------|---------------:|----------:|:-----------------|
| age       |         0.2945 |  0.345544 | False            |
| balance   |         0.6761 |  0.000134 | True             |
| day       |         0.5147 |  0.009717 | True             |
| duration  |         0.5475 |  0.004658 | True             |
| campaign  |         0.3354 |  0.209976 | False            |
| pdays     |         0.1668 |  0.930146 | False            |
| previous  |         0.1009 |  0.999849 | False            |