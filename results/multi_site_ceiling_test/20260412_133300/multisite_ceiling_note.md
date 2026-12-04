# Multi-Site Ceiling Test

- Reference Direction 3 bundle: results/direction3_linear_ceiling/20260412_093331
- Model config: gemma3_4b_it
- Seeds: 42, 123, 777
- Canonical single-window baseline: 0.567
- Whole-residual ceiling: 0.767
- Stop-loss threshold: 0.617

## Aggregate Table

| Intervention | Layers | Tokens | Flip rate | vs single-window |
| --- | --- | --- | --- | --- |
| L23 window | L23 | answer_onset->end | 0.567 | 0.000 |
| L23+L24 | L23+L24 | answer_onset->end | 0.759 | 0.193 |
| L22-L24 | L22+L23+L24 | answer_onset->end | 0.763 | 0.196 |
| onset only | L23 | {0} | 0.000 | -0.567 |
| onset-1,onset | L23 | {-1,0} | 0.000 | -0.567 |
| onset,onset+1 | L23 | {0,+1} | 0.022 | -0.544 |
| whole residual | L23 | answer_onset->end | 0.767 | 0.200 |

## Token Neighborhood

- The token-axis test uses explicit offsets around `answer_start` under the Gemma chat template, not the older onset-to-end window shorthand.
- Example decoded neighborhood: [{'token_index': 86, 'token_text': ' C'}, {'token_index': 87, 'token_text': '\n'}, {'token_index': 88, 'token_text': 'Output'}, {'token_index': 89, 'token_text': ':'}, {'token_index': 90, 'token_text': '<end_of_turn>'}, {'token_index': 91, 'token_text': '\n'}, {'token_index': 92, 'token_text': '<start_of_turn>'}, {'token_index': 93, 'token_text': 'model'}, {'token_index': 94, 'token_text': '\n'}]

## Interpretation Gate

- Best cross-layer pooled flip: 0.763
- Best cross-token pooled flip: 0.022
- Stop-loss triggered: False

- Aggregate plot: results/multi_site_ceiling_test/20260412_133300/aggregate/aggregate_multisite_ceiling.png
- Aggregate CSV: results/multi_site_ceiling_test/20260412_133300/aggregate/aggregate_condition_rows.csv
