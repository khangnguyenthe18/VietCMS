# ViHSD test split, 6680 comments

Checkpoint: `{"labels": ["toxicity", "hate"], "thresholds": [0.75, 0.824999988079071], "max_length": 128}`

## rules_only

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| CLEAN | 0.889 | 0.952 | 0.919 | 5548 |
| OFFENSIVE | 0.284 | 0.378 | 0.325 | 444 |
| HATE | 0.517 | 0.113 | 0.186 | 688 |
| VIOLATION (OFFENSIVE or HATE) | 0.639 | 0.419 | 0.506 | 1132 |

Macro F1 over three classes: **0.477** (95% interval 0.458 to 0.494), accuracy 0.827.
CLEAN comments not allowed: 6.7% (267 rejected, 106 sent to review, of 5548).

| true \ predicted | CLEAN | OFFENSIVE | HATE |
|---|---|---|---|
| **CLEAN** | 5280 | 222 | 46 |
| **OFFENSIVE** | 249 | 168 | 27 |
| **HATE** | 409 | 201 | 78 |

## model_only

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| CLEAN | 0.935 | 0.942 | 0.939 | 5548 |
| OFFENSIVE | 0.344 | 0.430 | 0.382 | 444 |
| HATE | 0.671 | 0.522 | 0.587 | 688 |
| VIOLATION (OFFENSIVE or HATE) | 0.706 | 0.680 | 0.693 | 1132 |

Macro F1 over three classes: **0.636** (95% interval 0.617 to 0.653), accuracy 0.865.
CLEAN comments not allowed: 5.8% (103 rejected, 218 sent to review, of 5548).

| true \ predicted | CLEAN | OFFENSIVE | HATE |
|---|---|---|---|
| **CLEAN** | 5227 | 218 | 103 |
| **OFFENSIVE** | 180 | 191 | 73 |
| **HATE** | 182 | 147 | 359 |

## rules_then_model

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| CLEAN | 0.944 | 0.910 | 0.927 | 5548 |
| OFFENSIVE | 0.273 | 0.556 | 0.366 | 444 |
| HATE | 0.578 | 0.360 | 0.444 | 688 |
| VIOLATION (OFFENSIVE or HATE) | 0.625 | 0.737 | 0.676 | 1132 |

Macro F1 over three classes: **0.579** (95% interval 0.562 to 0.597), accuracy 0.830.
CLEAN comments not allowed: 10.9% (345 rejected, 261 sent to review, of 5548).

| true \ predicted | CLEAN | OFFENSIVE | HATE |
|---|---|---|---|
| **CLEAN** | 5047 | 377 | 124 |
| **OFFENSIVE** | 140 | 247 | 57 |
| **HATE** | 158 | 282 | 248 |

## worker

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| CLEAN | 0.936 | 0.936 | 0.936 | 5548 |
| OFFENSIVE | 0.337 | 0.403 | 0.367 | 444 |
| HATE | 0.621 | 0.545 | 0.580 | 688 |
| VIOLATION (OFFENSIVE or HATE) | 0.686 | 0.688 | 0.687 | 1132 |

Macro F1 over three classes: **0.628** (95% interval 0.610 to 0.646), accuracy 0.860.
CLEAN comments not allowed: 8.4% (166 rejected, 298 sent to review, of 5548).

| true \ predicted | CLEAN | OFFENSIVE | HATE |
|---|---|---|---|
| **CLEAN** | 5192 | 217 | 139 |
| **OFFENSIVE** | 175 | 179 | 90 |
| **HATE** | 178 | 135 | 375 |

## Rule triggers that hit the most CLEAN comments

| Trigger | CLEAN comments | OFFENSIVE or HATE comments |
|---|---|---|
| `rule_based_pii:pii` | 64 | 7 |
| `vl` | 62 | 33 |
| `cc` | 23 | 32 |
| `đéo` | 22 | 52 |
| `three_layer_pipeline:pii` | 21 | 0 |
| `ngu` | 15 | 58 |
| `vcl` | 13 | 14 |
| `dai` | 7 | 7 |
| `mấy con` | 7 | 5 |
| `giết` | 6 | 6 |
| `lon` | 5 | 10 |
| `đụ` | 5 | 2 |
| `chém` | 5 | 2 |
| `deo` | 5 | 2 |
| `vkl` | 5 | 5 |
| `dell` | 4 | 6 |
| `đm` | 4 | 25 |
| `beat` | 4 | 0 |
| `dâm` | 4 | 5 |
| `đái` | 3 | 4 |
| `đăng ký kênh` | 3 | 0 |
| `bede` | 3 | 0 |
| `dm` | 3 | 16 |
| `buoi` | 3 | 0 |
| `lạc hậu` | 3 | 0 |
