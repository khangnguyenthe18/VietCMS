# ViHSD dev split, 2672 comments

Checkpoint: `{"labels": ["toxicity", "hate"], "thresholds": [0.75, 0.824999988079071], "max_length": 128}`

## rules_only

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| CLEAN | 0.890 | 0.950 | 0.919 | 2190 |
| OFFENSIVE | 0.337 | 0.429 | 0.378 | 212 |
| HATE | 0.576 | 0.141 | 0.226 | 270 |
| VIOLATION (OFFENSIVE or HATE) | 0.673 | 0.469 | 0.553 | 482 |

Macro F1 over three classes: **0.508** (95% interval 0.480 to 0.536), accuracy 0.827.
CLEAN comments not allowed: 6.5% (112 rejected, 30 sent to review, of 2190).

| true \ predicted | CLEAN | OFFENSIVE | HATE |
|---|---|---|---|
| **CLEAN** | 2080 | 92 | 18 |
| **OFFENSIVE** | 111 | 91 | 10 |
| **HATE** | 145 | 87 | 38 |

## model_only

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| CLEAN | 0.937 | 0.947 | 0.942 | 2190 |
| OFFENSIVE | 0.477 | 0.528 | 0.501 | 212 |
| HATE | 0.682 | 0.563 | 0.617 | 270 |
| VIOLATION (OFFENSIVE or HATE) | 0.749 | 0.712 | 0.730 | 482 |

Macro F1 over three classes: **0.687** (95% interval 0.657 to 0.714), accuracy 0.875.
CLEAN comments not allowed: 5.3% (43 rejected, 72 sent to review, of 2190).

| true \ predicted | CLEAN | OFFENSIVE | HATE |
|---|---|---|---|
| **CLEAN** | 2075 | 72 | 43 |
| **OFFENSIVE** | 72 | 112 | 28 |
| **HATE** | 67 | 51 | 152 |

## rules_then_model

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| CLEAN | 0.950 | 0.914 | 0.932 | 2190 |
| OFFENSIVE | 0.355 | 0.651 | 0.459 | 212 |
| HATE | 0.594 | 0.385 | 0.467 | 270 |
| VIOLATION (OFFENSIVE or HATE) | 0.667 | 0.780 | 0.719 | 482 |

Macro F1 over three classes: **0.619** (95% interval 0.591 to 0.648), accuracy 0.840.
CLEAN comments not allowed: 10.0% (141 rejected, 79 sent to review, of 2190).

| true \ predicted | CLEAN | OFFENSIVE | HATE |
|---|---|---|---|
| **CLEAN** | 2002 | 141 | 47 |
| **OFFENSIVE** | 50 | 138 | 24 |
| **HATE** | 56 | 110 | 104 |

## worker

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| CLEAN | 0.939 | 0.939 | 0.939 | 2190 |
| OFFENSIVE | 0.463 | 0.505 | 0.483 | 212 |
| HATE | 0.620 | 0.574 | 0.596 | 270 |
| VIOLATION (OFFENSIVE or HATE) | 0.723 | 0.722 | 0.723 | 482 |

Macro F1 over three classes: **0.673** (95% interval 0.644 to 0.700), accuracy 0.868.
CLEAN comments not allowed: 7.6% (73 rejected, 93 sent to review, of 2190).

| true \ predicted | CLEAN | OFFENSIVE | HATE |
|---|---|---|---|
| **CLEAN** | 2057 | 74 | 59 |
| **OFFENSIVE** | 69 | 107 | 36 |
| **HATE** | 65 | 50 | 155 |

## Rule triggers that hit the most CLEAN comments

| Trigger | CLEAN comments | OFFENSIVE or HATE comments |
|---|---|---|
| `vl` | 25 | 12 |
| `rule_based_pii:pii` | 18 | 2 |
| `đéo` | 12 | 20 |
| `cc` | 11 | 10 |
| `three_layer_pipeline:pii` | 10 | 0 |
| `đm` | 5 | 15 |
| `vcl` | 5 | 6 |
| `dm` | 4 | 8 |
| `coi chừng` | 4 | 2 |
| `ngu` | 3 | 31 |
| `dai` | 3 | 0 |
| `mẹ nó` | 2 | 3 |
| `lon` | 2 | 9 |
| `beat` | 2 | 0 |
| `đái` | 2 | 1 |
| `mấy con` | 2 | 0 |
| `chém` | 2 | 0 |
| `cởi áo` | 2 | 0 |
| `địt` | 1 | 4 |
| `lồn` | 1 | 22 |
| `đánh chết` | 1 | 1 |
| `chết đi` | 1 | 1 |
| `bê đê` | 1 | 2 |
| `dam` | 1 | 0 |
| `chết mẹ` | 1 | 3 |
