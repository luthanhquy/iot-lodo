## Table 1: datasets

| Net | Flows | Attack share | Kept benign | Kept attack | Dupl. removed |
|---|---|---|---|---|---|
| UNSW | 2,390,275 | 3.98% | 37,092 | 41,368 | 196,370 |
| ToN | 16,940,496 | 63.99% | 24,479 | 371,206 | 892,395 |
| BoT | 37,763,497 | 99.64% | 20,902 | 25,948 | 630,360 |
| CIC | 18,893,708 | 11.95% | 117,650 | 306,591 | 733,358 |

## Table 2: in-domain (5-fold) vs LODO (natural share, source norm); mean ± std over seeds

| Held-out | XGB in-domain | XGB LODO AUROC | XGB LODO AP | GMLP in-domain | GMLP LODO AUROC | GMLP LODO AP |
|---|---|---|---|---|---|---|
| UNSW | 0.997 ± 0.000 | 0.384 ± 0.053 | 0.531 ± 0.024 | 0.996 ± 0.000 | 0.342 ± 0.005 | 0.553 ± 0.007 |
| ToN | 0.995 ± 0.000 | 0.644 ± 0.011 | 0.962 ± 0.001 | 0.988 ± 0.000 | 0.642 ± 0.019 | 0.962 ± 0.004 |
| BoT | 1.000 ± 0.000 | 0.459 ± 0.035 | 0.550 ± 0.020 | 0.999 ± 0.000 | 0.552 ± 0.101 | 0.581 ± 0.073 |
| CIC | 0.924 ± 0.000 | 0.236 ± 0.012 | 0.609 ± 0.003 | 0.911 ± 0.000 | 0.680 ± 0.019 | 0.833 ± 0.024 |
| Mean | 0.979 ± 0.000 | 0.431 ± 0.020 | 0.663 ± 0.010 | 0.973 ± 0.000 | 0.554 ± 0.024 | 0.732 ± 0.020 |

## Table 3: LODO AUROC by attack share (mean over 4 nets; ± std over 3 seeds)

| Norm | Model | 10% | 50% | 90% | natural | range | Friedman p (10/50/90) | Wilcoxon p (10 vs 90) |
|---|---|---|---|---|---|---|---|---|
| source | XGBoost | 0.430 ± 0.016 | 0.431 ± 0.020 | 0.431 ± 0.021 | 0.431 ± 0.020 | 0.001 | 0.78 | 0.73 |
| dn_all | XGBoost | 0.448 ± 0.020 | 0.403 ± 0.036 | 0.470 ± 0.003 | 0.477 ± 0.009 | 0.074 | 0.56 | 0.38 |
| dn_robust | XGBoost | 0.379 ± 0.024 | 0.602 ± 0.009 | 0.765 ± 0.032 | 0.644 ± 0.012 | 0.386 | 0.00024 | 0.0015 |
| dn_benign | XGBoost | 0.494 ± 0.079 | 0.493 ± 0.076 | 0.492 ± 0.075 | 0.493 ± 0.076 | 0.002 | 0.78 | 0.73 |
| source | Gated MLP (both) | 0.555 ± 0.023 | 0.554 ± 0.024 | 0.555 ± 0.024 | 0.554 ± 0.024 | 0.001 | 0.78 | 0.91 |
| dn_all | Gated MLP (both) | 0.487 ± 0.021 | 0.622 ± 0.021 | 0.640 ± 0.007 | 0.647 ± 0.011 | 0.159 | 0.046 | 0.034 |
| dn_robust | Gated MLP (both) | 0.441 ± 0.017 | 0.648 ± 0.021 | 0.739 ± 0.003 | 0.671 ± 0.016 | 0.298 | 3.3e-05 | 0.00049 |
| dn_benign | Gated MLP (both) | 0.551 ± 0.028 | 0.551 ± 0.026 | 0.550 ± 0.026 | 0.551 ± 0.027 | 0.001 | 0.56 | 0.68 |
| source | MLP + AdaBN | 0.503 ± 0.035 | 0.480 ± 0.068 | 0.465 ± 0.069 | 0.468 ± 0.059 | 0.038 | 0.17 | 0.23 |

## Table 3b: LODO average precision (PR-AUC) by share; chance level = attack share

| Norm | Model | 10% (chance .10) | 50% (chance .50) | 90% (chance .90) | natural |
|---|---|---|---|---|---|
| source | XGBoost | 0.103 ± 0.002 | 0.480 ± 0.010 | 0.881 ± 0.006 | 0.663 ± 0.010 |
| dn_all | XGBoost | 0.137 ± 0.019 | 0.438 ± 0.026 | 0.878 ± 0.001 | 0.694 ± 0.005 |
| dn_robust | XGBoost | 0.106 ± 0.031 | 0.658 ± 0.026 | 0.969 ± 0.004 | 0.819 ± 0.016 |
| dn_benign | XGBoost | 0.115 ± 0.030 | 0.498 ± 0.058 | 0.887 ± 0.021 | 0.704 ± 0.053 |
| source | Gated MLP (both) | 0.149 ± 0.012 | 0.568 ± 0.023 | 0.912 ± 0.009 | 0.732 ± 0.020 |
| dn_all | Gated MLP (both) | 0.143 ± 0.011 | 0.630 ± 0.025 | 0.929 ± 0.005 | 0.804 ± 0.015 |
| dn_robust | Gated MLP (both) | 0.110 ± 0.019 | 0.636 ± 0.010 | 0.945 ± 0.003 | 0.826 ± 0.029 |
| dn_benign | Gated MLP (both) | 0.159 ± 0.049 | 0.569 ± 0.051 | 0.908 ± 0.013 | 0.740 ± 0.037 |
| source | MLP + AdaBN | 0.160 ± 0.048 | 0.509 ± 0.047 | 0.883 ± 0.017 | 0.684 ± 0.030 |

## Table 4: all models at 50% share, AUROC (AP); mean ± std over seeds

| Model | source | dn_all | dn_benign |
|---|---|---|---|
| Logistic regression | 0.422 ± 0.001 (0.449) | 0.476 ± 0.001 (0.499) | 0.497 ± 0.013 (0.552) |
| Random forest | 0.558 ± 0.006 (0.543) | 0.446 ± 0.015 (0.484) | 0.480 ± 0.027 (0.463) |
| XGBoost | 0.431 ± 0.020 (0.480) | 0.403 ± 0.036 (0.438) | 0.493 ± 0.076 (0.498) |
| MLP | 0.512 ± 0.027 (0.531) | 0.507 ± 0.056 (0.554) | 0.446 ± 0.044 (0.474) |
| MLP + gate | 0.506 ± 0.000 (0.518) | 0.496 ± 0.057 (0.543) | 0.420 ± 0.042 (0.470) |
| MLP + feat. dropout | 0.558 ± 0.011 (0.564) | 0.618 ± 0.020 (0.631) | 0.558 ± 0.040 (0.576) |
| Gated MLP (both) | 0.554 ± 0.024 (0.568) | 0.622 ± 0.021 (0.630) | 0.551 ± 0.026 (0.569) |
| MLP + AdaBN | 0.480 ± 0.068 (0.509) | – | – |

## Operator view

- XGBoost FPR at source threshold, natural share: dn_all 0.543, dn_benign 0.198, dn_robust 0.654, source 0.419
- Gated MLP (both) FPR at source threshold, natural share: dn_all 0.618, dn_benign 0.338, dn_robust 0.529, source 0.654
- max recall@1%FPR at 50% share over all model/norm: 0.167 (('xgb', 'dn_robust'))
- gated MLP source on CIC: 0.680 ± 0.019
- gated MLP dn_benign on CIC: 0.704 ± 0.045
- gated MLP source on UNSW: 0.342 ± 0.005
- gated MLP dn_benign on UNSW: 0.234 ± 0.086

## Per-family recall (gated MLP, dn_all, natural share; mean over seeds)

- UNSW: Worms 0.90, Exploits 0.83, DoS 0.69, Reconnaissance 0.55, Analysis 0.55, Fuzzers 0.45, Shellcode 0.37, Generic 0.35, Backdoor 0.32
- ToN: password 0.96, ddos 0.92, injection 0.83, backdoor 0.74, ransomware 0.71, scanning 0.64, xss 0.49, mitm 0.33, dos 0.11
- BoT: DDoS 0.97, DoS 0.96, Theft 0.83, Reconnaissance 0.73
- CIC: DoS attacks-GoldenEye 1.00, DoS attacks-Hulk 1.00, SQL Injection 1.00, Brute Force -Web 0.99, Brute Force -XSS 0.99, DDOS attack-HOIC 0.99, DoS attacks-Slowloris 0.99, SSH-Bruteforce 0.99, FTP-BruteForce 0.67, DDoS attacks-LOIC-HTTP 0.61, DDOS attack-LOIC-UDP 0.55, Bot 0.55, DoS attacks-SlowHTTPTest 0.33, Infilteration 0.31

## Gate strength (gated MLP, dn_benign, natural): λ=0: 0.581, λ=0.0001: 0.583, λ=0.01: 0.528, λ=1e-3: 0.551

## Shortcut test (natural share): with → without TTL/TCP-window

- XGBoost source: mean 0.431 → 0.565 (UNSW 0.384→0.428, ToN 0.644→0.582, BoT 0.459→0.604, CIC 0.236→0.646)
- XGBoost dn_benign: mean 0.493 → 0.527 (UNSW 0.538→0.648, ToN 0.473→0.476, BoT 0.389→0.287, CIC 0.573→0.696)
- Gated MLP (both) source: mean 0.554 → 0.537 (UNSW 0.342→0.335, ToN 0.642→0.654, BoT 0.552→0.459, CIC 0.680→0.701)
- Gated MLP (both) dn_benign: mean 0.551 → 0.484 (UNSW 0.234→0.171, ToN 0.585→0.457, BoT 0.680→0.586, CIC 0.704→0.720)

## Table 5: cross-network ranking agreement (6 pairs; 95% bootstrap CI over pairs)

- shap: Spearman 0.37 [0.25, 0.48], top-10 Jaccard 0.23; pairs UNSW-ToN 0.28, UNSW-BoT 0.25, UNSW-CIC 0.16, ToN-BoT 0.54, ToN-CIC 0.42, BoT-CIC 0.55
  - top10 shap UNSW: MAX_TTL, MIN_TTL, MIN_IP_PKT_LEN, SERVER_TCP_FLAGS, DST_TO_SRC_SECOND_BYTES, ICMP_IPV4_TYPE, TCP_WIN_MAX_IN, RETRANSMITTED_OUT_BYTES, SRC_TO_DST_AVG_THROUGHPUT, SRC_TO_DST_SECOND_BYTES
  - top10 shap ToN: DST_TO_SRC_AVG_THROUGHPUT, TCP_WIN_MAX_IN, DNS_TTL_ANSWER, OUT_BYTES, MIN_IP_PKT_LEN, LONGEST_FLOW_PKT, SRC_TO_DST_SECOND_BYTES, IN_BYTES, DNS_QUERY_TYPE, DST_TO_SRC_SECOND_BYTES
  - top10 shap BoT: SRC_TO_DST_SECOND_BYTES, IN_BYTES, L7_PROTO, MAX_TTL, DURATION_IN, CLIENT_TCP_FLAGS, TCP_WIN_MAX_IN, SERVER_TCP_FLAGS, SHORTEST_FLOW_PKT, DST_TO_SRC_SECOND_BYTES
  - top10 shap CIC: DURATION_IN, DURATION_OUT, TCP_WIN_MAX_IN, MAX_TTL, NUM_PKTS_512_TO_1024_BYTES, SRC_TO_DST_AVG_THROUGHPUT, L7_PROTO, MIN_TTL, TCP_WIN_MAX_OUT, IN_PKTS
- gate: Spearman 0.22 [0.13, 0.30], top-10 Jaccard 0.23; pairs UNSW-ToN 0.13, UNSW-BoT 0.23, UNSW-CIC 0.24, ToN-BoT 0.04, ToN-CIC 0.31, BoT-CIC 0.36
  - top10 gate UNSW: MAX_TTL, MIN_TTL, MIN_IP_PKT_LEN, SHORTEST_FLOW_PKT, NUM_PKTS_UP_TO_128_BYTES, SERVER_TCP_FLAGS, NUM_PKTS_256_TO_512_BYTES, L7_PROTO, TCP_WIN_MAX_IN, NUM_PKTS_128_TO_256_BYTES
  - top10 gate ToN: SHORTEST_FLOW_PKT, L7_PROTO, DNS_TTL_ANSWER, TCP_WIN_MAX_OUT, IN_PKTS, OUT_PKTS, NUM_PKTS_128_TO_256_BYTES, IN_BYTES, OUT_BYTES, DNS_QUERY_TYPE
  - top10 gate BoT: L7_PROTO, IN_BYTES, SERVER_TCP_FLAGS, FTP_COMMAND_RET_CODE, NUM_PKTS_256_TO_512_BYTES, OUT_PKTS, DURATION_OUT, LONGEST_FLOW_PKT, TCP_WIN_MAX_OUT, IN_PKTS
  - top10 gate CIC: CLIENT_TCP_FLAGS, TCP_FLAGS, NUM_PKTS_256_TO_512_BYTES, L7_PROTO, NUM_PKTS_1024_TO_1514_BYTES, SHORTEST_FLOW_PKT, TCP_WIN_MAX_IN, DURATION_IN, SERVER_TCP_FLAGS, MIN_TTL
