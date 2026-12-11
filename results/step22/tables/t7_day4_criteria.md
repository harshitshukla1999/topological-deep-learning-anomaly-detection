**Day 4 criteria F1-F4 (declared in step 15, judged on test data)**

| criterion | compares | M1-1 | M1-2 | M2-1 | M3-1 | holds on | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | fused AUPRC vs best branch | 0.490 vs 0.458 ✓ | 0.156 vs 0.153 ✓ | 0.193 vs 0.193 ✗ | 0.316 vs 0.272 ✓ | 3 of 4 | HOLDS |
| F2 | fused Hit@100% vs Branch A Hit@100% | 0.816 vs 0.819 ✓ | 0.693 vs 0.695 ✓ | 0.566 vs 0.560 ✓ | 0.738 vs 0.822 ✗ | 3 of 4 | HOLDS |
| F3 | fused AUPRC vs fused, no triangles | 0.490 vs 0.494 ✗ | 0.156 vs 0.164 ✗ | 0.193 vs 0.202 ✗ | 0.316 vs 0.347 ✗ | 0 of 4 | does not hold |
| F4 | fused AUPRC vs fused, rewired | 0.490 vs 0.488 ✓ | 0.156 vs 0.173 ✗ | 0.193 vs 0.225 ✗ | 0.316 vs 0.332 ✗ | 1 of 4 | does not hold |
