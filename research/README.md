# research/

Experiments run *before* any code was written, to decide whether the idea is worth building.
Each script is self-contained and reproducible on a 4-core CPU (PyTorch CPU build).

| script | question | result file |
|---|---|---|
| `exp01_bits.py` | How many bits does a real SMS cost under small LMs vs the best short-text compressors? | `exp01_results.txt` |
| `exp02_langs.py` | Same meaning, 20 languages: what does each method charge? (MASSIVE parallel test set) | `exp02_results.txt` |
| `exp03_tiny.py` | Can a ~3M-param byte model trained on CPU for 15 minutes beat Unishox2? | `exp03_results.txt` |

Numbers are *ideal code lengths* (sum of -log2 p). Real coded sizes add the entropy
coder's termination overhead; those are measured by the Rust codec's benchmark harness.
