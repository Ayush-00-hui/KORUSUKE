# Historical Kokoro-82M Baseline (Immutable 22-Sample Run)

**Source CSV:** `reports/benchmark_results.csv`
**Total Runs:** `22` | **Succeeded:** `22` | **Failed:** `0`

**Engine:** `kokoro-onnx` | **Revision:** `kokoro-v1.0.onnx(sha256:7d5df8ecf7d4)/kokoro-onnx-0.4.7` | **Device:** `cpu (onnxruntime)`

- **Cold Load:** `894.1 ms` | **Cold Gen (`neutral_hi`):** `853.6 ms` (`dur = 3.84 s`, `RTF = 0.222`)
- **Warm Synthesis (`21` runs):** avg **`925.4 ms`**, min `530.9 ms`, max `1276.5 ms`
- **Warm RTF:** avg **`0.206`**, min `0.172`, max `0.253`
- **Observed process RSS snapshot (legacy CSV):** `528.0 – 718.6 MB`
- **Observed system GPU VRAM snapshot (legacy CSV):** `2375 – 3012 MiB`
- **Streaming / TTFA:** `full_utterance` (TTFA is **N/A** — not genuine chunk streaming)

## Per-Run Measurements

| Utterance | Voice | Locale | Cold | Gen (ms) | Dur (s) | RTF | Valid | Error |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | :---: | :--- |
| `neutral_hi` | `hf_alpha` | `hi` | True | 853.6 | 3.84 | 0.222 | legacy |  |
| `neutral_hi` | `hf_alpha` | `hi` | False | 886.9 | 3.84 | 0.231 | legacy |  |
| `happy_hinglish` | `hf_alpha` | `hi` | False | 1132.8 | 4.949 | 0.229 | legacy |  |
| `happy_hinglish` | `af_heart` | `en-us` | False | 926.7 | 3.691 | 0.251 | legacy |  |
| `excited_hi` | `hf_alpha` | `hi` | False | 854.3 | 3.691 | 0.231 | legacy |  |
| `caring_hinglish` | `hf_alpha` | `hi` | False | 1110.5 | 5.248 | 0.212 | legacy |  |
| `caring_hinglish` | `af_heart` | `en-us` | False | 781.7 | 4.203 | 0.186 | legacy |  |
| `confused` | `hf_alpha` | `hi` | False | 1198.8 | 6.955 | 0.172 | legacy |  |
| `confused` | `af_heart` | `en-us` | False | 939.7 | 5.312 | 0.177 | legacy |  |
| `playful` | `hf_alpha` | `hi` | False | 846.3 | 4.48 | 0.189 | legacy |  |
| `playful` | `af_heart` | `en-us` | False | 617.2 | 3.221 | 0.192 | legacy |  |
| `surprised_hi` | `hf_alpha` | `hi` | False | 530.9 | 2.496 | 0.213 | legacy |  |
| `sleepy` | `hf_alpha` | `hi` | False | 806.1 | 4.48 | 0.18 | legacy |  |
| `sleepy` | `af_heart` | `en-us` | False | 638.1 | 3.136 | 0.203 | legacy |  |
| `english` | `af_heart` | `en-us` | False | 783.2 | 4.16 | 0.188 | legacy |  |
| `tech_codemix` | `hf_alpha` | `hi` | False | 1274.9 | 7.296 | 0.175 | legacy |  |
| `tech_codemix` | `af_heart` | `en-us` | False | 1018.8 | 5.781 | 0.176 | legacy |  |
| `numbers_hi` | `hf_alpha` | `hi` | False | 797.6 | 3.584 | 0.223 | legacy |  |
| `irritated` | `hf_alpha` | `hi` | False | 1276.5 | 6.784 | 0.188 | legacy |  |
| `irritated` | `af_heart` | `en-us` | False | 901.8 | 4.203 | 0.215 | legacy |  |
| `neutral_hi` | `hm_omega` | `hi` | False | 1003.3 | 3.968 | 0.253 | legacy |  |
| `playful` | `hm_omega` | `hi` | False | 1107.5 | 4.608 | 0.24 | legacy |  |
