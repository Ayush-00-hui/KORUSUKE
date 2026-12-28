# Voice Lab Run Summary — chatterbox_20261228_211040_42c829

**Source CSV:** `reports/runs/chatterbox_20261228_211040_42c829/benchmark_results.csv`
**Total Runs:** `4` | **Succeeded:** `4` | **Failed:** `0`

**Engine:** `chatterbox-mtl` | **Revision:** `ResembleAI/chatterbox@5bb1f6ee58(t3_mtl23ls_v2+s3gen.pt)/chatterbox-tts-0.1.7/torch-2.9.0+cu128` | **Device:** `cuda (NVIDIA GeForce RTX 5070 Laptop GPU)`

- **Cold Load:** `13532.7 ms` | **Cold Gen (`neutral_hi`):** `30451.0 ms` (`dur = 3.96 s`, `RTF = 7.69`)
- **Warm Synthesis (`3` runs):** avg **`3576.0 ms`**, min `3078.2 ms`, max `3868.2 ms`
- **Warm RTF:** avg **`0.852`**, min `0.819`, max `0.871`
- **Sampled peak process RSS:** `3161.5 – 3175.0 MB`
- **Sampled peak system GPU VRAM:** `5996 – 6046 MiB`
- **Streaming / TTFA:** `full_utterance` (TTFA is **N/A** — not genuine chunk streaming)

## Per-Run Measurements

| Utterance | Voice | Locale | Cold | Gen (ms) | Dur (s) | RTF | Valid | Error |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | :---: | :--- |
| `neutral_hi` | `builtin_conds` | `hi` | True | 30451.0 | 3.96 | 7.69 | True |  |
| `english` | `builtin_conds` | `en` | False | 3078.2 | 3.76 | 0.819 | True |  |
| `happy_hinglish` | `builtin_conds` | `hi` | False | 3781.6 | 4.36 | 0.867 | True |  |
| `playful` | `builtin_conds` | `hi` | False | 3868.2 | 4.44 | 0.871 | True |  |
