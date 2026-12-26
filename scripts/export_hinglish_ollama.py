"""Merge trained QLoRA adapter into Qwen2.5-3B-Instruct, convert to Q8_0 GGUF, and import into Ollama."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "training"
ADAPTER_DIR = DATA_DIR / "adapter_korusuke_3b"
MERGED_DIR = DATA_DIR / "merged_korusuke_3b"
GGUF_PATH = DATA_DIR / "korusuke-3b-q8_0.gguf"
LLAMA_CONV_DIR = DATA_DIR / "llama_conv"
MODEL_TAG = "korusuke-hinglish:3b"

QWEN_TEMPLATE = '''{{- if .Messages }}
{{- if or .System .Tools }}<|im_start|>system
{{- if .System }}
{{ .System }}
{{- end }}
{{- if .Tools }}

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{{- range .Tools }}
{"type": "function", "function": {{ .Function }}}
{{- end }}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
{{- end }}<|im_end|>
{{ end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ if .Content }}{{ .Content }}
{{- else if .ToolCalls }}<tool_call>
{{ range .ToolCalls }}{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}
{{ end }}</tool_call>
{{- end }}{{ if not $last }}<|im_end|>
{{ end }}
{{- else if eq .Role "tool" }}<|im_start|>user
<tool_response>
{{ .Content }}
</tool_response><|im_end|>
{{ end }}
{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant
{{ end }}
{{- end }}
{{- else }}
{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ end }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}'''


def _ensure_converter() -> Path:
    conv_script = LLAMA_CONV_DIR / "convert_hf_to_gguf.py"
    if not conv_script.is_file():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                "https://github.com/ggml-org/llama.cpp.git",
                str(LLAMA_CONV_DIR),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(LLAMA_CONV_DIR), "sparse-checkout", "set", "--no-cone", "/convert_hf_to_gguf.py", "/conversion/", "/gguf-py/"],
            check=True,
        )
    return conv_script


def main() -> None:
    if not ADAPTER_DIR.is_dir():
        raise FileNotFoundError(f"Missing LoRA adapter at {ADAPTER_DIR}")

    summary_path = DATA_DIR / "train_summary.json"
    base_model = "Qwen/Qwen2.5-3B-Instruct"
    if summary_path.is_file():
        base_model = json.loads(summary_path.read_text(encoding="utf-8")).get("base_model", base_model)

    print(f"Merging adapter {ADAPTER_DIR} onto {base_model}...")
    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR), trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    peft_model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
    merged = peft_model.merge_and_unload()

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(MERGED_DIR), safe_serialization=True, max_shard_size="2GB")
    tokenizer.save_pretrained(str(MERGED_DIR))

    conv_script = _ensure_converter()
    subprocess.run(
        [sys.executable, str(conv_script), str(MERGED_DIR), "--outfile", str(GGUF_PATH), "--outtype", "q8_0"],
        check=True,
    )

    modelfile = DATA_DIR / "Modelfile.korusuke"
    modelfile.write_text(
        f"FROM {GGUF_PATH.as_posix()}\n"
        f'TEMPLATE """{QWEN_TEMPLATE}"""\n'
        'PARAMETER stop "<|im_start|>"\n'
        'PARAMETER stop "<|im_end|>"\n'
        "PARAMETER temperature 0.4\n"
        "PARAMETER num_ctx 2048\n"
        'SYSTEM """You are Korusuke, Ayush\'s fast, intelligent AI desktop & robotics companion. Understand English, Hindi, and Romanized Hinglish effortlessly."""\n',
        encoding="utf-8",
    )

    proc = subprocess.run(["ollama", "create", MODEL_TAG, "-f", str(modelfile)], capture_output=False, text=True)
    if proc.returncode != 0:
        sys.exit(proc.returncode)
    print(f"Successfully registered '{MODEL_TAG}' in Ollama!")


if __name__ == "__main__":
    main()
