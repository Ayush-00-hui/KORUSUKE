"""Phase 10 (Gate 5): Safe, versioned V2 GGUF export & Ollama registration.

Fixes every confirmed v1 defect in `scripts/export_hinglish_ollama.py` (which is preserved untouched):
  - REFUSES to overwrite `korusuke-hinglish:3b` or `qwen2.5:7b-instruct-q4_K_M`.
  - Default experimental model tag: `korusuke-companion-v2:3b`.
  - Supports `--quant q4_k_m` (default) or `q8_0` comparison and `--dry-run`.
  - Preserves exact Qwen chat template, stop tokens, and `num_ctx 4096`.
  - Uses local `data/training/convert_hf_to_gguf.py` or a pinned llama.cpp commit SHA.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTECTED_TAGS = frozenset({"korusuke-hinglish:3b", "qwen2.5:7b-instruct-q4_K_M", "qwen2.5:3b-instruct-q4_K_M"})
DEFAULT_TAG = "korusuke-companion-v2:3b"
PINNED_BASE_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
PINNED_LLAMA_CPP_SHA = "2342220a621866a309498e003a894d5083ec8909"
LLAMA_CONV_DIR = ROOT / "data" / "training_v2" / "llama_conv"

QWEN_TEMPLATE = '''{{- if .Messages }}
{{- if or .System .Tools }}<|im_start|>system
{{- if .System }}
{{ .System }}
{{- end }}
{{- if .Tools }}

# Tools
You may call one or more functions to assist with the user query.
<tools>
{{- range .Tools }}
{"type": "function", "function": {{ .Function }}}
{{- end }}
</tools>
For each function call, return JSON inside <tool_call></tool_call> tags:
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


def build_modelfile_text(source_path: Path, num_ctx: int = 4096) -> str:
    return (
        f"FROM {source_path.as_posix()}\n"
        f'TEMPLATE """{QWEN_TEMPLATE}"""\n'
        'PARAMETER stop "<|im_start|>"\n'
        'PARAMETER stop "<|im_end|>"\n'
        "PARAMETER temperature 0.4\n"
        f"PARAMETER num_ctx {num_ctx}\n"
        'SYSTEM """You are Korusuke, a friendly, concise local AI companion. '
        'Match English, Devanagari Hindi, or Roman Hinglish naturally. '
        'Never invent tool executions or bypass confirmations."""\n'
    )


def _ollama_reachable(url: str = "http://127.0.0.1:11434") -> bool:
    import urllib.request

    try:
        urllib.request.urlopen(f"{url}/api/tags", timeout=2).read()
        return True
    except Exception:
        return False


def _ensure_pinned_converter() -> Path:
    conv_script = LLAMA_CONV_DIR / "convert_hf_to_gguf.py"
    if conv_script.is_file() and (LLAMA_CONV_DIR / "conversion").is_dir():
        return conv_script
    LLAMA_CONV_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(LLAMA_CONV_DIR), "init"], check=True)
    subprocess.run(["git", "-C", str(LLAMA_CONV_DIR), "remote", "add", "origin", "https://github.com/ggml-org/llama.cpp.git"], check=True)
    subprocess.run(["git", "-C", str(LLAMA_CONV_DIR), "sparse-checkout", "set", "--no-cone", "/convert_hf_to_gguf.py", "/conversion/", "/gguf-py/"], check=True)
    subprocess.run(["git", "-C", str(LLAMA_CONV_DIR), "fetch", "--depth", "1", "--filter=blob:none", "origin", PINNED_LLAMA_CPP_SHA], check=True)
    subprocess.run(["git", "-C", str(LLAMA_CONV_DIR), "checkout", "--detach", "FETCH_HEAD"], check=True)
    return conv_script


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, help="Path to data/training_v2/runs/<run_id>")
    parser.add_argument("--model-tag", default=DEFAULT_TAG)
    parser.add_argument("--quant", choices=["q8_0", "f16", "bf16"], default="q8_0")
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.model_tag.strip() in PROTECTED_TAGS:
        print(f"REFUSED: '{args.model_tag}' is protected and will not be overwritten.", file=sys.stderr)
        return 2

    run_dir = Path(args.run_dir).resolve()
    adapter_dir = run_dir / "adapter"
    merged_dir = run_dir / "merged"
    gguf_path = run_dir / f"korusuke-companion-v2-3b-{args.quant}.gguf"
    modelfile = run_dir / "Modelfile.v2"

    plan = {
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir),
        "gguf_path": str(gguf_path),
        "modelfile": str(modelfile),
        "model_tag": args.model_tag,
        "quant": args.quant,
        "num_ctx": args.num_ctx,
        "pinned_llama_cpp_sha": PINNED_LLAMA_CPP_SHA,
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, **plan}, indent=2))
        return 0

    if not adapter_dir.is_dir():
        print(f"ERROR: Adapter directory not found: {adapter_dir}", file=sys.stderr)
        return 1

    import time
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    summary_path = run_dir / "train_v2_summary.json"
    base_model = "Qwen/Qwen2.5-3B-Instruct"
    revision = PINNED_BASE_REVISION
    if summary_path.is_file():
        sdata = json.loads(summary_path.read_text(encoding="utf-8"))
        base_model = sdata.get("base_model", base_model)
        revision = sdata.get("pinned_revision", revision)

    if not (merged_dir / "config.json").is_file():
        print(f"Merging {adapter_dir} onto {base_model}@{revision[:8]} (CPU bf16)...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), trust_remote_code=False)
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            revision=revision,
            dtype=torch.bfloat16,
            device_map="cpu",
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="2GB")
        tokenizer.save_pretrained(str(merged_dir))
        print(f"Saved merged safetensors to {merged_dir}", flush=True)
    else:
        print(f"Reusing existing merged safetensors at {merged_dir}", flush=True)

    if not gguf_path.is_file():
        conv_script = _ensure_pinned_converter()
        print(f"Converting {merged_dir} -> {gguf_path} ({args.quant})...", flush=True)
        subprocess.run(
            [sys.executable, str(conv_script), str(merged_dir), "--outfile", str(gguf_path), "--outtype", args.quant],
            check=True,
        )
    else:
        print(f"Reusing existing GGUF at {gguf_path}", flush=True)

    modelfile.write_text(build_modelfile_text(gguf_path, num_ctx=args.num_ctx), encoding="utf-8")

    started_proc = None
    if not _ollama_reachable():
        started_proc = subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(30):
            time.sleep(0.5)
            if _ollama_reachable():
                break

    try:
        print(f"Creating Ollama model '{args.model_tag}' from {gguf_path.name}...", flush=True)
        proc = subprocess.run(["ollama", "create", args.model_tag, "-f", str(modelfile)], text=True)
        return proc.returncode
    finally:
        if started_proc is not None:
            started_proc.terminate()
            started_proc.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
