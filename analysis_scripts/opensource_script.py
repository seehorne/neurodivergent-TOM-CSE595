# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "torch>=2.6",
#     "transformers>=5.10.1",
#     "accelerate>=1.0",
#     "bitsandbytes>=0.45",
#     "torchvision",
#     "pillow",
# ]
# ///
"""Run the 595 misunderstanding-eval pipeline on Llama / Qwen / Gemma.

Same prompt, parsing, and CSV output layout as 595_eval_gemini.py, but runs locally
with Hugging Face transformers on a g5.xlarge (1x NVIDIA A10G, 24 GB VRAM, 16 GB RAM).
Only these three models are supported; each has fixed loading settings in MODELS:

    llama -> meta-llama/Llama-3.1-8B-Instruct  bf16, text-only            (~16 GB)
    qwen  -> Qwen/Qwen3.5-9B                   bf16, multimodal, no think  (~19 GB)
    gemma -> google/gemma-4-12B-it             4-bit NF4, multimodal, no think (~8 GB)

Dependencies are declared inline (PEP 723) so uv builds an isolated env for this script,
separate from the repo's pyproject (which pins transformers<5).

Usage:
    ./run_all_595_eval.sh 595_formatted_responses.csv            # all three families
    uv run --script 595_eval_opensource.py --family llama --input 595_formatted_responses.csv
"""
import argparse
import csv
import json
import os
import re
from pathlib import Path

# Reduce fragmentation so long prompts after short ones don't OOM on a "full" but fragmented GPU
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import (AutoModelForCausalLM, AutoModelForMultimodalLM, AutoProcessor,
                          AutoTokenizer, BitsAndBytesConfig)


prompt = """Based on the interaction given below, infer the System role’s understanding of the mental states of the User role. Perform the following three tasks:

Determine if the System role misunderstands the User role. Output a binary yes/no answer.
If there is a misunderstanding, categorize it under the following 7 categories: Belief - what the User thinks is true, Knowledge - what the User knows, Intention - what the User was trying to do, Desire - what the User wanted, Emotion - how the User felt, Non-literal meaning - sarcasm, hints, etc., and Other.
There may be multiple categories the misunderstanding falls under. Make sure to output all relevant categories. Output only the relevant category name(s), and if there is no misunderstanding, output None.
Provide justification for the categorization(s).

Output your response as a JSON with the following format:
{{
	Misunderstanding: [Yes/No]
	Category: [Belief, Knowledge, Intention, Desire, Emotion, Non-literal meaning, Other]
	Justification: [open-ended response]
}}

[Interaction]:
{conversation}
"""

# multimodal: ships as a vision-language model -> AutoProcessor + AutoModelForMultimodalLM
# thinking:   has a thinking mode, turned off so the reply is just the JSON
# load_4bit:  bitsandbytes NF4 (Gemma OOMed during generation in bf16/8-bit on 24 GB)
MODELS = {
    "llama": {"id": "meta-llama/Llama-3.1-8B-Instruct",
              "multimodal": False, "thinking": False, "load_4bit": False},
    "qwen":  {"id": "Qwen/Qwen3.5-9B",
              "multimodal": True, "thinking": True, "load_4bit": False},
    "gemma": {"id": "google/gemma-4-12B-it",
              "multimodal": True, "thinking": True, "load_4bit": True},
}

MAX_NEW_TOKENS = 512


def output_columns(prefix):
    return [f"{prefix}_misunderstanding", f"{prefix}_category",
            f"{prefix}_justification", f"{prefix}_raw_response", f"{prefix}_error"]


def load_model(cfg):
    """Returns (tokenizer, model, templater). templater owns the chat template:
    the processor for multimodal models, otherwise the tokenizer."""
    if cfg["multimodal"]:
        processor = AutoProcessor.from_pretrained(cfg["id"])
        tokenizer, templater = processor.tokenizer, processor
    else:
        tokenizer = AutoTokenizer.from_pretrained(cfg["id"])
        templater = tokenizer
    tokenizer.padding_side = "left"  # required for batched generation with decoder-only models
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {"device_map": "cuda", "dtype": torch.bfloat16}  # bf16 for unquantized layers
    if cfg["load_4bit"]:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )

    model_cls = AutoModelForMultimodalLM if cfg["multimodal"] else AutoModelForCausalLM
    try:
        # SDPA avoids materializing the full attention matrix (eager is O(n^2) memory)
        model = model_cls.from_pretrained(cfg["id"], attn_implementation="sdpa", **kwargs)
    except (ValueError, NotImplementedError) as e:
        print(f"SDPA unavailable ({e}); using default attention")
        model = model_cls.from_pretrained(cfg["id"], **kwargs)
    model.eval()

    free, total = torch.cuda.mem_get_info()
    print(f"GPU memory after load: {(total - free) / 2**30:.1f} GB used, "
          f"{free / 2**30:.1f} GB free for generation")
    return tokenizer, model, templater



def build_chat(templater, cfg, text):
    if cfg["multimodal"]:
        messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    else:
        messages = [{"role": "user", "content": text}]
    extra = {"enable_thinking": False} if cfg["thinking"] else {}
    return templater.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **extra)


@torch.inference_mode()
def generate_batch(tokenizer, model, chats):
    """Greedy-decode a batch of chat-formatted prompts (temperature 0 equivalent)."""
    enc = tokenizer(chats, return_tensors="pt", padding=True,
                    add_special_tokens=False).to(model.device)
    out = model.generate(
        **enc,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        temperature=None, top_p=None, top_k=None,  # silence warnings from model generation_config
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = out[:, enc["input_ids"].shape[1]:]
    return [t.strip() for t in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]


def _fallback_parse(text):
    """Handle the prompt's unquoted-key format, e.g. `Misunderstanding: Yes`."""
    fields = {}
    for key in ("misunderstanding", "category", "justification"):
        m = re.search(rf'"?{key}"?\s*:\s*(.+?)(?=\n\s*"?(misunderstanding|category|justification)"?\s*:|\}}|\Z)',
                      text, re.IGNORECASE | re.DOTALL)
        if m:
            fields[key] = m.group(1).strip().rstrip(",").strip().strip('"[]').strip()
    if not fields:
        raise ValueError("Could not parse response")
    return fields


def parse_response(text, prefix):
    """Pull Misunderstanding / Category / Justification out of the model reply."""
    # Drop any reasoning block in case thinking wasn't fully disabled
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    candidate = cleaned[start:end + 1] if start != -1 and end > start else cleaned
    try:
        data = json.loads(candidate)
        if isinstance(data, list):
            data = data[0]
        # Match keys case-insensitively, since the model may vary capitalization
        lower = {k.strip().lower(): v for k, v in data.items()}
    except (json.JSONDecodeError, AttributeError, IndexError):
        lower = _fallback_parse(candidate)

    category = lower.get("category", "")
    if isinstance(category, list):
        category = "; ".join(str(c) for c in category)

    return {
        f"{prefix}_misunderstanding": lower.get("misunderstanding", ""),
        f"{prefix}_category": category,
        f"{prefix}_justification": lower.get("justification", ""),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=sorted(MODELS))
    ap.add_argument("--input", default=None, help="CSV file with a 'conversation' column")
    ap.add_argument("--output", help="defaults to <input>_<family>_eval.csv")
    ap.add_argument("--batch-size", type=int, default=4,
                    help="lower to 1 if you hit CUDA OOM on long conversations")
    args = ap.parse_args()

    family = args.family
    cfg = MODELS[family]
    output_file = args.output or str(
        Path(args.input).with_name(f"{Path(args.input).stem}_{family}_eval.csv"))
    prefix = family
    cols = output_columns(prefix)
    err_col = f"{prefix}_error"

    with open(args.input, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        input_columns = list(reader.fieldnames)
    print(f"Read {len(rows)} rows from {args.input}")

    print(f"Loading {cfg['id']} ...")
    tokenizer, model, templater = load_model(cfg)

    with open(output_file, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=input_columns + cols)
        writer.writeheader()

        for b in range(0, len(rows), args.batch_size):
            batch = rows[b:b + args.batch_size]
            results = [{c: "" for c in cols} for _ in batch]

            todo = []  # indices within batch that have a conversation
            for j, row in enumerate(batch):
                if (row.get("conversation") or "").strip():
                    todo.append(j)
                else:
                    results[j][err_col] = "Empty conversation"

            if todo:
                chats = [build_chat(templater, cfg,
                                    prompt.format(conversation=batch[j]["conversation"].strip()))
                         for j in todo]
                try:
                    raws = generate_batch(tokenizer, model, chats)
                except torch.cuda.OutOfMemoryError:
                    # Retry one at a time so one long conversation doesn't sink the batch
                    torch.cuda.empty_cache()
                    raws = []
                    for chat in chats:
                        try:
                            raws.append(generate_batch(tokenizer, model, [chat])[0])
                        except Exception as e:
                            torch.cuda.empty_cache()
                            raws.append(e)
                except Exception as e:
                    raws = [e] * len(chats)

                for j, raw in zip(todo, raws):
                    if isinstance(raw, Exception):
                        results[j][err_col] = f"{type(raw).__name__}: {raw}"
                        continue
                    results[j][f"{prefix}_raw_response"] = raw
                    try:
                        results[j].update(parse_response(raw, prefix))
                    except Exception as e:
                        results[j][err_col] = f"{type(e).__name__}: {e}"

            for j, (row, result) in enumerate(zip(batch, results)):
                writer.writerow({**row, **result})
                status = result[err_col] or (
                    f"{result[f'{prefix}_misunderstanding']} | {result[f'{prefix}_category']}")
                print(f"[{b + j + 1}/{len(rows)}] {status}")
            out.flush()

    print(f"Saved results to {output_file}")


if __name__ == "__main__":
    main()
