from google import genai
from google.genai import types
import argparse
import csv
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path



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


MODEL = "gemini-4-argon"
RETRIES = 5

OUTPUT_COLUMNS = ["gemini_misunderstanding", "gemini_category",
                  "gemini_justification", "gemini_raw_response", "gemini_error"]


def call_gemini(client, text, model=MODEL):
    """Send one prompt to Gemini, retrying with exponential backoff."""
    config = types.GenerateContentConfig(
        temperature=0.0,
        response_mime_type="application/json",
    )
    for attempt in range(RETRIES):
        try:
            response = client.models.generate_content(
                model=model, contents=text, config=config
            )
            if response.text is None:
                raise RuntimeError("Empty response from Gemini")
            return response.text
        except Exception as e:
            if attempt == RETRIES - 1:
                raise
            wait = min(60, 2 ** attempt) + random.random()
            print(f"  retry {attempt + 1} after error: {e} (waiting {wait:.1f}s)")
            time.sleep(wait)


def parse_response(text):
    """Pull Misunderstanding / Category / Justification out of the JSON reply."""
    cleaned = text.strip()
    if cleaned.startswith("```"):  # strip markdown fences if present
        cleaned = cleaned.strip("`")
        cleaned = cleaned[cleaned.find("{"):]
    data = json.loads(cleaned)
    if isinstance(data, list):
        data = data[0]
    # Match keys case-insensitively, since the model may vary capitalization
    lower = {k.strip().lower(): v for k, v in data.items()}

    category = lower.get("category", "")
    if isinstance(category, list):
        category = "; ".join(str(c) for c in category)

    return {
        "gemini_misunderstanding": lower.get("misunderstanding", ""),
        "gemini_category": category,
        "gemini_justification": lower.get("justification", ""),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-4-argon")
    ap.add_argument("--api-key", default=None, help="gemini API key (or GENAI_API_KEY) if not set in environment")
    ap.add_argument("--input", default=None, help="CSV file with a 'conversation' column")
    ap.add_argument("--output", default=None, help="defaults to <input>_<family>_eval.csv")
    args = ap.parse_args()

    if args.output:
        OUTPUT_FILE = args.output
    else:   
        OUTPUT_FILE = str(Path(args.input).with_name(Path(args.input).stem + "_gemini_eval.csv"))

    if args.api_key:
        api_key = args.api_key
    else:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GENAI_API_KEY")
    if not api_key:
        raise SystemExit("Give a Gemini API key or set GEMINI_API_KEY (or GENAI_API_KEY) first.")
    client = genai.Client(api_key=api_key)

    with open(args.input, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [name for name in reader.fieldnames]
        rows = list(reader)
        input_columns = reader.fieldnames

    print(f"Read {len(rows)} rows from {args.input}")

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=input_columns + OUTPUT_COLUMNS)
        writer.writeheader()

        for i, row in enumerate(rows, 1):
            result = {col: "" for col in OUTPUT_COLUMNS}
            conversation = (row.get("conversation") or "").strip()

            if not conversation:
                result["gemini_error"] = "Empty conversation"
            else:
                # Fill in the prompt with the conversation text
                filled_prompt = prompt.format(conversation=conversation)
                # call gemini and parse raw response for the csv columns
                try:
                    raw = call_gemini(client, filled_prompt, model=args.model)
                    result["gemini_raw_response"] = raw
                    result.update(parse_response(raw))
                except Exception as e:
                    result["gemini_error"] = f"{type(e).__name__}: {e}"

            writer.writerow({**row, **result})
            out.flush()
            status = result["gemini_error"] or (
                f"{result['gemini_misunderstanding']} | {result['gemini_category']}")
            print(f"[{i}/{len(rows)}] {status}")

    print(f"Saved results to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
