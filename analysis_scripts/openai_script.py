"""
OpenAI analysis script, takes an Excel file of provided conversations and assesses 
the misunderstanding using a standardized prompt listed below

Install: pip install openai openpyxl python-dotenv
Set OPENAI_API_KEY in .env, then run:
	python openai_script.py input.xlsx --column conversation --output results.xlsx

Optionally supply a UTF-8 prompt file containing {conversation}:
	python openai_script.py input.xlsx --prompt prompt.txt
"""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from openpyxl import load_workbook


DEFAULT_PROMPT = """Based on the interaction given below, infer the System role's
understanding of the mental states of the User role. Perform these tasks:

1. Determine if the System role misunderstands the User role. Answer Yes or No.
2. If there is a misunderstanding, give all relevant categories: Belief,
Knowledge, Intention, Desire, Emotion, Non-literal meaning, and Other. If there
is no misunderstanding, output None.
3. Provide justification for the categorization(s).

Output a JSON object with the keys "Misunderstanding", "Category", and
"Justification". Use a list of category names when there is a misunderstanding,
or the string "None" otherwise.

[Interaction]:
{conversation}"""


def main():
	load_dotenv()
	parser = argparse.ArgumentParser(description="Analyze conversations in an Excel sheet.")
	parser.add_argument("input", help="Input .xlsx file with a header row")
	parser.add_argument("--output", help="Output .xlsx file (default: INPUT_results.xlsx)")
	parser.add_argument("--column", default="conversation", help="Conversation column header")
	parser.add_argument("--sheet", help="Worksheet name (default: active sheet)")
	parser.add_argument("--prompt", help="UTF-8 prompt file containing {conversation}")
	parser.add_argument("--model", default="gpt-6.2-sol", help="OpenAI model name")
	args = parser.parse_args()

	if not os.environ.get("OPENAI_API_KEY"):
		parser.error("Set the OPENAI_API_KEY environment variable first.")

	prompt = Path(args.prompt).read_text(encoding="utf-8") if args.prompt else DEFAULT_PROMPT
	if "{conversation}" not in prompt:
		parser.error("The prompt must contain {conversation}.")

	input_path = Path(args.input)
	output_path = Path(args.output) if args.output else input_path.with_name(
		f"{input_path.stem}_results.xlsx"
	)
	if input_path.resolve() == output_path.resolve():
		parser.error("Output must be a different file from the input.")
	workbook = load_workbook(input_path)
	if args.sheet and args.sheet not in workbook.sheetnames:
		parser.error(f"Worksheet not found: {args.sheet}")
	sheet = workbook[args.sheet] if args.sheet else workbook.active
	headers = [cell.value for cell in sheet[1]]
	if args.column not in headers:
		parser.error(f"Column not found: {args.column}")
	conversation_column = headers.index(args.column) + 1
	response_column = sheet.max_column + 1
	sheet.cell(1, response_column, "OpenAI response")
	sheet.cell(1, response_column + 1, "OpenAI error")

	client = OpenAI()
	for row in range(2, sheet.max_row + 1):
		conversation = sheet.cell(row, conversation_column).value
		if conversation is None or not str(conversation).strip():
			continue
		try:
			result = client.chat.completions.create(
				model=args.model,
				messages=[{"role": "user", "content": prompt.replace(
					"{conversation}", str(conversation)
				)}],
				response_format={"type": "json_object"},
			)
			response = json.loads(result.choices[0].message.content)
			# Prefix protects Excel from interpreting model output as a formula.
			sheet.cell(row, response_column, json.dumps(response, ensure_ascii=False))
		except Exception as exc:
			error = str(exc)
			if error.startswith(("=", "+", "-", "@")):
				error = "'" + error
			sheet.cell(row, response_column + 1, error)
			print(f"Row {row} failed: {exc}")
		print(f"Processed row {row}")
	workbook.save(output_path)
	print(f"Saved results to {output_path}")


if __name__ == "__main__":
	main()
