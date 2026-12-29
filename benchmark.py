
import csv
import json
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from backend.main import SummaryResponse
from benchmark_data import BENCHMARK_ARTICLES

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=API_KEY)

MODELS = {
    "Gemini 3.1 Flash-Lite": {
        "id": "gemini-3.1-flash-lite",
        "input_price": 0.25,
        "output_price": 1.50
    },
    "Gemini 3.5 Flash-Lite": {
        "id": "gemini-3.5-flash-lite",
        "input_price": 0.30,
        "output_price": 2.50
    }
}


def build_prompt(article_text, validation_error=None):
    prompt = f"""
    Summarize the following article accurately.

    Requirements:
    - Preserve the original meaning.
    - Do not invent facts.
    - Identify the important points and arguments.
    - Provide a concise conclusion.
    - Estimate reading time in minutes.

    Return only structured JSON matching the required schema.

    ARTICLE:
    {article_text}
    """

    if validation_error:
        prompt += f"""

        Your previous response failed validation.
        Correct these errors: {validation_error}
        Return corrected JSON.
        """

    return prompt


def run_single_task(model_id, article):
    start_time = time.perf_counter()

    first_try_valid = False
    success = False
    attempts = 0
    input_tokens = 0
    output_tokens = 0
    error_message = ""

    for attempt in range(2):
        attempts = attempt + 1

        prompt = build_prompt(
            article["text"],
            error_message if attempt > 0 else None
        )

        try:
            response = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=SummaryResponse
                )
            )

            usage = response.usage_metadata

            if usage:
                input_tokens += usage.prompt_token_count or 0
                output_tokens += usage.candidates_token_count or 0

            result = json.loads(response.text)
            validated = SummaryResponse.model_validate(result)

            if attempt == 0:
                first_try_valid = True

            success = True
            break

        except Exception as exc:
            error_message = str(exc)

    latency = time.perf_counter() - start_time

    return {
        "article_id": article["id"],
        "model": model_id,
        "success": success,
        "first_try_valid": first_try_valid,
        "attempts": attempts,
        "latency_seconds": round(latency, 3),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "error": "" if success else error_message
    }


def calculate_cost(result, model_config):
    input_cost = (
        result["input_tokens"] / 1_000_000
    ) * model_config["input_price"]

    output_cost = (
        result["output_tokens"] / 1_000_000
    ) * model_config["output_price"]

    return input_cost + output_cost


def main():
    all_results = []

    for model_name, config in MODELS.items():
        print(f"\nBenchmarking {model_name}...")

        for article in BENCHMARK_ARTICLES:
            result = run_single_task(config["id"], article)

            result["model_name"] = model_name
            result["category"] = article["category"]
            result["cost_usd"] = round(
                calculate_cost(result, config), 8
            )

            all_results.append(result)

            print(
                f"{article['id']}: "
                f"success={result['success']}, "
                f"first_try_valid={result['first_try_valid']}, "
                f"latency={result['latency_seconds']}s"
            )

    fields = [
        "article_id",
        "category",
        "model_name",
        "model",
        "success",
        "first_try_valid",
        "attempts",
        "latency_seconds",
        "input_tokens",
        "output_tokens",
        "cost_usd",
        "error"
    ]

    with open(
        "benchmark_results.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_results)

    print("\n===== FINAL COMPARISON =====")

    for model_name in MODELS:
        results = [
            r for r in all_results
            if r["model_name"] == model_name
        ]

        total = len(results)
        successes = sum(r["success"] for r in results)
        first_valid = sum(r["first_try_valid"] for r in results)

        avg_latency = sum(
            r["latency_seconds"] for r in results
        ) / total

        total_input = sum(r["input_tokens"] for r in results)
        total_output = sum(r["output_tokens"] for r in results)
        total_cost = sum(r["cost_usd"] for r in results)

        print(f"\n{model_name}")
        print(f"Success: {successes}/{total}")
        print(f"First-try valid JSON: {first_valid}/{total}")
        print(f"Average latency: {avg_latency:.3f}s")
        print(f"Input tokens: {total_input}")
        print(f"Output tokens: {total_output}")
        print(f"Total cost: ${total_cost:.8f}")

    print("\nDetailed results saved to benchmark_results.csv")


if __name__ == "__main__":
    main()
