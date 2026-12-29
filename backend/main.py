
import os
import json
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from google import genai
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

app = FastAPI(
    title="AI Page Summarizer",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# 1. Expected Gemini output
class SummaryResponse(BaseModel):
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    key_points: list[str] = Field(min_length=1)
    main_arguments: list[str]
    conclusion: str = Field(min_length=1)
    reading_time_minutes: int = Field(ge=1)


# 2. Input received by our API
class ArticleRequest(BaseModel):
    article_text: str = Field(min_length=100)


@app.get("/")
def home():
    return {"message": "AI Page Summarizer backend is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/models")
def list_gemini_models():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is missing"
        )

    try:
        client = genai.Client(api_key=api_key)

        models = client.models.list()

        available_models = []

        for model in models:
            supported_actions = getattr(
                model, "supported_actions", []
            ) or []

            # Include models that support text generation
            if "generateContent" in supported_actions:
                available_models.append({
                    "name": model.name,
                    "display_name": getattr(
                        model, "display_name", None
                    ),
                    "description": getattr(
                        model, "description", None
                    ),
                    "supported_actions": supported_actions,
                    "input_token_limit": getattr(
                        model, "input_token_limit", None
                    ),
                    "output_token_limit": getattr(
                        model, "output_token_limit", None
                    )
                })

        return {
            "total_models": len(available_models),
            "models": available_models
        }

    except Exception as error:
        print(f"Model listing error: {type(error).__name__}")
        raise HTTPException(
            status_code=502,
            detail=f"Could not retrieve models: {type(error).__name__}"
        )



@app.post("/summarize")
def summarize_article(request: ArticleRequest):

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is missing"
        )

    client = genai.Client(api_key=api_key)

    base_prompt = f"""
    You are an expert article summarizer.

    Analyze the article and produce an accurate, useful summary.

    Requirements:
    - Preserve the author's intended meaning.
    - Include the most important points.
    - Identify the main arguments.
    - Do not invent information.
    - Keep the summary concise.
    - Estimate reading time in minutes.

    ARTICLE:
    {request.article_text}
    """

    validation_error = None

    # Maximum two attempts: initial attempt + one retry
    for attempt in range(2):

        if attempt == 0:
            prompt = base_prompt
        else:
            prompt = f"""
            {base_prompt}

            IMPORTANT: Your previous response failed validation.

            Validation error:
            {validation_error}

            Generate a corrected JSON response.
            Follow the required schema exactly.
            Do not omit any required fields.
            """

        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": SummaryResponse
                }
            )

            raw_response = response.text

            if not raw_response:
                raise ValueError("Empty response from Gemini")

            parsed_json = json.loads(raw_response)

            validated_summary = SummaryResponse.model_validate(
                parsed_json
            )

            return {
                "status": "success",
                "model": model,
                "attempts": attempt + 1,
                "summary": validated_summary.model_dump()
            }

        except (json.JSONDecodeError, ValidationError, ValueError) as error:

            validation_error = str(error)

            print(
                f"Attempt {attempt + 1} failed validation: "
                f"{type(error).__name__}"
            )

            if attempt == 1:
                raise HTTPException(
                    status_code=502,
                    detail="Gemini response failed validation after retry"
                )

        except Exception as error:
            print("Error during Gemini API request:", error)
            print(f"Gemini API error: {type(error).__name__}")

            raise HTTPException(
                status_code=502,
                detail=f"Gemini API request failed: {type(error).__name__}"
            )

    raise HTTPException(
        status_code=502,
        detail="Unable to generate a valid summary"
    )


@app.post("/summarize-stream")
def summarize_stream(request: ArticleRequest):

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is missing"
        )

    def generate_events():

        client = genai.Client(api_key=api_key)

        base_prompt = f"""
        You are an expert article summarizer.

        Analyze the article and produce an accurate, useful summary.

        Requirements:
        - Preserve the author's intended meaning.
        - Include the most important points.
        - Identify the main arguments.
        - Do not invent information.
        - Keep the summary concise.
        - Estimate reading time in minutes.

        ARTICLE:
        {request.article_text}
        """

        for attempt in range(2):

            yield (
                f"event: start\n"
                f"data: {json.dumps({'attempt': attempt + 1})}\n\n"
            )

            raw_parts = []

            if attempt == 0:
                prompt = base_prompt
            else:
                prompt = f"""
                {base_prompt}

                Your previous response failed validation.

                Validation error:
                {validation_error}

                Generate a corrected JSON response.
                Follow the required schema exactly.
                """

            try:
                # Generate response incrementally

                # Start timing
                start_time = time.perf_counter()

                print("Starting Gemini streaming request...", flush=True)
                stream = client.models.generate_content_stream(
                    model=model,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": SummaryResponse
                    }
                )
                print("Gemini stream initialized.", flush=True)

                first_token_received = False

                for chunk in stream:

                    if chunk.text:
                        if not first_token_received:
                            elapsed = time.perf_counter() - start_time

                            print(
                                f"First token received after {elapsed:.2f} seconds",
                                flush=True
                            )

                            first_token_received = True
                            
                        raw_parts.append(chunk.text)

                        # Send each generated fragment to the client
                        yield (
                            f"event: token\n"
                            f"data: {json.dumps({'text': chunk.text})}\n\n"
                        )

                # Combine all chunks for final validation
                raw_response = "".join(raw_parts)

                parsed_json = json.loads(raw_response)

                validated_summary = SummaryResponse.model_validate(
                    parsed_json
                )

                # Only send complete after validation succeeds
                complete_data = json.dumps({
                    'status': 'success',
                    'model': model,
                    'attempts': attempt + 1,
                    'summary': validated_summary.model_dump()
                })
                yield (
                    f"event: complete\n"
                    f"data: {complete_data}\n\n"
                )

                return

            except (
                json.JSONDecodeError,
                ValidationError,
                ValueError
            ) as error:

                validation_error = str(error)

                if attempt == 0:

                    # Tell the extension to clear the first attempt
                    retry_data = json.dumps({
                        'message': 'Response validation failed. Retrying...'
                    })
                    yield (
                        f"event: retry\n"
                        f"data: {retry_data}\n\n"
                    )

                else:

                    error_data = json.dumps({
                        'message': 'Validation failed after one retry.'
                    })
                    yield (
                        f"event: error\n"
                        f"data: {error_data}\n\n"
                    )

                    return

            except Exception as error:
                print("Error during Gemini streaming request:", error)

                print(
                    f"Streaming error: {type(error).__name__}"
                )

                error_data = json.dumps({
                    'message': f'Generation failed: {type(error).__name__}'
                })
                yield (
                    f"event: error\n"
                    f"data: {error_data}\n\n"
                )

                return

    return StreamingResponse(
        generate_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )
