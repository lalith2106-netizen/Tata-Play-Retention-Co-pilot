
import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import mock_llm


MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
RATE_LIMITS_RECOVERED = 0

LIVE_URL = os.getenv(
    "OPENROUTER_API_URL",
    "https://openrouter.ai/api/v1/chat/completions"
)


def _send_request(messages, temperature, max_tokens, url, headers):
    """Send an LLM request and retry rate-limited requests up to three times."""
    global RATE_LIMITS_RECOVERED

    mode = os.getenv("LLM_MODE", "mock").lower()

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    if mode == "mock":
        post_function = mock_llm.post
    elif mode == "live":
        import requests
        post_function = requests.post
    else:
        raise ValueError("LLM_MODE must be either 'mock' or 'live'.")

    retries = 0

    while True:
        response = post_function(
            url,
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                print("Note: Response was cut short because of max_tokens.")

            return choice["message"]["content"]

        if response.status_code == 429:
            if retries >= 3:
                raise RuntimeError(
                    "Rate limit exceeded after 3 retries."
                )

            time.sleep(BASE_DELAY * (2 ** retries))
            retries += 1
            RATE_LIMITS_RECOVERED += 1
            continue

        errors = {
            400: "Bad request (400): Check the request payload.",
            401: "Unauthorized (401): Missing or invalid API authorization.",
            404: "Not found (404): Check the API endpoint URL."
        }

        raise RuntimeError(
            errors.get(
                response.status_code,
                f"LLM request failed with status {response.status_code}."
            )
        )



def call_llm(messages, temperature=0.0, max_tokens=300):
    global RATE_LIMITS_RECOVERED

    mode = os.getenv("LLM_MODE", "mock").lower()

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    headers = {
        "Authorization": (
            "Bearer mock-token"
            if mode == "mock"
            else f"Bearer {os.getenv('OPENROUTER_API_KEY', '')}"
        ),
        "Content-Type": "application/json"
    }

    if mode == "live":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not configured.")

        import requests
        post_function = requests.post
        request_url = "https://openrouter.ai/api/v1/chat/completions"
    else:
        post_function = mock_llm.post
        request_url = mock_llm.URL

    retries = 0
    base_delay = 0.05

    while True:
        response = post_function(
            request_url,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:
            choice = response.json()["choices"][0]

            if choice.get("finish_reason") == "length":
                print(
                    "Note: Response was cut short because of max_tokens."
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if retries >= 3:
                raise RuntimeError(
                    "Rate limit exceeded after 3 retries."
                )

            RATE_LIMITS_RECOVERED += 1
            time.sleep(base_delay * (2 ** retries))
            retries += 1
            continue

        errors = {
            400: "Bad request (400): Check the request payload.",
            401: "Unauthorized (401): Missing or invalid API authorization.",
            404: "Not found (404): Check the API endpoint URL."
        }

        raise RuntimeError(
            errors.get(
                response.status_code,
                f"LLM request failed with status {response.status_code}."
            )
        )



def reset_demo():
    """Reset the mock service and recovered rate-limit counter."""
    global RATE_LIMITS_RECOVERED

    mock_llm.reset()
    RATE_LIMITS_RECOVERED = 0

def test_llm_client():
    global RATE_LIMITS_RECOVERED

    print("\n========== PART D STEP 1: LLM CLIENT TESTS ==========")

    original_post = mock_llm.post

    print("\nTEST 1: Missing authorization")
    reset_demo()

    def missing_auth_post(url, headers=None, json=None):
        return original_post(url, headers={}, json=json)

    mock_llm.post = missing_auth_post

    try:
        call_llm([{"role": "user", "content": "Hello"}])
    except RuntimeError as error:
        print(error)
    finally:
        mock_llm.post = original_post

    print("\nTEST 2: Incorrect URL")
    reset_demo()

    def wrong_url_post(url, headers=None, json=None):
        return original_post(
            "https://wrong-url.example.com",
            headers=headers,
            json=json
        )

    mock_llm.post = wrong_url_post

    try:
        call_llm([{"role": "user", "content": "Hello"}])
    except RuntimeError as error:
        print(error)
    finally:
        mock_llm.post = original_post

    print("\nTEST 3: Short response")
    reset_demo()

    response = call_llm(
        [{"role": "user", "content": "Explain artificial intelligence"}],
        max_tokens=3
    )
    print("Response:", response)

    print("\nTEST 4A: Memory without conversation history")
    reset_demo()

    response = call_llm([
        {"role": "user", "content": "What is my name?"}
    ])
    print("Response:", response)

    print("\nTEST 4B: Memory with conversation history")
    reset_demo()

    response = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"}
    ])
    print("Response:", response)

    print("\nTEST 5: Rate-limit recovery")
    reset_demo()

    successful_requests = 0

    for _ in range(30):
        try:
            call_llm([
                {"role": "user", "content": "Hello"}
            ])
            successful_requests += 1
        except RuntimeError as error:
            print("Request failed:", error)

    print("Successful requests:", successful_requests)
    print("Recovered rate limits:", RATE_LIMITS_RECOVERED)
    print(
        "Total mock API calls:",
        successful_requests + RATE_LIMITS_RECOVERED
    )


if __name__ == "__main__":
    test_llm_client()