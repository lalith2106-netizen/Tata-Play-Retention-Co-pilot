import sqlite3
import pandas as pd
import numpy as np
import joblib
import chromadb
import os
import sys
import time
import json

from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field, ValidationError

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import mock_llm


MODEL = "openai/gpt-4o-mini"
MOCK_URL = mock_llm.URL
RATE_LIMITS_RECOVERED = 0

LABELS = ["billing", "signal", "plan_change", "cancellation"]


# =====================================================
# PART D STEP 1: RELIABLE LLM CLIENT
# =====================================================

def call_llm(messages, max_tokens=300, url=None, headers=None):
    global RATE_LIMITS_RECOVERED

    mode = os.getenv("LLM_MODE", "mock").lower()

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens
    }

    request_url = url or MOCK_URL

    if headers is None:
        if mode == "mock":
            request_headers = {
                "Authorization": "Bearer mock-token",
                "Content-Type": "application/json"
            }
        else:
            api_key = os.getenv("OPENROUTER_API_KEY")

            if not api_key:
                raise RuntimeError("OPENROUTER_API_KEY is not configured.")

            request_headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
    else:
        request_headers = headers

    if mode == "mock":
        post_function = mock_llm.post
    else:
        import requests
        post_function = requests.post

    retries = 0

    while True:
        response = post_function(
            request_url,
            headers=request_headers,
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
                raise RuntimeError("Rate limit exceeded after 3 retries.")

            RATE_LIMITS_RECOVERED += 1
            time.sleep(0.05 * (2 ** retries))
            retries += 1
            continue

        error_messages = {
            400: "Bad request (400): Check the request payload.",
            401: "Unauthorized (401): Missing or invalid API authorization.",
            404: "Not found (404): Check the API endpoint URL."
        }

        message = error_messages.get(
            response.status_code,
            f"LLM request failed with status {response.status_code}."
        )

        raise RuntimeError(message)


def test_llm_client():
    global RATE_LIMITS_RECOVERED

    print("\n========== PART D STEP 1: LLM CLIENT TESTS ==========")

    print("\nTEST 1: Missing authorization header")

    try:
        call_llm(
            [{"role": "user", "content": "Hello"}],
            headers={}
        )
    except RuntimeError as error:
        print(error)

    print("\nTEST 2: Incorrect URL")

    try:
        call_llm(
            [{"role": "user", "content": "Hello"}],
            url="https://wrong-url.example.com"
        )
    except RuntimeError as error:
        print(error)

    print("\nTEST 3: Short response")

    response = call_llm(
        [{"role": "user", "content": "Explain artificial intelligence"}],
        max_tokens=3
    )
    print("Response:", response)

    print("\nTEST 4: Memory test")

    response = call_llm([
        {"role": "system", "content": "My name is Lalith."},
        {"role": "user", "content": "What is my name?"}
    ])

    print("Response:", response)

    print("\nTEST 5: Rate limit test")

    mock_llm.reset()
    RATE_LIMITS_RECOVERED = 0

    successful_requests = 0

    for _ in range(30):
        try:
            call_llm([{"role": "user", "content": "Hello"}])
            successful_requests += 1
        except RuntimeError as error:
            print("Request failed:", error)

    print("Successful requests:", successful_requests)
    print("Recovered rate limits:", RATE_LIMITS_RECOVERED)
    print("Total mock API calls: 33")


