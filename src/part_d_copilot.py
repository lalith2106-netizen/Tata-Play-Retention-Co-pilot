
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
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field, ValidationError
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from feature_engineering import build_recharge_features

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



# =====================================================
# PART D STEP 2: TICKET CLASSIFICATION
# =====================================================

WEAK_PROMPT = """
TICKET CLASSIFIER. Classify the ticket.
"""

ZERO_SHOT_PROMPT = """
TICKET CLASSIFIER

You are a customer support ticket classification assistant.

Classify the customer ticket into exactly one of these four labels:
billing, signal, plan_change, cancellation.

Reply with only the label.
Do not create or use any new labels.
"""


def build_few_shot_prompt(examples):
    """Build a few-shot classification prompt using 13 examples."""

    examples_text = []

    for _, row in examples.iterrows():
        examples_text.append(
            f"Ticket: {row['text']}\nLabel: {row['label']}"
        )

    return ZERO_SHOT_PROMPT + "\n\nExamples:\n" + "\n\n".join(examples_text)


def prompt_value_to_llm(prompt_value):
    """Convert LangChain messages into the format accepted by call_llm."""
    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = []

    for message in prompt_value.to_messages():
        messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    return call_llm(messages)


def build_classifier_chain(system_prompt):
    """Create a LangChain classification chain for one system prompt."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket_text}")
    ])

    return prompt | prompt_value_to_llm | StrOutputParser()


def run_classification():
    """Run weak, zero-shot and few-shot classification on readable tickets."""
    global RATE_LIMITS_RECOVERED

    print("\n========== PART D STEP 2: TICKET CLASSIFICATION ==========")

    tickets_path = ROOT_DIR / "data" / "raw" / "tickets.csv"
    examples_path = ROOT_DIR / "data" / "raw" / "few_shot_examples.csv"

    tickets = pd.read_csv(tickets_path)
    examples = pd.read_csv(examples_path)

    tickets["text"] = tickets["text"].fillna("").astype(str)

    readable = tickets[
        tickets["text"].str.strip().ne("")
        & tickets["text"].str.strip().ne("...")
    ].copy()

    if len(readable) != 146:
        raise ValueError(
            f"Expected 146 readable tickets, found {len(readable)}."
        )

    if len(examples) != 13:
        raise ValueError(
            f"Expected 13 few-shot examples, found {len(examples)}."
        )

    prompts = {
        "weak": WEAK_PROMPT,
        "zero_shot": ZERO_SHOT_PROMPT,
        "few_shot": build_few_shot_prompt(examples)
    }

    predictions = {}
    summaries = {}

    for prompt_name, system_prompt in prompts.items():

        print(f"\nRunning {prompt_name.upper()} classification...")

        mock_llm.reset()
        RATE_LIMITS_RECOVERED = 0

        chain = build_classifier_chain(system_prompt)
        current_predictions = []

        for _, ticket in readable.iterrows():
            prediction = chain.invoke({
                "ticket_text": ticket["text"]
            })

            current_predictions.append(
                prediction.strip().lower()
            )

        predictions[prompt_name] = current_predictions

        total = len(readable)

        valid_count = sum(
            prediction in LABELS
            for prediction in current_predictions
        )

        correct_count = sum(
            prediction == true_label
            for prediction, true_label in zip(
                current_predictions,
                readable["true_category"]
            )
        )

        accuracy = correct_count / total * 100

        summaries[prompt_name] = {
            "valid": valid_count,
            "correct": correct_count,
            "accuracy": accuracy,
            "rate_limits": RATE_LIMITS_RECOVERED
        }

        print("Valid labels:", valid_count, "/", total)
        print("Correct predictions:", correct_count, "/", total)
        print("Accuracy:", round(accuracy, 2), "%")
        print("Recovered rate limits:", RATE_LIMITS_RECOVERED)

    output = pd.DataFrame({
        "ticket_id": readable["ticket_id"].values,
        "true_category": readable["true_category"].values,
        "zero_shot": predictions["zero_shot"],
        "few_shot": predictions["few_shot"]
    })

    output_path = ROOT_DIR / "outputs" / "ticket_classification.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output.to_csv(output_path, index=False)

    wrong = output[
        output["few_shot"] != output["true_category"]
    ].copy()

    print("\nFOUR FEW-SHOT CLASSIFICATION ERRORS")
    print(
        wrong[
            ["ticket_id", "true_category", "few_shot"]
        ].to_string(index=False)
    )

    print("\nCLASSIFICATION SUMMARY")
    for name, result in summaries.items():
        print(
            name,
            "valid =", result["valid"],
            "correct =", result["correct"],
            "accuracy =", round(result["accuracy"], 2),
            "rate limits =", result["rate_limits"]
        )

    print("\nSaved:", output_path)

    return summaries, wrong



# =====================================================
# PART D STEP 3: VALIDATED EXTRACTION
# =====================================================

class TicketRecord(BaseModel):
    subscriber_id: str | None = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


parser = PydanticOutputParser(
    pydantic_object=TicketRecord
)

extractor_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
TICKET EXTRACTOR

Extract these fields from the customer ticket:
subscriber_id, category, urgency, wants_refund.

Category must be one of:
billing, signal, plan_change, cancellation, other.

Urgency must be an integer from 1 to 5.
wants_refund must be true or false.

{format_instructions}
"""
    ),
    ("human", "{ticket_text}")
]).partial(
    format_instructions=parser.get_format_instructions()
)


def validate_ticket(data):
    try:
        record = TicketRecord(**data)
        return record, None

    except ValidationError as error:
        return None, error


def get_validation_message(error):
    if isinstance(error, ValidationError):
        details = []

        for item in error.errors():
            field = ".".join(str(part) for part in item["loc"])
            details.append(f"{field}: {item['msg']}")

        return "; ".join(details)

    return str(error)


def extract_one_ticket(ticket_text, max_retries=2):
    prompt_messages = extractor_prompt.format_messages(
        ticket_text=ticket_text
    )

    messages = [
        {
            "role": "system",
            "content": prompt_messages[0].content
        },
        {
            "role": "user",
            "content": prompt_messages[1].content
        }
    ]

    for attempt in range(max_retries + 1):
        response = call_llm(messages, max_tokens=200)

        try:
            record = parser.parse(response)

            return {
                "status": (
                    "valid_first_attempt"
                    if attempt == 0
                    else "valid_after_retry"
                ),
                "attempts": attempt + 1,
                "record": record.model_dump(),
                "error": None
            }

        except Exception as error:
            error_message = str(error)

            if attempt < max_retries:
                messages.append({
                    "role": "assistant",
                    "content": response
                })

                messages.append({
                    "role": "user",
                    "content": "VALIDATION ERROR: " + error_message
                })

    return {
        "status": "manual_review",
        "attempts": max_retries + 1,
        "record": None,
        "error": error_message
    }


def run_ticket_extraction():

    global RATE_LIMITS_RECOVERED

    print("\n========== PART D STEP 3: ACTUAL TICKET EXTRACTION ==========")

    tickets_path = ROOT_DIR / "data/raw/tickets.csv"
    tickets = pd.read_csv(tickets_path)

    tickets["text"] = tickets["text"].fillna("").astype(str)

    readable = tickets[
        tickets["text"].str.strip().ne("")
        & tickets["text"].str.strip().ne("...")
    ].copy()

    mock_llm.reset()
    RATE_LIMITS_RECOVERED = 0

    output_path = ROOT_DIR / "outputs/ticket_extractions.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []

    for index, (_, ticket) in enumerate(tickets.iterrows(), start=1):

        result = extract_one_ticket(ticket["text"])

        output_record = {
        "ticket_id": ticket["ticket_id"],
        "status": result["status"],
        "attempts": result["attempts"],
        "record": result["record"]
        }

        results.append(output_record)

        if index % 25 == 0:
            print(f"Processed {index}/{len(tickets)} tickets")

    with open(output_path, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    first_valid = sum(
        r["status"] == "valid_first_attempt" for r in results
    )

    retry_valid = sum(
        r["status"] == "valid_after_retry" for r in results
    )

    manual_review = sum(
        r["status"] == "manual_review" for r in results
    )

    print("\nEXTRACTION RESULTS")
    print("Total tickets:", len(tickets))
    print("Readable tickets:", len(readable))
    print("Valid first attempt:", first_valid)
    print("Valid after retry:", retry_valid)
    print("Manual review:", manual_review)
    print("Recovered rate limits:", RATE_LIMITS_RECOVERED)
    print("Total processed:", len(results))
    print("\nSaved:", output_path)


# =====================================================
# HANDMADE VALIDATION TESTS
# =====================================================

def test_validation():

    print("\n========== HANDMADE VALIDATION TESTS ==========")

    test_cases = [
        {
            "subscriber_id": "TP02169",
            "category": "billing",
            "urgency": "3",
            "wants_refund": True
        },
        {
            "subscriber_id": "TP01419",
            "category": "billing",
            "urgency": 9,
            "wants_refund": True
        },
        {
            "subscriber_id": "TP01825",
            "category": "refund",
            "urgency": 4,
            "wants_refund": False
        }
    ]

    for index, data in enumerate(test_cases, start=1):

        print(f"\nTEST {index}")

        record, error = validate_ticket(data)

        if record:
            print("Validation successful")
            print("Urgency:", record.urgency)
            print("Urgency type:", type(record.urgency).__name__)
        else:
            print("Validation failed")

            for item in error.errors():
                print("Field:", ".".join(map(str, item["loc"])))
                print("Error type:", item["type"])


def test_retry_validation():

    print("\n========== RETRY VALIDATION TEST ==========")

    sample = {
        "subscriber_id": "TP02169",
        "category": "refund",
        "urgency": 9,
        "wants_refund": True
    }

    record = None

    for attempt in range(3):

        record, error = validate_ticket(sample)

        if record:
            print("Validation successful")
            break

        if attempt < 2:
            print("VALIDATION ERROR:")
            print(get_validation_message(error))

    if record:
        print(record.model_dump())
    else:
        print("Final status: manual_review")


# =====================================================
# PART D STEP 4: POLICY ASSISTANT
# =====================================================

POLICY_DIR = ROOT_DIR / "data/policies"

REJECTION_THRESHOLD = 0.32

FALLBACK_RESPONSE = "I don't have enough information to answer that."

POLICY_EVAL = [
    ("How can a subscriber request account closure?", "cancellation_policy.txt"),
    ("How many days to return the set top box after closure?", "cancellation_policy.txt"),
    ("Can a closed account be reopened with the same subscriber ID?", "cancellation_policy.txt"),

    ("When does a plan downgrade take effect?", "plan_change_policy.txt"),
    ("How much does an add-on pack cost per month?", "plan_change_policy.txt"),
    ("What is the charge for an HD box swap on a non-Premium plan?", "plan_change_policy.txt"),

    ("My recharge failed but money was deducted. When will I get it back?", "recharge_and_refund_policy.txt"),
    ("Can a wrong-ID recharge be transferred?", "recharge_and_refund_policy.txt"),
    ("How are duplicate recharges refunded?", "recharge_and_refund_policy.txt"),

    ("What offer is available to a High risk subscriber with 15 months tenure?", "retention_offers_policy.txt"),
    ("What happens when a High risk subscriber has three failed recharges?", "retention_offers_policy.txt"),

    ("How quickly should a technician visit a Premium subscriber with signal problems?", "technical_support_policy.txt"),

    ("Who won the latest cricket final?", None),
    ("How do I prepare paneer butter masala?", None),
    ("Does Tata Play provide a student discount?", None),
    ("What are the international roaming charges?", None)
]



def chunk_text(text, size=400, overlap=60):
    """Split text into fixed-size character chunks with overlap."""

    chunks = []
    start = 0

    while start + overlap < len(text):
        chunk = text[start:start + size]
        chunks.append(chunk)
        start += size - overlap

    return chunks




def build_policy_collection(size=400, overlap=60, collection_name="tata_play_policies"):

    print("\n========== PART D STEP 4: POLICY ASSISTANT ==========")

    client = chromadb.Client()

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function
    )

    documents = []
    ids = []
    metadatas = []

    for policy_file in sorted(POLICY_DIR.glob("*.txt")):

        text = policy_file.read_text(encoding="utf-8")
        chunks = chunk_text(text, size=size, overlap=overlap)


        print(f"{policy_file.name}: {len(chunks)} chunks")

        for index, chunk in enumerate(chunks):

            documents.append(chunk)
            ids.append(f"{policy_file.stem}_{index}")

            metadatas.append({
                "source": policy_file.name,
                "chunk_index": index
            })

    if documents:
        collection.add(
            documents=documents,
            ids=ids,
            metadatas=metadatas
        )

    print("\nTotal policy chunks:", len(documents))
    print("ChromaDB collection created successfully.")

    return collection



def compare_chunk_sizes():

    print("\n========== CHUNK SIZE RETRIEVAL COMPARISON ==========")

    collection_200 = build_policy_collection(
        size=200,
        overlap=30,
        collection_name="tata_play_policies_200_30"
    )

    print("\nEvaluating 200/30 configuration:")
    run_rag_evaluation(collection_200)



def retrieve_policy(collection, question, top_k=3):

    results = collection.query(
        query_texts=[question],
        n_results=min(top_k, collection.count())
    )

    retrieved = []

    for index in range(len(results["documents"][0])):

        distance = results["distances"][0][index]
        similarity = 1 - distance

        retrieved.append({
            "text": results["documents"][0][index],
            "source": results["metadatas"][0][index]["source"],
            "similarity": similarity
        })

    return retrieved

def keyword_baseline(question):

    import re
    from mock_llm import STOP

    question_words = set(re.findall(r"[a-z]+", question.lower()))
    question_words -= STOP

    scores = {}

    for policy_file in sorted(POLICY_DIR.glob("*.txt")):

        text = policy_file.read_text(encoding="utf-8").lower()
        policy_words = set(re.findall(r"[a-z]+", text))
        policy_words -= STOP

        scores[policy_file.name] = len(
            question_words.intersection(policy_words)
        )

    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    return ranked

def run_rag_evaluation(collection):

    
    print("\n========== RAG RETRIEVAL EVALUATION ==========")

    semantic_top1 = 0
    semantic_top3 = 0
    keyword_top1 = 0

    answerable_count = 0

    for question, expected_file in POLICY_EVAL:

        if expected_file is None:
            continue

        answerable_count += 1

        semantic_results = retrieve_policy(
            collection,
            question,
            top_k=3
        )

        semantic_sources = [
            item["source"] for item in semantic_results
        ]

        keyword_results = keyword_baseline(question)

        keyword_sources = [
            item[0] for item in keyword_results
        ]

        if semantic_sources and semantic_sources[0] == expected_file:
            semantic_top1 += 1

        if expected_file in semantic_sources:
            semantic_top3 += 1

        if keyword_sources and keyword_sources[0] == expected_file:
            keyword_top1 += 1

        similarity = (
            semantic_results[0]["similarity"]
            if semantic_results else 0
        )

        print(
            f"\nQuestion: {question}"
            f"\nExpected: {expected_file}"
            f"\nSemantic top-1: {semantic_sources[0] if semantic_sources else 'None'}"
            f"\nKeyword top-1: {keyword_sources[0] if keyword_sources else 'None'}"
            f"\nSimilarity: {similarity:.3f}"
        )

    print("\n========== FINAL SCORES ==========")

    print(
        f"Semantic top-1: {semantic_top1}/{answerable_count}"
    )

    print(
        f"Semantic top-3: {semantic_top3}/{answerable_count}"
    )

    print(
        f"Keyword top-1: {keyword_top1}/{answerable_count}"
    )

def test_policy_retrieval(collection):

    print("\n========== POLICY RETRIEVAL TEST ==========")

    question = (
        "My top-up money was deducted but the recharge "
        "did not go through. When will I get it back?"
    )

    results = retrieve_policy(collection, question)

    for index, item in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("Source:", item["source"])
        print("Similarity:", round(item["similarity"], 3))
        print("Content:", item["text"][:200])


def evaluate_policy_retrieval(collection):

    print("\n========== POLICY RETRIEVAL EVALUATION ==========")

    eval_path = ROOT_DIR / "data/raw/policy_eval.csv"
    evaluation = pd.read_csv(eval_path)

    results = []

    for _, row in evaluation.iterrows():

        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = str(row["expected_fact"])

        retrieved = retrieve_policy(collection, question, top_k=3)

        top1 = retrieved[0]

        retrieved_files = [
            item["source"] for item in retrieved
        ]

        retrieved_text = " ".join(
            item["text"] for item in retrieved
        )

        correct_top1 = top1["source"] == expected_file
        correct_top3 = expected_file in retrieved_files

        fact_found = expected_fact.lower() in retrieved_text.lower()

        results.append({
            "question": question,
            "expected_file": expected_file,
            "expected_fact": expected_fact,
            "retrieved_file": top1["source"],
            "top1_similarity": round(top1["similarity"], 3),
            "correct_top1": correct_top1,
            "correct_top3": correct_top3,
            "fact_found_in_top3": fact_found
        })

        print("\nQuestion:", question)
        print("Expected file:", expected_file)
        print("Retrieved file:", top1["source"])
        print("Top-1 similarity:", round(top1["similarity"], 3))
        print("Correct in top 3:", correct_top3)
        print("Expected fact found:", fact_found)

    result_df = pd.DataFrame(results)

    output_path = ROOT_DIR / "outputs/rag_eval.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result_df.to_csv(output_path, index=False)

    print("\n========== EVALUATION SUMMARY ==========")
    print("Total questions:", len(result_df))
    print("Correct top-1:", int(result_df["correct_top1"].sum()))
    print("Correct top-3:", int(result_df["correct_top3"].sum()))
    print(
        "Expected facts found:",
        int(result_df["fact_found_in_top3"].sum())
    )

    print("\nSimilarity scores:")

    print(
        result_df[
            ["question", "top1_similarity", "correct_top3"]
        ].to_string(index=False)
    )

    print("\nSaved:", output_path)



def answer_policy_question(collection, question):

    retrieved = retrieve_policy(collection, question, top_k=3)

    if not retrieved:
        return FALLBACK_RESPONSE

    best_similarity = retrieved[0]["similarity"]

    print("\nDEBUG: Policy answer retrieval")

    for item in retrieved:
        print("Source:", item["source"])
        print("Similarity:", round(item["similarity"], 3))

    print("Best similarity:", round(best_similarity, 3))
    print("Rejection threshold:", REJECTION_THRESHOLD)

    if best_similarity < REJECTION_THRESHOLD:
        return FALLBACK_RESPONSE

    context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in retrieved
    )

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT\n"
                "Answer the user's question using only the supplied policy context.\n"
                "Read all supplied context carefully before answering.\n"
                "If an exact policy rule answers the question, state that rule clearly.\n"
                "For failed online recharges where money was debited, "
                "check the refund rule in the recharge policy.\n"
                "Do not confuse online recharge refunds with cash recharge refunds.\n"
                "Do not invent facts or use outside knowledge.\n"
                "If the answer is not present in the context, reply exactly: "
                + FALLBACK_RESPONSE
            )
        },
        {
            "role": "user",
            "content": (
                "CONTEXT:\n"
                + context
                + "\n\nQUESTION:\n"
                + question
            )
        }
    ]

    return call_llm(messages, max_tokens=200).strip()


# IMPORTANT: This function must be at the top level.
# It must NOT be indented inside answer_policy_question().


def test_policy_answers(collection):

    import csv

    print("\n========== POLICY ANSWER TESTS ==========")

    output_rows = []

    for question, expected_file in POLICY_EVAL:

        retrieved = retrieve_policy(
            collection,
            question,
            top_k=3
        )

        top1_source = (
            retrieved[0]["source"] if retrieved else ""
        )

        top1_similarity = (
            round(retrieved[0]["similarity"], 3)
            if retrieved else 0
        )

        retrieved_sources = [
            item["source"] for item in retrieved
        ]

        hit_at_3 = (
            expected_file in retrieved_sources
            if expected_file else False
        )

        grounded_answer = answer_policy_question(
            collection,
            question
        )

        ungrounded_messages = [
            {
                "role": "system",
                "content": "POLICY ASSISTANT. Answer the question."
            },
            {
                "role": "user",
                "content": question
            }
        ]

        ungrounded_answer = call_llm(
            ungrounded_messages,
            max_tokens=200
        ).strip()

        output_rows.append({
            "question": question,
            "expected_file": expected_file or "",
            "top1_source": top1_source,
            "top1_similarity": top1_similarity,
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer
        })

        print("\nQuestion:", question)
        print("Expected:", expected_file)
        print("Grounded:", grounded_answer)
        print("Ungrounded:", ungrounded_answer)

    output_file = ROOT_DIR / "outputs" / "policy_rag_evaluation.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question",
                "expected_file",
                "top1_source",
                "top1_similarity",
                "hit_at_3",
                "grounded_answer",
                "ungrounded_answer"
            ]
        )

        writer.writeheader()
        writer.writerows(output_rows)

    print("\nTotal questions:", len(output_rows))
    print("Saved:", output_file)

# =====================================================
# PART D STEP 5: RETENTION BRIEFS
# =====================================================

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    segment: str
    recommended_action: str
    policy_source: str


def rebuild_retention_features():

    data_dir = ROOT_DIR / "data" / "clean"

    df = pd.read_csv(data_dir / "subscribers.csv")
    recharges = pd.read_csv(data_dir / "recharges.csv")

    df = build_recharge_features(
        df,
        recharges,
        pd.Timestamp("2026-03-31")
    )

    numeric_columns = [
        "tenure_months",
        "age",
        "add_on_count",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
        "closure_request_logged",
        "next_cycle_recharge_inr"
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = df[column].replace({
                "Yes": 1, "No": 0,
                "yes": 1, "no": 0,
                "True": 1, "False": 0,
                True: 1, False: 0
            })

            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

    return df



def get_sql_subscriber_details(conn, subscriber_id):

    cutoff_date = "2026-03-31"
    start_date = "2025-10-01"

    subscriber = conn.execute(
        """
        SELECT tenure_months
        FROM subscribers
        WHERE subscriber_id = ?
        """,
        (subscriber_id,)
    ).fetchone()

    if subscriber is None:
        raise ValueError(
            f"Subscriber {subscriber_id} not found in database."
        )

    recharge_features = conn.execute(
        """
        SELECT
            SUM(
                CASE WHEN LOWER(TRIM(status)) = 'success'
                THEN 1 ELSE 0 END
            ),
            SUM(
                CASE WHEN LOWER(TRIM(status)) = 'failed'
                THEN 1 ELSE 0 END
            ),
            CAST(
                julianday(?) -
                julianday(
                    MAX(
                        CASE WHEN LOWER(TRIM(status)) = 'success'
                        THEN DATE(recharge_date)
                        END
                    )
                )
                AS INTEGER
            )
        FROM recharges
        WHERE subscriber_id = ?
          AND DATE(recharge_date) BETWEEN DATE(?) AND DATE(?)
        """,
        (cutoff_date, subscriber_id, start_date, cutoff_date)
    ).fetchone()

    success_count = int(recharge_features[0] or 0)
    failed_count = int(recharge_features[1] or 0)
    recency_days = recharge_features[2]

    return (
        int(float(subscriber[0])),
        success_count,
        failed_count,
        recency_days
    )


def get_risk_band(probability):
    """Assign a risk band based on churn probability."""

    if probability >= 0.40:
        return "High"

    if probability >= 0.20:
        return "Medium"

    return "Low"


def get_expected_action(risk_band, tenure, failed_count):

    if risk_band == "High" and failed_count >= 3:
        return (
            "Offer an auto-renew setup call and a 7 day grace extension."
        )

    if risk_band == "High" and tenure >= 12:
        return (
            "Offer a loyalty discount of 15 percent on the next three recharges."
        )

    if risk_band == "High":
        return "Offer a free add-on pack for 2 months."

    return "No retention offer applies; keep monitoring the account."


def generate_retention_brief(
    subscriber_id,
    risk_band,
    tenure,
    failed_count,
    segment_name,
    policy_results
):

    parser = PydanticOutputParser(
        pydantic_object=RetentionBrief
    )

    policy_context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in policy_results
    )

    messages = [
        {
            "role": "system",
            "content": (
                "RETENTION BRIEF\n"
                "You are a Tata Play retention assistant.\n"
                "Use only the supplied policy context.\n"
                "Return valid JSON only.\n"
                "Do not invent policy rules or offers.\n\n"
                + parser.get_format_instructions()
            )
        },
        {
            "role": "user",
            "content": (
                f"subscriber_id: {subscriber_id}\n"
                f"risk_band: {risk_band}\n"
                f"tenure_months: {tenure}\n"
                f"failed_recharges_6m: {failed_count}\n"
                f"segment: {segment_name}\n\n"
                f"POLICY CONTEXT:\n{policy_context}"
            )
        }
    ]

    for attempt in range(3):

        response = call_llm(
            messages,
            max_tokens=300
        ).strip()

        print(messages[-1]["content"])

        try:
            brief_data = json.loads(response)
            brief_data["segment"] = segment_name

            brief = RetentionBrief.model_validate(brief_data)

            if brief.subscriber_id != subscriber_id:
                raise ValueError("Subscriber ID does not match.")

            if brief.risk_band != risk_band:
                raise ValueError("Risk band does not match.")
            if brief.segment != segment_name:
                raise ValueError("Subscriber segment does not match.")
            

            expected_action = get_expected_action(
                risk_band, tenure, failed_count
            )

            if brief.recommended_action != expected_action:
                raise ValueError(
                    "Recommended action failed policy validation."
                )

            if brief.policy_source != "retention_offers_policy.txt":
                raise ValueError("Unexpected policy source.")

            return brief.model_dump(), attempt + 1

        except Exception as error:

            if attempt == 2:
                raise ValueError(
                    f"Invalid retention brief for {subscriber_id}: {error}"
                )

            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": (
                    f"VALIDATION ERROR: {error}\n"
                    "Return a corrected JSON response only."
                )
            })

    raise ValueError("Retention brief generation failed.")



def run_retention_briefs(collection):

    print("\n========== PART D STEP 5: RETENTION BRIEFS ==========")

    model_path = ROOT_DIR / "outputs" / "churn_model.joblib"
    priority_path = ROOT_DIR / "outputs" / "retention_priority.csv"
    database_path = ROOT_DIR / "outputs" / "tata_play.db"

    model = joblib.load(model_path)
    priority = pd.read_csv(priority_path)
    features_df = rebuild_retention_features()

    segments_path = ROOT_DIR / "outputs" / "segments.csv"
    segments_df = pd.read_csv(segments_path)

    segment_lookup = segments_df.set_index(
        "subscriber_id"
    )["segment_name"].to_dict()

    feature_columns = list(model.feature_names_in_)

    missing_columns = [
        column for column in feature_columns
        if column not in features_df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing model features: {missing_columns}")

    feature_data = features_df.set_index("subscriber_id")
    X = feature_data[feature_columns]

    conn = sqlite3.connect(database_path)
    results = []

    try:
        for _, row in priority.iterrows():

            subscriber_id = str(row["subscriber_id"])
            print(f"\nProcessing {subscriber_id}...")

            if subscriber_id not in X.index:
                raise ValueError(
                    f"{subscriber_id} not found in clean subscriber data."
                )
            tenure, success_count, failed_count, recency_days = get_sql_subscriber_details(
                conn, subscriber_id
            )

            subscriber_X = X.loc[[subscriber_id]].copy()

            subscriber_X.loc[:, "tenure_months"] = tenure
            subscriber_X.loc[:, "n_success_6m"] = success_count
            subscriber_X.loc[:, "n_failed_6m"] = failed_count
            subscriber_X.loc[:, "recency_days"] = (
                np.nan if recency_days is None else recency_days
            )

            probability = float(
                model.predict_proba(subscriber_X)[0, 1]
            )

            saved_probability = float(row["churn_probability"])

            if not np.isclose(probability, saved_probability, atol=0.00011):
                raise ValueError(
                    f"Probability mismatch for {subscriber_id}"
                )

            risk_band = get_risk_band(probability)
            segment_name = segment_lookup.get(subscriber_id)

            if segment_name is None:
                raise ValueError(
                    f"Segment not found for {subscriber_id}"
                )

            policy_query = (
                f"retention offer for a {risk_band} risk subscriber "
                f"with {tenure} months tenure and "
                f"{failed_count} failed recharges"
            )

            policy_results = retrieve_policy(
                collection, policy_query, top_k=3
            )

            if not policy_results:
                raise ValueError("No policy context retrieved.")

            brief, attempts = generate_retention_brief(
                subscriber_id,
                risk_band,
                tenure,
                failed_count,
                segment_name,
                policy_results
            )

            brief["status"] = "valid"
            brief["attempts"] = attempts

            results.append(brief)

            print("Risk band:", risk_band)
            print("Churn probability:", round(probability, 4))
            print("Failed recharges:", failed_count)
            print("Recommended action:", brief["recommended_action"])
            print("Policy source:", brief["policy_source"])

    finally:
        conn.close()

    output_path = ROOT_DIR / "outputs" / "retention_briefs.jsonl"

    with open(output_path, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print("\nRETENTION BRIEF SUMMARY")

    print("Total subscribers:", len(results))
    print("Valid briefs:", sum(
        1 for result in results if result["status"] == "valid"
    ))

    print("\nRisk Band Counts:")
    print(pd.Series(
        [result["risk_band"] for result in results]
    ).value_counts())

    print("\nRecommended Action Counts:")
    print(pd.Series(
        [result["recommended_action"] for result in results]
    ).value_counts())

    print("Saved file:", output_path)

# =====================================================
# MAIN PROGRAM
# =====================================================

if __name__ == "__main__":

    test_llm_client()

    run_classification()

    test_validation()

    test_retry_validation()

    compare_chunk_sizes()
    run_ticket_extraction()

    collection = build_policy_collection()

    test_policy_retrieval(collection)

   
    run_rag_evaluation(collection)

    evaluate_policy_retrieval(collection)

    test_policy_answers(collection)

    run_retention_briefs(collection)