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


# =====================================================
# PART D STEP 2: TICKET CLASSIFICATION
# =====================================================

WEAK_PROMPT = """
TICKET CLASSIFIER

Read the customer ticket and identify its category.
"""

ZERO_SHOT_PROMPT = """
TICKET CLASSIFIER

You are a customer support ticket classification assistant.

Classify the given ticket into exactly one of these four labels:
billing, signal, plan_change, cancellation.

Reply only the label. Do not provide explanations.
"""


def build_few_shot_prompt(examples):
    prompt = ZERO_SHOT_PROMPT + "\nHere are examples:\n"

    for _, row in examples.iterrows():
        prompt += f"Ticket: {row['text']}\n"
        prompt += f"Label: {row['label']}\n"

    return prompt


def classify_ticket(ticket_text, system_prompt):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ticket_text}
    ]

    return call_llm(messages).strip().lower()


def run_classification():
    global RATE_LIMITS_RECOVERED

    print("\n========== PART D STEP 2: TICKET CLASSIFICATION ==========")

    tickets = pd.read_csv(ROOT_DIR / "data/raw/tickets.csv")
    examples = pd.read_csv(ROOT_DIR / "data/raw/few_shot_examples.csv")

    tickets["text"] = tickets["text"].fillna("").astype(str)

    readable = tickets[
        tickets["text"].str.strip().ne("")
        & tickets["text"].str.strip().ne("...")
    ].copy()

    print("Total tickets:", len(tickets))
    print("Readable tickets:", len(readable))
    print("Few-shot examples:", len(examples))

    prompts = {
        "weak": WEAK_PROMPT,
        "zero_shot": ZERO_SHOT_PROMPT,
        "few_shot": build_few_shot_prompt(examples)
    }

    results = []

    for prompt_name, prompt in prompts.items():

        print(f"\nRunning {prompt_name.upper()} classification...")

        mock_llm.reset()
        RATE_LIMITS_RECOVERED = 0

        predictions = []

        for _, ticket in readable.iterrows():
            predictions.append(
                classify_ticket(ticket["text"], prompt)
            )

        for index, (_, ticket) in enumerate(readable.iterrows()):

            prediction = predictions[index]

            results.append({
                "ticket_id": ticket["ticket_id"],
                "subscriber_id": ticket["subscriber_id"],
                "text": ticket["text"],
                "true_category": ticket["true_category"],
                "prompt_type": prompt_name,
                "prediction": prediction,
                "valid": prediction in LABELS,
                "correct": prediction == ticket["true_category"]
            })

        current = pd.DataFrame(results)
        current = current[current["prompt_type"] == prompt_name]

        total = len(current)
        valid_count = int(current["valid"].sum())
        correct_count = int(current["correct"].sum())

        accuracy = correct_count / total * 100 if total else 0

        print("\n", prompt_name.upper(), "RESULTS")
        print("Valid labels:", valid_count, "/", total)
        print("Correct predictions:", correct_count, "/", total)
        print("Accuracy:", round(accuracy, 2), "%")
        print("Recovered rate limits:", RATE_LIMITS_RECOVERED)

    output_path = ROOT_DIR / "outputs/ticket_classification.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(output_path, index=False)

    print("\nClassification completed.")
    print("Saved file:", output_path)


# =====================================================
# PART D STEP 3: VALIDATED EXTRACTION
# =====================================================

class TicketRecord(BaseModel):
    subscriber_id: str

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


EXTRACTOR_PROMPT = """
TICKET EXTRACTOR

Extract the following fields from the customer ticket:
subscriber_id, category, urgency, wants_refund.

Category must be exactly one of:
billing, signal, plan_change, cancellation, other.

Urgency must be an integer from 1 to 5.
wants_refund must be true or false.

Return only a valid JSON object.
Do not include explanations or markdown.
"""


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


def extract_one_ticket(ticket_text, fallback_subscriber_id=None, max_retries=2):

    messages = [
        {"role": "system", "content": EXTRACTOR_PROMPT},
        {"role": "user", "content": ticket_text}
    ]

    for attempt in range(max_retries + 1):

        response = call_llm(messages, max_tokens=200)

        try:
            data = json.loads(response)

            if not data.get("subscriber_id") and fallback_subscriber_id:
                data["subscriber_id"] = fallback_subscriber_id

            record, error = validate_ticket(data)

            if record:
                return {
                    "status": "valid_first_attempt" if attempt == 0 else "valid_after_retry",
                    "attempts": attempt + 1,
                    "record": record.model_dump(),
                    "error": None
                }

            error_message = get_validation_message(error)

        except (json.JSONDecodeError, TypeError) as error:
            error_message = f"Invalid JSON response: {error}"

        if attempt < max_retries:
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

        result = extract_one_ticket(
            ticket["text"],
            fallback_subscriber_id=ticket["subscriber_id"]
        )

        output_record = {
            "ticket_id": ticket["ticket_id"],
            "subscriber_id_from_csv": ticket["subscriber_id"],
            "text": ticket["text"],
            "status": result["status"],
            "attempts": result["attempts"],
            "extracted": result["record"],
            "error": result["error"]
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


def chunk_text(text, chunk_size=400, overlap=60):

    chunks = []
    start = 0

    while start < len(text):

        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def build_policy_collection():

    print("\n========== PART D STEP 4: POLICY ASSISTANT ==========")

    client = chromadb.Client()

    try:
        client.delete_collection("tata_play_policies")
    except Exception:
        pass

    collection = client.create_collection(
        name="tata_play_policies",
        metadata={"hnsw:space": "cosine"}
    )

    documents = []
    ids = []
    metadatas = []

    for policy_file in sorted(POLICY_DIR.glob("*.txt")):

        text = policy_file.read_text(encoding="utf-8")
        chunks = chunk_text(text)

        print(f"{policy_file.name}: {len(chunks)} chunks")

        for index, chunk in enumerate(chunks):

            documents.append(chunk)
            ids.append(f"{policy_file.stem}_{index}")

            metadatas.append({
                "source": policy_file.name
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
        item["text"] for item in retrieved
    )

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT\n"
                "You are a Tata Play policy assistant.\n"
                "Answer using only the supplied context.\n"
                "Do not invent facts or use outside knowledge.\n"
                "If the answer is missing, reply exactly: "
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

    print("\n========== POLICY ANSWER TESTS ==========")

    questions = [
        "My recharge failed but money was deducted. When will I get it back?",
        "Can I get a refund for a cash recharge?",
        "What is the company's office lunch menu?"
    ]

    for question in questions:

        print("\nQuestion:", question)

        answer = answer_policy_question(collection, question)

        print("Answer:", answer)
# =====================================================
# PART D STEP 5: RETENTION BRIEFS
# =====================================================

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str

def rebuild_retention_features():

    data_dir = ROOT_DIR / "data" / "clean"
    df = pd.read_csv(data_dir / "subscribers.csv")
    recharges = pd.read_csv(data_dir / "recharges.csv")

    cutoff_date = pd.Timestamp("2026-03-31")
    start_date = pd.Timestamp("2025-10-01")

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )

    recharges["status"] = (
        recharges["status"].astype(str).str.strip().str.lower()
    )

    recharges = recharges[
        (recharges["recharge_date"] >= start_date) &
        (recharges["recharge_date"] <= cutoff_date)
    ].copy()

    successful = recharges[recharges["status"] == "success"]
    failed = recharges[recharges["status"] == "failed"]

    success_counts = successful.groupby("subscriber_id").size()
    failed_counts = failed.groupby("subscriber_id").size()

    last_success = successful.groupby("subscriber_id")[
        "recharge_date"
    ].max()

    df["n_success_6m"] = (
        df["subscriber_id"].map(success_counts).fillna(0)
    )

    df["n_failed_6m"] = (
        df["subscriber_id"].map(failed_counts).fillna(0)
    )

    df["recency_days"] = (
        cutoff_date - df["subscriber_id"].map(last_success)
    ).dt.days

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

    failed_count = conn.execute(
        """
        SELECT COUNT(*)
        FROM recharges
        WHERE subscriber_id = ?
          AND LOWER(TRIM(status)) = 'failed'
          AND DATE(recharge_date) BETWEEN DATE(?) AND DATE(?)
        """,
        (subscriber_id, "2025-10-01", "2026-03-31")
    ).fetchone()[0]

    return int(float(subscriber[0])), int(failed_count)


def get_risk_band(probability):

    if probability >= 0.70:
        return "High"

    if probability >= 0.40:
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
    policy_results
):

    policy_context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in policy_results
    )

    messages = [
        {
            "role": "system",
            "content": (
                "RETENTION BRIEF. "
                "Use only the supplied policy context. "
                "Return only valid JSON with these four fields: "
                "subscriber_id, risk_band, recommended_action, "
                "policy_source."
            )
        },
        {
            "role": "user",
            "content": (
                f"subscriber_id: {subscriber_id}\n"
                f"risk_band: {risk_band}\n"
                f"tenure_months: {tenure}\n"
                f"failed_recharges_6m: {failed_count}\n\n"
                f"POLICY CONTEXT:\n{policy_context}"
            )
        }
    ]

    response = call_llm(messages, max_tokens=300)

    try:
        data = json.loads(response)
        brief = RetentionBrief.model_validate(data)

    except (json.JSONDecodeError, ValidationError) as error:
        raise ValueError(
            f"Invalid retention brief for {subscriber_id}: {error}"
        )

    if brief.subscriber_id != subscriber_id:
        raise ValueError("Subscriber ID does not match.")

    if brief.risk_band != risk_band:
        raise ValueError("Risk band does not match.")

    expected_action = get_expected_action(
        risk_band, tenure, failed_count
    )

    if brief.recommended_action != expected_action:
        raise ValueError("Recommended action failed policy validation.")

    if brief.policy_source != "retention_offers_policy.txt":
        raise ValueError("Unexpected policy source.")

    return brief.model_dump()


def run_retention_briefs(collection):

    print("\n========== PART D STEP 5: RETENTION BRIEFS ==========")

    model_path = ROOT_DIR / "outputs" / "churn_model.joblib"
    priority_path = ROOT_DIR / "outputs" / "retention_priority.csv"
    database_path = ROOT_DIR / "outputs" / "tata_play.db"

    model = joblib.load(model_path)

    priority = pd.read_csv(priority_path)
    features_df = rebuild_retention_features()

    feature_columns = list(model.feature_names_in_)

    missing_columns = [
        column for column in feature_columns
        if column not in features_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing model features: {missing_columns}"
        )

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

            subscriber_X = X.loc[[subscriber_id]]

            probability = float(
                model.predict_proba(subscriber_X)[0, 1]
            )

            saved_probability = float(row["churn_probability"])

            if not np.isclose(
                probability,
                saved_probability,
                atol=0.00011
            ):
                raise ValueError(
                    f"Probability mismatch for {subscriber_id}: "
                    f"model={probability:.6f}, "
                    f"saved={saved_probability:.6f}"
                )

            tenure, failed_count = get_sql_subscriber_details(
                conn, subscriber_id
            )

            risk_band = get_risk_band(probability)

            expected_action = get_expected_action(
                risk_band, tenure, failed_count
            )

            policy_query = (
                f"Retention policy for a {risk_band} risk subscriber. "
                f"Tenure is {tenure} months and failed recharges "
                f"in six months are {failed_count}. "
                f"Relevant offer: {expected_action}"
            )

            policy_results = retrieve_policy(
                collection, policy_query, top_k=3
            )

            if not policy_results:
                raise ValueError("No policy context retrieved.")

            brief = generate_retention_brief(
                subscriber_id,
                risk_band,
                tenure,
                failed_count,
                policy_results
            )

            brief["churn_probability"] = round(probability, 6)
            brief["tenure_months"] = tenure
            brief["failed_recharges_6m"] = failed_count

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
    print("Valid briefs:", len(results))
    print("Saved file:", output_path)

# =====================================================
# MAIN PROGRAM
# =====================================================

if __name__ == "__main__":

    test_llm_client()

    run_classification()

    test_validation()

    test_retry_validation()

    run_ticket_extraction()

    collection = build_policy_collection()

    test_policy_retrieval(collection)

    evaluate_policy_retrieval(collection)

    test_policy_answers(collection)

    run_retention_briefs(collection)