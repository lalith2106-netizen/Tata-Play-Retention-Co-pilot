# Tata Play Retention Co-pilot

An AI/ML-based customer retention project that analyzes subscriber data, predicts churn risk, classifies customer support tickets, retrieves company policies, and generates personalized retention recommendations.

## Overview

Customer churn is a major challenge for subscription-based businesses. This project combines machine learning, data analysis, ticket processing, and policy retrieval to identify subscribers who may leave a service and recommend suitable retention actions.

The project covers:

- Data cleaning and database preparation.
- Churn prediction using Logistic Regression.
- Customer segmentation using K-Means clustering.
- Revenue-at-risk analysis.
- Support ticket classification using different prompting strategies.
- Structured ticket information extraction with Pydantic.
- Policy retrieval using ChromaDB.
- Automated retention brief generation.

### Technologies Used

- Python 3.12
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- SQLite
- Pydantic
- ChromaDB
- Joblib
- VS Code

### Project Structure

```text
Tata-Play-Retention-Co-pilot/
│
├── data/
│   ├── raw/
│   ├── clean/
│   └── policies/
│
├── outputs/
│   ├── tata_play.db
│   ├── churn_model.joblib
│   ├── test_scores.csv
│   ├── retention_priority.csv
│   ├── ticket_classification.csv
│   ├── ticket_extractions.jsonl
│   ├── rag_eval.csv
│   └── retention_briefs.jsonl
│
├── sql/
│   └── queries.sql
│
├── src/
│   ├── part_a_data.py
│   ├── part_b_churn.py
│   ├── part_c_segmentation.py
│   ├── part_d_copilot.py
│   ├── llm_client.py
│   └── copilot.py
│
├── generate_data.py
├── mock_llm.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproduce

### Requirements

- Python 3.12 or compatible Python version.
- VS Code or another Python editor.
- Git.
- Required Python packages listed in `requirements.txt`.

### Setup

1. Open the project folder in VS Code.
2. Open the terminal in the project root directory.
3. Create a virtual environment:

```powershell
python -m venv .venv
```

4. Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

5. Install the dependencies:

```powershell
pip install -r requirements.txt
```

### Run the Project

Run the project stages in order so that the required datasets, database, and saved model are generated before Part D.

```powershell
python generate_data.py
python src/part_a_data.py
python src/part_b_churn.py
python src/part_c_segmentation.py
python src/part_d_copilot.py
```

The Part D workflow uses the supplied mock LLM by default. It does not require a live API key for the mock tests.

## Part A — Data Preparation and Database Design

### 1. Data Audit

Part A focuses on auditing, cleaning and storing subscriber, recharge and plan datasets.

**Subscribers dataset**
- Original records: 2,415
- Exact duplicate rows: 15
- Distinct subscriber IDs: 2,400
- Missing age values: 99
- Missing payment mode values: 116
- Missing next-cycle recharge values: 516

**Recharges dataset**
- Original records: 13,055
- Exact duplicate rows: 60
- Distinct recharge IDs: 12,995
- Invalid amount formats: 366
- Subscriber IDs not found in subscribers: 10

**Plans dataset**
- Original records: 6
- Exact duplicate rows: 0

### 2. Data Cleaning

The following cleaning operations were performed:

- Removed exact duplicate subscriber and recharge records.
- Standardized city names into seven cities: Mumbai, Delhi, Chennai, Bengaluru, Hyderabad, Pune and Kolkata.
- Standardized auto-renew values into Yes and No.
- Converted invalid ages outside the 10–100 range into missing values.
- Removed recharge records belonging to unknown subscribers.
- Converted recharge amounts into numeric values and rebuilt invalid amounts using the subscriber's monthly recharge value.
- Converted recharge statuses into lowercase.
- Converted recharge dates into datetime format.
- Preserved genuine missing values instead of filling them with artificial values.
- Copied the plans dataset without modification.

### 3. Cleaned Dataset Results

| Dataset | Final records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

**City distribution**

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

**Auto-renew distribution**
- No: 1,355
- Yes: 1,045

Remaining missing values:
- Age: 104
- Payment mode: 114

Recharge status distribution:
- Success: 11,442
- Failed: 1,422
- Pending: 121

### 4. Database Design

The cleaned datasets were stored in an SQLite database using Python's `sqlite3` library and Pandas `to_sql()` method.

Database location:

`data/tataplay.db`

The database contains three tables:
- subscribers
- recharges
- plans

Cleaned CSV files were saved in `data/clean/`.

### 5. SQL Analysis

Four SQL queries were created in `sql/queries.sql` and executed against the SQLite database.

**Q1. Successful Recharge Revenue by Plan**

Used INNER JOIN to calculate total revenue, average recharge amount and distinct subscribers for each plan.

| Plan | Revenue (INR) |
|---|---:|
| Premium | 1,471,199 |
| Standard | 1,323,622 |
| Standard HD | 1,283,471 |
| Premium Plus | 1,262,398 |
| Basic | 782,554 |
| Basic Lite | 334,329 |

**Q2. Subscribers Without Successful Recharges**

Used LEFT JOIN to identify subscribers who never completed a successful recharge.

Result: 76 subscribers.

**Q3. City-wise Subscriber Spending Ranking**

Used three SQL window functions:
- RANK(): assigns the same rank to tied values and skips the next rank.
- DENSE_RANK(): assigns the same rank to tied values without skipping ranks.
- ROW_NUMBER(): assigns a unique row number, using subscriber ID to break ties.

Result: 2,324 subscribers ranked.

**Q4. Running Recharge Total**

Used the SUM() window function to calculate the running total of successful recharges for subscriber TP00010.

Result:
- Successful recharges: 5
- Amount per recharge: INR 498
- Final running total: INR 2,490

### 6. Outcome

Part A established a cleaned and structured data foundation for the remaining project tasks, including churn prediction, customer segmentation, policy retrieval and retention recommendations.

## Part B — Churn Prediction

### Overview

Part B develops a machine learning model to predict whether a subscriber is likely to leave Tata Play.

The target variable is `churned`. The model uses subscriber details, recharge history, payment information, and customer support activity.

### Data Preparation and Feature Engineering

- Created recharge features using data up to March 31, 2026.
- Generated successful recharge count, failed recharge count, and recharge recency.
- Handled subscribers without recharge history.
- Excluded `closure_request_logged` and `next_cycle_recharge_inr` to prevent data leakage.
- Split the data into training (1,440), validation (480), and testing (480).

### Model Development

Two machine learning models were tuned:

- Logistic Regression
- Random Forest

A preprocessing pipeline was used with median imputation and standard scaling for numerical features, and most-frequent imputation and one-hot encoding for categorical features.

The transformed dataset contained 31 features. Model tuning used 5-fold Stratified Cross-Validation.

### Model Selection

Random Forest was selected based on validation business cost.

| Model | Best CV F1 | Selected Threshold | Validation Cost |
|---|---:|---:|---:|
| Logistic Regression | 0.5073 | 0.20 | ₹56,400 |
| Random Forest | 0.4385 | 0.30 | ₹53,100 |

The Random Forest model was selected because it achieved the lower validation business cost.

### Final Test Results

| Metric | Random Forest Result |
|---|---:|
| Accuracy | 80.00% |
| Precision | 52.48% |
| Recall | 71.84% |
| F1 Score | 60.66% |
| ROC-AUC | 0.8656 |
| Decision Threshold | 0.30 |
| Test Business Cost | ₹54,900 |

The model successfully passed the required test conditions:

- Business cost below ₹74,160.
- Recall above 0.55.
- F1 score above 0.50.

### Feature Importance

The five most important Random Forest features included:

1. Support calls in the last 90 days.
2. Recharge recency.
3. Subscriber tenure.
4. Successful recharge count.
5. HD viewing hours per week.

### Business Impact

The business cost considers:

- Missed churner: ₹1,200.
- Unnecessary retention offer: ₹300.

This helps the retention team prioritize subscribers who are more likely to leave.

### Saved Outputs

The following files are saved in the `outputs/` directory:

- `churn_model.joblib` — trained Random Forest pipeline.
- `churn_threshold.json` — selected decision threshold.
- `test_scores.csv` — test subscriber IDs, churn probabilities, and actual churn labels.
- `test_model_comparison.csv` — test comparison of both models.
- `validation_cost_results.csv` — validation threshold and cost results.
- `forest_feature_importance.csv` — Random Forest feature importance.
- `logistic_coefficients.csv` — Logistic Regression coefficients.
- `logistic_cv_results.csv` — Logistic Regression tuning results.
- `forest_cv_results.csv` — Random Forest tuning results.

The saved model was reloaded successfully, and its predictions matched the original predictions.

## Part C — Customer Segmentation, Spend Prediction and Revenue at Risk

### 1. Customer Segmentation

Applied K-means clustering using three standardized features:
- Tenure months
- Hours watched per week
- Monthly recharge amount

Evaluated K values from 2 to 8 using inertia and silhouette scores. Selected **K = 3** based on the elbow pattern, silhouette results and business interpretation.

| Segment | Subscribers | Average Recharge | Churn Rate |
|---|---:|---:|---:|
| Premium | 651 | ₹872.60 | 11.1% |
| Regular | 717 | ₹404.24 | 16.0% |
| At-Risk | 1,032 | ₹464.75 | 31.7% |

Recommended actions:
- Premium: Offer loyalty benefits and premium add-ons.
- Regular: Maintain engagement through regular communication.
- At-Risk: Prioritize retention calls and suitable offers.

A new subscriber with tenure 4 months, 15 viewing hours and ₹520 recharge was assigned to the At-Risk segment. Manual Euclidean distance calculation agreed with the K-means prediction.

### 2. Correlation Analysis

Identified five feature pairs with absolute correlation above 0.90. The strongest correlation was between viewing hours and HD viewing hours (0.979).

### 3. Spend Prediction

Used only non-churned subscribers and exactly seven required features. Split the data into 1,508 training rows and 378 testing rows.

Compared Linear Regression, Ridge and Lasso using StandardScaler pipelines. Ridge and Lasso alpha values were selected through five-fold GridSearchCV.

| Model | Best Alpha | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | — | 0.994115 | 0.992995 | 20.157 | 24.701 |
| Ridge | 0.01 | 0.994115 | 0.992995 | 20.156 | 24.701 |
| Lasso | 0.1 | 0.994121 | 0.993025 | 20.113 | 24.649 |

Lasso removed three redundant features: tenure months, hours watched per week and channels watched.

### 4. Model Stability

Compared coefficient stability using five 80% training samples.

- Linear Regression population standard deviation: 1.9451
- Ridge population standard deviation: 0.8955

Ridge showed lower coefficient variation and better stability.

### 5. Revenue at Risk

Used the selected Ridge model to estimate next-cycle recharge for the 480 Part B test subscribers. Combined predicted recharge with churn probability to calculate revenue at risk.

- Top 15 subscribers identified.
- Total estimated revenue at risk: **₹8,716.53**
- Actually churned among the top 15: **12 subscribers**.

**Evaluation note:** These 480 subscribers belong to a test set whose actual churn outcomes are already known. This is an illustrative prioritization exercise, not a forward-looking evaluation.

### Part C Output Files

- `kmeans_scores.csv`
- `segment_profile.csv`
- `segments.csv`
- `correlation_matrix.csv`
- `regression_comparison.csv`
- `lasso_coefficients.csv`
- `stability_test.csv`
- `retention_priority.csv`
- `part_c_summary.json`

## Part D

### Support Copilot: Prompts, Validation, Retrieval and Retention Briefs

Part D combines LLM-based support workflows, structured data validation, Retrieval-Augmented Generation (RAG), and machine-learning-based retention recommendations.

The main objective is to build a support copilot that can classify customer tickets, extract structured information, answer policy questions, and generate personalized retention briefs.

### Step 1: Reliable LLM Client

A reusable `call_llm()` function was implemented in `src/llm_client.py`.

The function supports:

- Request headers and payload handling.
- HTTP error handling for 400, 401, and 404.
- Retry handling for HTTP 429 rate limits.
- Exponential backoff between retries.
- Response truncation detection using the finish reason.
- Mock and configurable live API modes.

The model configured in the client is:

```text
openai/gpt-4o-mini
```

The mock API is used by default. Live mode can be enabled using the `LLM_MODE=live` environment variable and a securely configured API key.

**Test Results**

| Test | Result |
|---|---|
| Successful requests | 30 |
| Rate limits recovered | 3 |
| Total mock API calls | 33 |
| Missing authorization | HTTP 401 handled |
| Incorrect URL | HTTP 404 handled |
| Short response | Truncation detected |
| Memory without conversation history | Passed |
| Memory with conversation history | Passed |

The client successfully recovered from temporary rate limits and handled the tested API errors.

### Step 2: Ticket Classification

Three prompting strategies were tested using 146 readable support tickets.

The classification system uses LangChain components:

- `ChatPromptTemplate`
- A custom LLM function
- `StrOutputParser`

The three strategies were weak prompting, zero-shot prompting, and few-shot prompting. The few-shot prompt used 13 examples.

**Classification Results**

| Prompt | Valid Labels | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Weak prompt | 0/146 | 0/146 | 0% |
| Zero-shot prompt | 146/146 | 123/146 | 84.25% |
| Few-shot prompt | 146/146 | 142/146 | 97.26% |

Few-shot prompting achieved the highest accuracy.

Four tickets were incorrectly classified. These errors mainly involved tickets containing multiple customer intentions, where the model had difficulty identifying the primary issue.

The final classification results were saved in:

```text
outputs/ticket_classification.csv
```

The file contains:

- `ticket_id`
- `true_category`
- `zero_shot`
- `few_shot`

### Step 3: Validated Ticket Extraction

Pydantic was used to extract and validate structured information from support tickets.

The `TicketRecord` schema contains:

- Subscriber ID (optional).
- Ticket category.
- Urgency level from 1 to 5.
- Refund requirement (Boolean).

The allowed ticket categories are:

- billing
- signal
- plan_change
- cancellation
- other

A `PydanticOutputParser` was used to validate the LLM response.

If the response failed validation, the system retried the extraction up to two additional times. Validation errors were included in the next prompt to help correct the output.

Tickets that still failed validation were marked for manual review.

**Extraction Results**

| Result | Count |
|---|---:|
| Total tickets | 150 |
| Readable tickets | 146 |
| Valid first attempt | 118 |
| Valid after retry | 28 |
| Manual review | 4 |
| Rate limits recovered | 23 |

The final extraction results were saved in:

```text
outputs/ticket_extractions.jsonl
```

The JSONL file stores the ticket ID, processing status, number of attempts, and validated record.

In a real production system, tickets requiring manual review would be sent to a support employee for verification.

### Step 4: Policy Assistant Using RAG

A Retrieval-Augmented Generation (RAG) system was developed using ChromaDB and the Sentence Transformers embedding model.

Five policy documents were processed:

1. Cancellation policy.
2. Plan change policy.
3. Recharge and refund policy.
4. Retention offers policy.
5. Technical support policy.

The documents were divided into overlapping, word-safe text chunks.

**RAG Configuration**

| Setting | Value |
|---|---|
| Chunk size | 400 characters |
| Chunk overlap | 60 characters |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| Distance metric | Cosine distance |
| Retrieved results | Top 3 chunks |
| Rejection threshold | 0.32 |

Each chunk was stored with metadata containing its source policy filename and chunk index.

The system retrieves the most relevant policy chunks based on semantic similarity. These retrieved chunks are supplied to the LLM as context for answering customer questions.

If the available policy information is insufficient, the system returns:

```text
I don't have enough information to answer that.
```

This helps prevent unsupported policy answers.

### Retrieval Evaluation

The RAG system was evaluated using 16 questions:

- 12 answerable policy questions.
- 4 questions outside the available policy documents.

**Semantic Retrieval Results**

| Metric | Result |
|---|---:|
| Total questions | 16 |
| Answerable questions | 12 |
| Correct top-1 retrievals | 11/12 |
| Correct top-3 retrievals | 12/12 |
| Expected facts found | 12/12 |
| Unanswerable questions | 4 |

One answerable question did not retrieve the expected policy as the first result. However, the correct policy was available within the top three results.

**Keyword Baseline**

The keyword-based retrieval baseline achieved 12/12 correct top-1 retrievals for the answerable questions.

**Rejection Threshold Evaluation**

The rejection threshold was set to 0.32.

The lowest answerable similarity score in the policy answer tests was approximately 0.335, while the highest out-of-scope similarity score was approximately 0.327.

This is a narrow separation, so the threshold requires further evaluation with more policy questions.

The policy assistant was tested on questions about refunds, cancellation, plan changes, retention offers, and technical support. It also correctly returned fallback responses for questions outside the available policy information.

Evaluation files:

```text
outputs/rag_eval.csv
outputs/policy_rag_evaluation.csv
```

### Step 5: Retention Brief Generation

The final step generates personalized retention recommendations for 15 prioritized subscribers.

The main implementation is available in:

```text
src/copilot.py
```

The workflow performs the following operations:

1. Reads subscriber and recharge information from the SQLite database.
2. Retrieves subscriber tenure and six-month recharge features using SQL.
3. Uses the shared feature engineering function from Part B.
4. Loads the saved churn prediction model.
5. Calculates churn probabilities.
6. Checks the calculated probabilities against the saved Part B predictions.
7. Assigns a risk band.
8. Retrieves the subscriber's segment from the Part C output.
9. Retrieves relevant retention policy information using RAG.
10. Generates and validates a structured retention brief using Pydantic.

The final brief contains:

- Subscriber ID.
- Risk band.
- Segment.
- Recommended action.
- Policy source.

The generated briefs are saved in:

```text
outputs/retention_briefs.jsonl
```

### Risk Band Configuration

The following thresholds are used to classify subscriber churn risk:

| Risk Band | Probability |
|---|---|
| High | Greater than or equal to 0.40 |
| Medium | Greater than or equal to 0.20 and below 0.40 |
| Low | Below 0.20 |

### Retention Offer Rules

The retention recommendations follow the supplied retention policy.

| Condition | Recommended Action |
|---|---|
| High risk and 3 or more failed recharges in six months | Auto-renew setup call and 7-day grace extension |
| High risk, fewer than 3 failed recharges, and tenure of at least 12 months | 15% loyalty discount on the next three recharges |
| Other High-risk subscribers | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer; continue monitoring |

The failed-recharge condition takes priority over the tenure-based offer.

### Retention Brief Results

The system processed all 15 prioritized subscribers.

**Risk Band Results**

| Result | Count |
|---|---:|
| Subscribers processed | 15 |
| Valid briefs | 15 |
| High risk | 14 |
| Medium risk | 1 |
| Low risk | 0 |

**Recommended Action Results**

| Recommended Action | Count |
|---|---:|
| Auto-renew setup and 7-day grace extension | 4 |
| 15% loyalty discount | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer | 1 |

All 15 generated retention briefs passed Pydantic validation.

The system also verified that the calculated churn probabilities matched the saved Part B predictions within the configured tolerance.

## Limitations and Next Steps

### Limitations

1. **Synthetic dataset:** The project uses supplied or generated synthetic data. Real customer behavior may differ.

2. **Limited time period:** Recharge features are calculated using a fixed six-month period and a cutoff date of March 31, 2026.

3. **Mock LLM:** The supplied mock LLM provides deterministic responses for testing. It does not represent the performance of a live language model.

4. **Test-set prioritization:** The retention priority list uses test-set subscribers whose actual churn outcomes are already known. This is suitable for project evaluation but is not a forward-looking production evaluation.

5. **Retrieval threshold:** The rejection threshold has a narrow separation between the lowest answerable and highest out-of-scope similarity scores. More evaluation data is needed.

6. **Risk band assumptions:** The 0.40 and 0.20 risk boundaries are project-defined rules and should be validated using real business data.

7. **Limited policy documents:** The RAG system can only answer questions supported by the five supplied policy documents.

### Next Steps

- Train and evaluate models using real subscriber data.
- Test additional machine learning algorithms.
- Improve ticket classification using more examples.
- Integrate a production LLM through a secure API.
- Improve RAG retrieval using better chunking and reranking techniques.
- Evaluate the rejection threshold with a larger question dataset.
- Build a dashboard to monitor churn and retention performance.
- Deploy the system as a web application.
- Monitor model performance and update retention strategies regularly.

---

**Project:** Tata Play Retention Co-pilot  
**Language:** Python  
**Domain:** Machine Learning, Artificial Intelligence, Customer Analytics and Retention