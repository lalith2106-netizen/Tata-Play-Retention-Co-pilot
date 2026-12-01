# Tata Play Retention Co-pilot

An AI/ML-based customer retention project that analyzes subscriber data, predicts churn risk, classifies customer support tickets, retrieves company policies, and generates personalized retention recommendations.

## 1. Project Overview

Customer churn is a major challenge for subscription-based businesses. This project uses machine learning and retrieval-based techniques to identify subscribers who may leave the service and recommend suitable retention actions.

The project includes:

- Customer data cleaning and preprocessing.
- Churn prediction using machine learning.
- Customer segmentation using K-Means clustering.
- Revenue-at-risk analysis.
- Support ticket classification.
- Structured ticket information extraction.
- Policy retrieval using ChromaDB.
- Automated retention brief generation.

## 2. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- SQLite
- Pydantic
- ChromaDB
- Joblib
- VS Code

## 3. Project Structure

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
├── src/
│   └── part_d_copilot.py
│
├── generate_data.py
├── mock_llm.py
├── requirements.txt
└── README.md
```

## 4. Part A – Data Preparation and Database Design

- Loaded and inspected the provided subscriber, recharge, and ticket datasets.
- Cleaned and prepared the datasets.
- Handled missing values and data inconsistencies.
- Created structured tables for analysis.
- Stored the prepared data in an SQLite database.

**Database:** `outputs/tata_play.db`

## 5. Part B – Churn Prediction

A Logistic Regression model was developed to predict whether a subscriber is likely to leave the service.

### Model Evaluation

| Metric | Result |
|---|---:|
| Accuracy | 76.46% |
| Precision | 47.19% |
| Recall | 81.55% |
| F1 Score | 59.79% |
| ROC-AUC | 0.86 |
| Decision threshold | 0.20 |
| Validation business cost | ₹57,900 |

The model uses subscriber details, recharge history, payment information, and support activity.

A churn threshold of 0.20 was selected to identify more potentially churning customers.

### Business Impact

The project calculates revenue at risk using:

`Revenue at Risk = Churn Probability × Predicted Next Recharge`

This helps prioritize subscribers for retention activities.

## 6. Part C – Customer Segmentation and Analysis

K-Means clustering was used to group subscribers based on their behavior.

### Clustering Results

- Selected number of clusters: 3
- Silhouette score: 0.346
- A new subscriber with features (4, 15, 520) was assigned to Segment 2 – At-Risk.

### Regression Analysis

| Model | R² Score |
|---|---:|
| Linear Regression | 0.992997 |
| Ridge Regression | 0.993151 |
| Lasso Regression | 0.993086 |

Ridge Regression showed better stability than Linear Regression in the tested comparison.

The analysis also included:
- Feature correlation.
- Customer segment profiling.
- Revenue analysis.
- Model stability comparison.

## 7. Part D – Support Copilot

Part D combines LLM-style support workflows, validation, document retrieval, and retention recommendations.

### Step 1: Reliable LLM Client

Implemented a reusable `call_llm()` function with:

- Request headers and payload handling.
- Error handling for HTTP 400, 401, and 404.
- Retry handling for HTTP 429.
- Exponential backoff.
- Response truncation detection.
- Mock and configurable live modes.

**Test results:**
- 30 successful requests.
- 3 rate limits recovered.
- 33 total mock API calls.
- Correct handling of missing authorization and invalid URLs.

### Step 2: Ticket Classification

Three prompting strategies were tested on 146 readable support tickets.

| Prompt | Valid Labels | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Weak prompt | 0/146 | 0/146 | 0% |
| Zero-shot prompt | 146/146 | 123/146 | 84.25% |
| Few-shot prompt | 146/146 | 142/146 | 97.26% |

Few-shot prompting achieved the highest classification accuracy.

The few-shot prompt used 13 examples.

### Step 3: Validated Ticket Extraction

Pydantic was used to validate extracted ticket information.

The `TicketRecord` schema checks:

- Subscriber ID.
- Ticket category.
- Urgency level from 1 to 5.
- Refund requirement.

**Extraction results:**

| Result | Count |
|---|---:|
| Total tickets | 150 |
| Readable tickets | 146 |
| Valid first attempt | 118 |
| Valid after retry | 28 |
| Manual review | 4 |
| Rate limits recovered | 23 |

Invalid outputs were retried using validation error messages. Tickets that still failed validation were sent for manual review.

### Step 4: Policy Assistant Using RAG

A Retrieval-Augmented Generation (RAG) system was developed using ChromaDB.

Five policy documents were processed:

1. Cancellation policy.
2. Plan change policy.
3. Recharge and refund policy.
4. Retention offers policy.
5. Technical support policy.

The documents were divided into chunks using a chunk size of 400 characters and an overlap of 60 characters.

**Retrieval configuration:**
- Vector database: ChromaDB.
- Distance metric: Cosine distance.
- Retrieved results: Top 3 chunks.
- Rejection threshold: 0.32.
- Total generated chunks: 14.

**Retrieval evaluation:**

| Metric | Result |
|---|---:|
| Total questions | 16 |
| Answerable questions | 12 |
| Correct top-3 retrievals | 12 |
| Expected facts found | 12 |
| Unanswerable questions | 4 |

The rejection threshold was selected between the lowest answerable similarity (0.334) and the highest unanswerable similarity (0.304).

For questions without sufficient policy information, the system returns:

`I don't have enough information to answer that.`

This prevents unsupported policy answers.

### Step 5: Retention Brief Generation

The final step generates personalized retention recommendations for 15 prioritized subscribers.

The system:

1. Reads subscriber information and recharge history from SQLite.
2. Rebuilds the required machine learning features.
3. Loads the saved churn model.
4. Verifies predicted churn probabilities.
5. Assigns a risk band.
6. Retrieves relevant retention policy information.
7. Generates and validates a structured retention brief.

**Risk band configuration:**
- High: Probability greater than or equal to 0.70.
- Medium: Probability greater than or equal to 0.40 and below 0.70.
- Low: Probability below 0.40.

**Retention offer rules:**

| Condition | Recommended action |
|---|---|
| High risk and 3 or more failed recharges | Auto-renew setup call and 7-day grace extension |
| High risk, otherwise, with tenure of at least 12 months | 15% loyalty discount on the next three recharges |
| Other High-risk subscribers | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer |

**Final results:**

| Result | Count |
|---|---:|
| Subscribers processed | 15 |
| Valid briefs | 15 |
| Auto-renew and grace extension | 4 |
| Loyalty discount | 1 |
| Free add-on pack | 7 |
| No retention offer | 3 |

All 15 retention briefs passed validation.

## 8. Generated Output Files

| File | Purpose |
|---|---|
| `tata_play.db` | SQLite database |
| `churn_model.joblib` | Saved churn prediction model |
| `test_scores.csv` | Churn prediction results |
| `retention_priority.csv` | Prioritized subscribers |
| `ticket_classification.csv` | Ticket classification results |
| `ticket_extractions.jsonl` | Validated ticket extraction results |
| `rag_eval.csv` | Policy retrieval evaluation |
| `retention_briefs.jsonl` | Generated retention recommendations |

## 9. How to Run the Project

### Step 1: Clone the repository

```bash
git clone https://github.com/lalith2106-netizen/Tata-Play-Retention-Co-pilot.git
```

### Step 2: Open the project

```bash
cd Tata-Play-Retention-Co-pilot
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Part D workflow

Make sure the required Part A, B, and C datasets, database, and saved model outputs have already been generated.

```bash
python src/part_d_copilot.py
```

The script runs the LLM client tests, ticket classification, extraction, policy retrieval, and retention brief generation.

## 10. Limitations

1. **Synthetic dataset:** The project uses generated or supplied synthetic datasets. Real customer behavior may differ.

2. **Limited time period:** Churn features are calculated using a specific six-month recharge window and a fixed cutoff date.

3. **Mock LLM:** The supplied mock LLM provides deterministic responses for testing. It does not represent the performance of a live language model.

4. **Test-set prioritization:** The retention priority list is derived from test data and includes known outcome information. This is suitable for project evaluation but should not be treated as a production deployment workflow.

5. **Retrieval threshold:** The rejection threshold of 0.32 has a relatively small margin between answerable and unanswerable evaluation scores.

6. **Risk band assumptions:** The 0.70 and 0.40 risk boundaries are chosen project rules and should be validated using real business data.

## 11. Future Improvements

- Train and evaluate models using real subscriber data.
- Test additional machine learning algorithms.
- Improve ticket classification using more examples.
- Integrate a production LLM through a secure API.
- Improve RAG retrieval with better chunking and reranking.
- Build a dashboard to monitor churn and retention performance.
- Deploy the system as a web application.
- Monitor model performance and update retention strategies regularly.

## 12. Conclusion

The Tata Play Retention Co-pilot demonstrates how machine learning, customer segmentation, ticket processing, document retrieval, and automated recommendations can work together in a customer retention workflow.

The project identifies potentially churning subscribers, analyzes support requests, retrieves relevant company policies, and generates structured retention recommendations.

It provides a foundation for developing smarter customer support and retention systems.

---

**Project:** Tata Play Retention Co-pilot  
**Repository:** https://github.com/lalith2106-netizen/Tata-Play-Retention-Co-pilot  
**Language:** Python  
**Domain:** Machine Learning, AI, Customer Analytics and Retention