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

## Part A

### Data Preparation and Database Design

Part A focuses on preparing the subscriber, recharge, and support ticket datasets for further analysis.

Main activities:

- Loaded and inspected the provided datasets.
- Cleaned and prepared the data.
- Handled missing values and data inconsistencies.
- Created structured database tables.
- Stored the prepared data in SQLite.
- Used SQL queries to retrieve and analyze subscriber and recharge information.

The database was saved at:

```text
outputs/tata_play.db
```

The database supports the later churn prediction, customer analysis, and retention workflows.

## Part B

### Churn Prediction

Part B develops a machine learning model to predict whether a subscriber is likely to leave the service.

A Logistic Regression model was trained using subscriber details, recharge history, payment information, and support activity.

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

A decision threshold of 0.20 was selected to identify more potentially churning subscribers.

### Business Impact

Revenue at risk was calculated using:

```text
Revenue at Risk = Churn Probability × Predicted Next Recharge
```

This calculation helps prioritize subscribers who may need retention support.

The trained model and evaluation outputs were saved in the `outputs/` directory.

## Part C

### Customer Segmentation and Analysis

Part C uses K-Means clustering to group subscribers based on their behavior and characteristics.

### Clustering Results

- Selected number of clusters: 3.
- Silhouette score: 0.346.
- A new subscriber with features `(4, 15, 520)` was assigned to Segment 2 – At-Risk.

The analysis also included customer segment profiling and correlation analysis to understand subscriber behavior.

### Regression Analysis

| Model | R² Score |
|---|---:|
| Linear Regression | 0.992997 |
| Ridge Regression | 0.993151 |
| Lasso Regression | 0.993086 |

Ridge Regression achieved the highest R² score among the three tested models.

The stability comparison showed:

- Linear Regression standard deviation: 1.9865.
- Ridge Regression with alpha 10 standard deviation: 1.2166.

Ridge Regression showed better stability in this comparison.

Other activities included:

- Feature correlation analysis.
- Customer segment profiling.
- Revenue analysis.
- Model stability comparison.
- Identification of subscribers with revenue at risk.

## Part D

### Support Copilot: Prompts, Validation, Retrieval and Retention Briefs

Part D combines LLM-style support workflows, structured validation, policy retrieval, and retention recommendations.

### Step 1: Reliable LLM Client

A reusable `call_llm()` function was implemented with:

- Request headers and payload handling.
- Error handling for HTTP 400, 401, and 404.
- Retry handling for HTTP 429.
- Exponential backoff.
- Response truncation detection.
- Mock and configurable live modes.

The model configured in the client is:

```text
openai/gpt-4o-mini
```

Test results:

| Test | Result |
|---|---|
| Successful requests | 30 |
| Rate limits recovered | 3 |
| Total mock API calls | 33 |
| Missing authorization | HTTP 401 handled |
| Incorrect URL | HTTP 404 handled |
| Short response | Truncation detected |
| Memory test | Passed |

### Step 2: Ticket Classification

Three prompting strategies were tested using 146 readable support tickets.

The few-shot prompt used 13 examples.

| Prompt | Valid Labels | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Weak prompt | 0/146 | 0/146 | 0% |
| Zero-shot prompt | 146/146 | 123/146 | 84.25% |
| Few-shot prompt | 146/146 | 142/146 | 97.26% |

Few-shot prompting achieved the highest classification accuracy.

The remaining classification errors mainly involved tickets mentioning multiple customer intentions.

### Step 3: Validated Ticket Extraction

Pydantic was used to validate the extracted ticket information.

The `TicketRecord` schema checks:

- Subscriber ID.
- Ticket category.
- Urgency level from 1 to 5.
- Refund requirement.

Invalid outputs were retried using validation error messages. Tickets that still failed validation were sent for manual review.

Extraction results:

| Result | Count |
|---|---:|
| Total tickets | 150 |
| Readable tickets | 146 |
| Valid first attempt | 118 |
| Valid after retry | 28 |
| Manual review | 4 |
| Rate limits recovered | 23 |

### Step 4: Policy Assistant Using RAG

A Retrieval-Augmented Generation (RAG) system was developed using ChromaDB.

Five policy documents were processed:

1. Cancellation policy.
2. Plan change policy.
3. Recharge and refund policy.
4. Retention offers policy.
5. Technical support policy.

The documents were divided into chunks using:

- Chunk size: 400 characters.
- Overlap: 60 characters.
- Vector database: ChromaDB.
- Distance metric: Cosine distance.
- Retrieved results: Top 3 chunks.
- Rejection threshold: 0.32.
- Total generated chunks: 14.

### Retrieval Evaluation

| Metric | Result |
|---|---:|
| Total questions | 16 |
| Answerable questions | 12 |
| Correct top-3 retrievals | 12 |
| Expected facts found | 12 |
| Unanswerable questions | 4 |

The rejection threshold was selected between the lowest answerable similarity score (0.334) and the highest unanswerable similarity score (0.304).

For questions without sufficient policy information, the system returns:

```text
I don't have enough information to answer that.
```

This helps prevent unsupported policy answers.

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

### Risk Band Configuration

| Risk Band | Probability |
|---|---|
| High | Greater than or equal to 0.70 |
| Medium | Greater than or equal to 0.40 and below 0.70 |
| Low | Below 0.40 |

### Retention Offer Rules

| Condition | Recommended Action |
|---|---|
| High risk and 3 or more failed recharges | Auto-renew setup call and 7-day grace extension |
| High risk, otherwise, with tenure of at least 12 months | 15% loyalty discount on the next three recharges |
| Other High-risk subscribers | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer |

### Retention Brief Results

| Result | Count |
|---|---:|
| Subscribers processed | 15 |
| Valid briefs | 15 |
| Auto-renew and grace extension | 4 |
| Loyalty discount | 1 |
| Free add-on pack | 7 |
| No retention offer | 3 |

All 15 retention briefs passed validation.

## Limitations and Next Steps

### Limitations

1. **Synthetic dataset:** The project uses generated or supplied synthetic datasets. Real customer behavior may differ.

2. **Limited time period:** Churn features are calculated using a specific six-month recharge window and a fixed cutoff date.

3. **Mock LLM:** The supplied mock LLM provides deterministic responses for testing. It does not represent the performance of a live language model.

4. **Test-set prioritization:** The retention priority list is derived from test data and includes known outcome information. This is suitable for project evaluation but should not be treated as a production deployment workflow.

5. **Retrieval threshold:** The rejection threshold of 0.32 has a relatively small margin between answerable and unanswerable evaluation scores.

6. **Risk band assumptions:** The 0.70 and 0.40 risk boundaries are chosen project rules and should be validated using real business data.

### Next Steps

- Train and evaluate models using real subscriber data.
- Test additional machine learning algorithms.
- Improve ticket classification using more examples.
- Integrate a production LLM through a secure API.
- Improve RAG retrieval with better chunking and reranking.
- Build a dashboard to monitor churn and retention performance.
- Deploy the system as a web application.
- Monitor model performance and update retention strategies regularly.

---

**Project:** Tata Play Retention Co-pilot  
**Language:** Python  
**Domain:** Machine Learning, AI, Customer Analytics and Retention
