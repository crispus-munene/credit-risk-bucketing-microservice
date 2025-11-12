credit-risk-clustering-microservice
==============================

A scalable microservice that classifies borrowers into predefined credit risk categories based on their financial profiles and historical behavior. It provides fast, consistent, and API-driven risk segmentation to support lending decisions, portfolio management, and regulatory reporting.

# Credit Risk Bucketing Microservice

Lending is one of the most important activities of the finance industry. Lenders provide loans to borrowers in exchange for the promise of repayment with interest. The lender makes a profit only if the borrower pays off the loan, thus asking two primary questions:

    - How risky is the borrower?
    - Given the risk, should we lend them?

Credit risk bucketing is a machine learning design approach used to segment borrowers into distinct risk categories before classification.

Instead of relying on a single opaque credit score, this design enables lenders to group applicants into buckets such as low, medium, or high risk, based on behavioral and financial patterns.

With such a system, lenders can:

    - Simplify credit decisioning through clear, explainable groupings

    - Improve portfolio transparency and regulatory alignment

    - Reduce default rates by tailoring credit policies per bucket


This design bridges the gap between data science and responsible lending, helping institutions make faster, data-driven, and compliant credit decisions.

Credit scoring doesn’t have to be a black box — with the right design, it becomes a transparent and explainable system that earns trust.

## Architecture
Since we are working with dynamic requests, the microservice architecture is used, allowing to build a service that has the sole focus of retrieving the model from the model store and perform the requested inference. 

The microservice is built based on the following requirements:
    - The prediction should be rendered and accessible via a web-based dashboard
    - Users will be able to key in their information requested, and the system will classify them whether they are risky or not.

***Model Management***: MLflow tool has been used as the model artifact and metadata storage layer in the ML system. The ml system checks for models available for use in production in the MLflow server, retrieves it, and caches the model for use and reuse during the session if desired.

***Model Serving***: FastAPI web framework has been used to wrap the serving logic. The serving logic is in the serve/src folder.

***Continuous Intergration***: Every change to data, code or model is automatically tested so that the pipeline does not break. The model recall metric is set to at least 85% to ensure reduction of Type II error. The tests are in the tests folder. Github actions is used to set up the CI pipeline.

**Production model used**: LGBMClassifier, XGBoostClassifier
**Metrics used**: Recall

### Metrics used explained
The primary objective of credit risk estimation is to minimize the risk of credit default for the institution/lender. Recall, or type II error is focused on the **False Negatives**, that is, predicting "not risky" when the applicant is actually "risky". A low recall means many false negatives, thus risky customers are incorrectly classified as good. 
Lending a risky borrower is very costly, leading to direct financial loss to the lending institution. 

In contranst, precision, or Type I error, leads to rejecting a good customer, but no actual financial loss. Recall has been prioritized to ensure that risky borrowers are caught by using ensemble models to train different algorithms, and tuning the model using GridSearchCV.

## Running the app locally
1. Initialize git repository

    ```bash
    git init
    ```

2. Clone the project

    ```bash
    git clone https://github.com/crispus-munene/credit-risk-bucketing-microservice.git
    ```

3. Enter the project directory

    ```bash
    cd credit-risk-bucketing-microservice
    ```

4. Create and activate a virtual environment (choose one)

   ```bash
   python -m venv .venv
   source .venv/bin/activate

5. Install dependencies using uv
    ```bash
    uv pip install -r pyproject.toml
    ```


6. Run docker to create a container environment for the project:
    ```bash
    docker compose up -d
    ```

7. The docker command creates two containers:
    
    - ***Mlflow container*** that acts as the model registry for the models. It may take a while to load, be sure to view the docker logs to make sure that it has started. The mlflow UI can be accessed on port http://localhost:5000/

    - ***credit risk api*** is the FastAPI inference used. It loads the model on start, and contains the health and predict routes accessed on port http://localhost:8000/

    - ***postresql db*** acts the backend database store for the models, accessed on port http://localhost:4200/dashboard
    - ***prefect server*** is the workflow orchestration tool used for this project

8. Running the training pipeline to orchestrate the workflows:
    ```bash
    python src/main.py
    ```

9. Health check- Run this url to postman/web browser, the healthcheck ensures that the API can read the models in the model registry.
    http://localhost:8000/health

11. Prediction Example:
    Json example:
                    {
                    "loan_amnt": 0,
                    "funded_amnt": 0,
                    "term": 0,
                    "int_rate": 0,
                    "installment": 0,
                    "grade": "string",
                    "sub_grade": "string",
                    "home_ownership": "string",
                    "verification_status": "string",
                    "purpose": "string",
                    "addr_state": "string",
                    "dti": 0,
                    "open_acc": 0,
                    "revol_util": 0,
                    "initial_list_status": "string",
                    "last_pymnt_amnt": 0,
                    "application_type": "string",
                    "acc_open_past_24mths": 0,
                    "avg_cur_bal": 0,
                    "bc_open_to_buy": 0,
                    "bc_util": 0,
                    "mo_sin_old_rev_tl_op": 0,
                    "mo_sin_rcnt_rev_tl_op": 0,
                    "mort_acc": 0,
                    "num_actv_rev_tl": 0,
                    "log_annual_inc": 0,
                    "fico_score": 0,
                    "credit_age_months": 0,
                    "credit_age_years": 0
                    }

    URL: http://localhost:8000/predict

    Output: 
            {
            "cluster": 0,
            "predicted_risk": "string",
            "probability": 0
            }

Project Organization
------------

    ├── LICENSE
    ├── Makefile           <- Makefile with commands like `make data` or `make train`
    ├── README.md          <- The top-level README for developers using this project.
    ├── data
    │   ├── external       <- Data from third party sources.
    │   ├── interim        <- Intermediate data that has been transformed.
    │   ├── processed      <- The final, canonical data sets for modeling.
    │   └── raw            <- The original, immutable data dump.
    │
    ├── docs               <- A default Sphinx project; see sphinx-doc.org for details
    │
    ├── models             <- Trained and serialized models, model predictions, or model summaries
    │
    ├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
    │                         the creator's initials, and a short `-` delimited description, e.g.
    │                         `1.0-jqp-initial-data-exploration`.
    │
    ├── references         <- Data dictionaries, manuals, and all other explanatory materials.
    │
    ├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
    │   └── figures        <- Generated graphics and figures to be used in reporting
    │
    ├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
    │                         generated with `pip freeze > requirements.txt`
    │
    ├── setup.py           <- makes project pip installable (pip install -e .) so src can be imported
    ├── src                <- Source code for use in this project.
    │   ├── __init__.py    <- Makes src a Python module
    │   │
    │   ├── data           <- Scripts to download or generate data
    │   │   └── make_dataset.py
    │   │
    │   ├── features       <- Scripts to turn raw data into features for modeling
    │   │   └── build_features.py
    │   │
    │   ├── models         <- Scripts to train models and then use trained models to make
    │   │   │                 predictions
    │   │   ├── predict_model.py
    │   │   └── train_model.py
    │   │
    │   └── visualization  <- Scripts to create exploratory and results oriented visualizations
    │       └── visualize.py
    │
    └── tox.ini            <- tox file with settings for running tox; see tox.readthedocs.io


--------

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>
