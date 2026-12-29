# BSD3513 Lab 6 — regression demonstration
Independent implementation of the supplied process flow, not the lecturer's original starter project. Educational only, not clinical advice. Dataset: sklearn load_diabetes (442 rows, scaled features, target quantitative disease progression one year after baseline). Source: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html

## Windows PowerShell (Python 3.11)
Extract ZIP, open the extracted folder in VS Code, open terminal in that folder.
```
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run Home.py
```
For macOS/Linux use `python3.11 -m venv .venv`, then `source .venv/bin/activate` and `python -m pip install -r requirements.txt`. On Windows either activate the environment or replace python with `.venv\Scripts\python.exe` in each command below. Open additional terminals in the same project folder.

1. Open localhost:8501; screenshot homepage.
2. Choose Use your own data, upload data/dataset.csv, capture descriptive statistics, missing values, histogram, scatter plot and correlations. Train Baseline, Linear Regression, Random Forest 100, then Random Forest 200. Keep other settings fixed. Screenshot history. UI experiments do not replace the deployed model; terminal training does.
3. Run `python -m mlops_lab.train_custom regression data/dataset.csv --target target`, then `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db`. Open localhost:5000 and capture experiment metrics. The model is selected by lowest holdout RMSE; this same holdout is used for comparison, so a separate final test or nested validation would be needed for an unbiased performance estimate.
4. Run `python -m uvicorn api.main:app --reload`. Open http://localhost:8000/docs. Expand POST /predict/custom/regression, Try it out, paste contents of valid_request.json, Execute; screenshot 200. Repeat with invalid_request.json; screenshot 422.
5. Stop local programs with Ctrl+C. Run `docker compose up --build -d --wait`, then `docker compose ps`. Screenshot healthy services. Open localhost:8501 to test API mode. If Docker unavailable, use Docker GitHub Actions job evidence. Stop with `docker compose down`.
6. Create empty GitHub repository. Run `git init`, `git add .`, `git commit -m "Lab 6 project"`, `git branch -M main`, `git remote add origin YOUR_REPOSITORY_URL`, `git push -u origin main`. Check Actions test and docker jobs; capture results. Do not claim success until verified.
7. At https://share.streamlit.io deploy your repository, main branch, Home.py, Python 3.11. Do not set API_URL unless you separately host FastAPI. The saved model is included for direct inference.
8. Open public URL, select an example row and click Predict. Capture screenshot and include both actual URLs in report.

## Report results
models/results.csv contains actual local experiment results. No missing values or duplicate rows in supplied dataset. Target correlation with BMI = 0.586, s5 = 0.566, s3 = -0.395; associations are not causal. Linear Regression had lowest holdout RMSE and MAE. Discuss limited generalisability, scaled inputs and human oversight. No clinical use. API tests were run locally; cloud, Docker, MLflow and Streamlit UI must be verified by student.
