# Pass-or-fail predictor

<!-- Template from the Workora task kit. Replace every line in angle brackets, delete these comments,
     and keep the sections. A reviewer should be able to run your app from this page alone. -->

A small web app that estimates the chance that a student passes an exam (final score 40 or more) from
five study habits. It is a practice project built on made-up data.

<one or two sentences in your own words: who might use an app like this, and for what>

## About the model

- Model: logistic regression (scikit-learn), trained on 400 made-up students.
- Inputs: study hours per week, attendance, sleep hours, practice tests taken, previous score.
- Output: the chance of passing, and "likely to pass" or "at risk of failing".
- Test results (80 students the model never saw): accuracy <0.900>, recall for fail <0.667>.

Full details, weaknesses and fairness concerns: see [model-report.pdf](model-report.pdf).

## Start the app on your own computer

You need Python 3.10 or newer.

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# Windows cmd.exe:     .venv\Scripts\activate.bat
# macOS or Linux:      source .venv/bin/activate
pip install -r requirements.txt
python train_model.py        # saves model.joblib and model_info.json
streamlit run app.py         # opens the app in your browser
```

Gradio version: `pip install gradio`, then `python app_gradio.py` and open the address it prints.

## Files

| File | What it is |
|---|---|
| app.py | the Streamlit app |
| app_gradio.py | the same app with Gradio |
| train_model.py | trains, tests and saves the model |
| requirements.txt | the Python packages the app needs |
| ml_student_scores_v1.csv | the made-up training data |
| model-report.pdf | <your model report> |

## Limits

<two or three lines: what the app must not be used for, and why>

## Demo

<link to a short demo video or the hosted app, if you have one>
