
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
DATA = HERE / 'ml_student_scores_v1.csv'
FEATURES = ['study_hours_per_week', 'attendance_pct', 'sleep_hours', 'practice_tests_taken', 'previous_score']
LABELS = {'study_hours_per_week': 'Study hours per week', 'attendance_pct': 'Attendance (%)',
          'sleep_hours': 'Sleep hours per night', 'practice_tests_taken': 'Practice tests taken',
          'previous_score': 'Previous score (0 to 100)'}
STEPS = {'study_hours_per_week': 0.5, 'attendance_pct': 1, 'sleep_hours': 0.5, 'practice_tests_taken': 1,
         'previous_score': 1}


def train():
    """Train on 80% of the students, test on the other 20%, and describe the result."""
    df = pd.read_csv(DATA)
    y = (df['final_score'] >= 40).astype(int)          # 1 = pass, 0 = fail
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], y, test_size=0.2, random_state=42, stratify=y)
    model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                          LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    info = {
        'purpose': 'Estimate the chance that a student passes (final score 40 or more)',
        'data': f'{DATA.name}: {len(df)} made-up students; {len(X_train)} for training, {len(X_test)} for testing',
        'n_students': len(df),
        'features': FEATURES,
        'ranges': {c: [float(df[c].min()), float(df[c].max())] for c in FEATURES},
        'medians': {c: float(df[c].median()) for c in FEATURES},
        'metrics': {'accuracy': round(accuracy_score(y_test, pred), 3),
                    'precision_fail': round(precision_score(y_test, pred, pos_label=0), 3),
                    'recall_fail': round(recall_score(y_test, pred, pos_label=0), 3)},
        'scikit_learn': sklearn.__version__,
    }
    return model, info


def load_or_train():
    """Load model.joblib and model_info.json if they exist; otherwise train the model now."""
    if (HERE / 'model.joblib').exists() and (HERE / 'model_info.json').exists():
        model = joblib.load(HERE / 'model.joblib')    # load only model files you made yourself
        info = json.loads((HERE / 'model_info.json').read_text(encoding='utf-8'))
        return model, info, 'model.joblib'
    model, info = train()
    return model, info, 'trained when the app started (no model.joblib yet)'


def chance_of_passing(model, values: dict) -> float:
    row = pd.DataFrame([values], columns=FEATURES)
    return float(model.predict_proba(row)[0][list(model.classes_).index(1)])


if __name__ == '__main__':
    model, info = train()
    joblib.dump(model, HERE / 'model.joblib')
    (HERE / 'model_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('Saved model.joblib and model_info.json')
    print('Test results:', info['metrics'])
    print('scikit-learn version:', info['scikit_learn'])
