"""Pass-or-fail predictor: a small Streamlit app around the Task 3 model.

Run it from this folder:   streamlit run app.py
Workora task kit - AI & Machine Learning - Task 7. The data is made up.
"""
import streamlit as st

import train_model as tm

st.set_page_config(page_title='Pass-or-fail predictor', layout='centered')


@st.cache_resource          # load (or train) the model once, not on every click
def get_model():
    return tm.load_or_train()


model, info, source = get_model()
m = info['metrics']

st.title('Pass-or-fail predictor')
st.info(
    f"**What this app is for.** Practice only: it shows how a model trained on {info['n_students']} made-up "
    f"students turns five study habits into a chance of passing.\n\n"
    f"**Its limits.** On test students it was right {m['accuracy']:.0%} of the time, but it found only "
    f"{m['recall_fail']:.0%} of the students who failed. It knows nothing about health, family or exam "
    f"day. Never use it to make decisions about real students."
)

st.subheader('Enter the study habits')
left, right = st.columns(2)
values = {}
for i, col in enumerate(tm.FEATURES):
    low, high = info['ranges'][col]
    start = info['medians'][col]
    box = left if i % 2 == 0 else right
    if tm.STEPS[col] == 1:          # whole numbers
        values[col] = box.number_input(tm.LABELS[col], min_value=int(low), max_value=int(high),
                                       value=int(round(start)), step=1)
    else:
        values[col] = box.number_input(tm.LABELS[col], min_value=float(low), max_value=float(high),
                                       value=float(start), step=tm.STEPS[col])

p_pass = tm.chance_of_passing(model, values)
st.subheader('Prediction')
st.metric('Chance of passing', f'{p_pass:.0%}')
if p_pass >= 0.5:
    st.success('Likely to pass.')
else:
    st.warning('At risk of failing: a student like this could be offered extra help.')

with st.expander('About the model'):
    st.write(f"Logistic regression trained on {info['data']}.")
    st.table({'Measure (test students)': ['Accuracy', 'Precision for fail', 'Recall for fail'],
              'Value': [f"{m['accuracy']:.3f}", f"{m['precision_fail']:.3f}", f"{m['recall_fail']:.3f}"]})
    st.caption(f"Model source: {source}. scikit-learn {info['scikit_learn']}.")
