
import gradio as gr

import train_model as tm

model, info, source = tm.load_or_train()
m = info['metrics']
NOTE = (f"Practice only: a model trained on made-up students. On test students it was right "
        f"{m['accuracy']:.0%} of the time but found only {m['recall_fail']:.0%} of those who failed. "
        f"Never use it to make decisions about real students.")


def predict(*numbers):
    p_pass = tm.chance_of_passing(model, dict(zip(tm.FEATURES, numbers)))
    verdict = 'likely to pass' if p_pass >= 0.5 else 'at risk of failing'
    return f'Chance of passing: {p_pass:.0%} ({verdict})'


demo = gr.Interface(
    fn=predict,
    inputs=[gr.Number(label=tm.LABELS[c], value=info['medians'][c]) for c in tm.FEATURES],
    outputs=gr.Textbox(label='Prediction'),
    title='Pass-or-fail predictor',
    description=NOTE,
)

if __name__ == '__main__':
    demo.launch()
