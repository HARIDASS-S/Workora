"""Train and evaluate the Fashion-MNIST classifier used by app_fashion_mnist.py."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

HERE = Path(__file__).parent
MODEL_PATH = HERE / "fashion_mnist_model.keras"
INFO_PATH = HERE / "fashion_mnist_info.json"
HISTORY_PLOT_PATH = HERE / "fashion_mnist_training_history.png"
CONFUSION_PLOT_PATH = HERE / "fashion_mnist_confusion_matrix.png"
CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
EPOCHS = 10


def main() -> None:
    """Train the model, evaluate it, and save artifacts for the Streamlit app."""
    print("TensorFlow", tf.__version__)
    tf.keras.utils.set_random_seed(42)

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    print("Training images:", x_train.shape, "| test images:", x_test.shape)
    print("Pixel values:", x_train.min(), "to", x_train.max())

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        validation_split=0.1,
        verbose=2,
    )
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    probabilities = model.predict(x_test, verbose=0)
    predictions = probabilities.argmax(axis=1)
    matrix = confusion_matrix(y_test, predictions)
    parameter_count = int(model.count_params())

    model.save(MODEL_PATH)
    INFO_PATH.write_text(
        json.dumps(
            {
                "dataset": "Fashion-MNIST",
                "class_names": CLASS_NAMES,
                "train_images": int(len(x_train)),
                "test_images": int(len(x_test)),
                "epochs": EPOCHS,
                "test_accuracy": float(test_accuracy),
                "test_loss": float(test_loss),
                "parameter_count": parameter_count,
                "tensorflow_version": tf.__version__,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plt.figure(figsize=(7, 4))
    plt.plot(history.history["accuracy"], marker="o", label="Training")
    plt.plot(history.history["val_accuracy"], marker="o", label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Fashion-MNIST training history")
    plt.legend()
    plt.tight_layout()
    plt.savefig(HISTORY_PLOT_PATH, dpi=150)
    plt.close()

    figure, axis = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
        ax=axis,
        xticks_rotation=60,
        colorbar=False,
    )
    axis.set_title("Fashion-MNIST test predictions")
    figure.tight_layout()
    figure.savefig(CONFUSION_PLOT_PATH, dpi=150)
    plt.close(figure)

    print(f"Test accuracy: {test_accuracy:.3f}")
    print(f"Test loss: {test_loss:.3f}")
    print(f"Saved model: {MODEL_PATH.name}")
    print(f"Saved metadata: {INFO_PATH.name}")
    print(f"Saved plots: {HISTORY_PLOT_PATH.name}, {CONFUSION_PLOT_PATH.name}")


if __name__ == "__main__":
    main()
