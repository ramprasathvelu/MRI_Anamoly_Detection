import tensorflow as tf
from preprocess import get_data_generators

def evaluate_model():
    _, test_gen = get_data_generators()
    model = tf.keras.models.load_model("cnn_model.h5")

    loss, acc = model.evaluate(test_gen)
    print(f"✅ Test Accuracy: {acc*100:.2f}%")
