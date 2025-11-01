import tensorflow as tf
from preprocess import get_data_generators

def build_cnn(input_shape=(128,128,1)):
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3,3), activation="relu", input_shape=input_shape),
        tf.keras.layers.MaxPooling2D(2,2),
        tf.keras.layers.Conv2D(64, (3,3), activation="relu"),
        tf.keras.layers.MaxPooling2D(2,2),
        tf.keras.layers.Conv2D(128, (3,3), activation="relu"),
        tf.keras.layers.MaxPooling2D(2,2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")  # binary output
    ])

    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def train_model():
    train_gen, test_gen = get_data_generators()

    model = build_cnn()
    model.fit(
        train_gen,
        epochs=10,
        validation_data=test_gen
    )

    model.save("cnn_model.h5")
    print("✅ CNN model saved as cnn_model.h5")
