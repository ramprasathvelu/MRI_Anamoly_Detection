import cv2
import numpy as np
import tensorflow as tf

def predict_image(image_path, model_path="cnn_model.h5"):
    # Load trained model
    model = tf.keras.models.load_model(model_path)

    # Load and preprocess image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # read in grayscale
    img = cv2.resize(img, (128, 128))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=-1)  # add channel
    img = np.expand_dims(img, axis=0)   # add batch

    # Predict
    prediction = model.predict(img)[0][0]

    if prediction > 0.5:
        print(f" no Tumor Detected (Confidence: {prediction*100:.2f}%)")
    else:
        print(f" Tumor Detected (Confidence: {(1-prediction)*100:.2f}%)")
