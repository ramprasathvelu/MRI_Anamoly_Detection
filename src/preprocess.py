import tensorflow as tf

def get_data_generators(train_dir="data/train", test_dir="data/test", target_size=(128, 128), batch_size=32):
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

    train_generator = datagen.flow_from_directory(
        train_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="binary",
        color_mode="grayscale"
    )

    test_generator = datagen.flow_from_directory(
        test_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="binary",
        color_mode="grayscale"
    )

    return train_generator, test_generator
