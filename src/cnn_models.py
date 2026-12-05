"""CNN classifiers for the image models (scratch CNN #13, fine-tuned EfficientNetB0 #14)."""

import tensorflow as tf

SCRATCH_FILTERS = [32, 64, 128, 256, 256]

# EfficientNetB0: the head layers (trained in both stages) and the first layer unfrozen in stage 2.
HEAD_LAYERS = ("head_pool", "head_dropout", "head_output")
STAGE2_FIRST_LAYER = "block6a_expand_conv"


def build_scratch_cnn(input_size=224, n_classes=7):
    """Small CNN trained from scratch: 5 conv blocks, global average pooling, dropout, softmax.

    Each block is one 3x3 Conv (he_normal, ReLU) and a 2x2 MaxPool, so a 224 input ends
    on a 7x7 map. No BatchNormalization or other normalization layers, so MC dropout
    (training=True) only changes the dropout layer.
    """
    inputs = tf.keras.Input(shape=(input_size, input_size, 3))
    x = inputs
    for filters in SCRATCH_FILTERS:
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu",
                                   kernel_initializer="he_normal")(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="scratch_cnn")


def build_efficientnet(input_size=224, n_classes=7, weights="imagenet"):
    """EfficientNetB0 (include_top=False) with the same head as the scratch CNN.

    Our pipeline gives pixels in 0-1, but Keras EfficientNet rescales 0-255 inputs
    itself, so the first layer ("to_0_255") multiplies by 255. The base is built into
    the same graph as the head, so model.get_layer("top_conv") works for Grad-CAM.
    All BatchNormalization layers are frozen, so they always run in inference mode.
    Note: the base's own dropout layers (block*_drop) are active whenever training=True.
    """
    inputs = tf.keras.Input(shape=(input_size, input_size, 3))
    x = tf.keras.layers.Rescaling(255.0, name="to_0_255")(inputs)
    base = tf.keras.applications.EfficientNetB0(include_top=False, weights=weights, input_tensor=x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="head_pool")(base.output)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax", name="head_output")(x)
    model = tf.keras.Model(inputs, outputs, name="imagenet_cnn")
    freeze_base(model)
    return model


def freeze_base(model):
    """Stage 1: only the head layers are trainable."""
    for layer in model.layers:
        layer.trainable = layer.name in HEAD_LAYERS


def unfreeze_top(model, first_layer=STAGE2_FIRST_LAYER):
    """Stage 2: unfreeze every layer from first_layer on, except BatchNormalization."""
    names = [layer.name for layer in model.layers]
    for layer in model.layers[names.index(first_layer):]:
        layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)
