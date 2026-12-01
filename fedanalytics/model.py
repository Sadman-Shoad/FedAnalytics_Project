from __future__ import annotations
import tensorflow as tf


def create_model(num_classes: int, pretrained: bool = True):
    # Proposal model: frozen ImageNet MobileNetV2 feature extractor + trainable head.
    weights="imagenet" if pretrained else None
    backbone=tf.keras.applications.MobileNetV2(
        input_shape=(160,160,3), include_top=False, weights=weights, pooling="avg"
    )
    backbone.trainable=False
    inputs=tf.keras.Input(shape=(160,160,3), name="image")
    x=backbone(inputs, training=False)
    x=tf.keras.layers.Dropout(0.2, name="head_dropout")(x)
    outputs=tf.keras.layers.Dense(num_classes, activation="softmax", name="classifier")(x)
    model=tf.keras.Model(inputs,outputs,name="FedAnalytics_MobileNetV2")
    return model


def compile_model(model, learning_rate=0.001, dp_config=None):
    if dp_config:
        try:
            from tensorflow_privacy.privacy.optimizers.dp_optimizer_keras import DPKerasSGDOptimizer
        except Exception as e:
            raise RuntimeError(f"TensorFlow Privacy optimizer could not be imported: {e}") from e
        batch_size=int(dp_config["batch_size"])
        optimizer=DPKerasSGDOptimizer(
            l2_norm_clip=float(dp_config["l2_norm_clip"]),
            noise_multiplier=float(dp_config["noise_multiplier"]),
            num_microbatches=batch_size,
            learning_rate=learning_rate,
        )
        loss=tf.keras.losses.SparseCategoricalCrossentropy(reduction=tf.keras.losses.Reduction.NONE)
    else:
        optimizer=tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.0)
        loss=tf.keras.losses.SparseCategoricalCrossentropy()
    model.compile(optimizer=optimizer,loss=loss,metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    return model


def get_weights(model): return [w.copy() for w in model.get_weights()]
def set_weights(model, weights): model.set_weights(weights)
