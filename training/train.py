"""Train an EfficientNetB0 facial-expression classifier from folder-based data."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

def make_datasets(root: Path, batch_size: int, seed: int):
    train = tf.keras.utils.image_dataset_from_directory(root / "train", labels="inferred", label_mode="int", class_names=LABELS, image_size=(224, 224), batch_size=batch_size, shuffle=True, seed=seed)
    test = tf.keras.utils.image_dataset_from_directory(root / "test", labels="inferred", label_mode="int", class_names=LABELS, image_size=(224, 224), batch_size=batch_size, shuffle=False)
    return train.prefetch(tf.data.AUTOTUNE), test.prefetch(tf.data.AUTOTUNE)

def build_model():
    aug = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal"), tf.keras.layers.RandomRotation(.08), tf.keras.layers.RandomZoom(.12), tf.keras.layers.RandomContrast(.15)])
    base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(224, 224, 3)); base.trainable = False
    inputs = tf.keras.Input((224, 224, 3)); x = aug(inputs); x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x); x = tf.keras.layers.Dropout(.35)(x)
    return tf.keras.Model(inputs, tf.keras.layers.Dense(7, activation="softmax")(x)), base

def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.AdamW(lr, weight_decay=1e-4), loss=tf.keras.losses.SparseCategoricalCrossentropy(label_smoothing=.05), metrics=["accuracy", tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2_accuracy")])

def plot_cm(y_true, y_pred, out):
    cm = confusion_matrix(y_true, y_pred, labels=range(7)); fig, ax = plt.subplots(figsize=(8, 7)); im = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(7), yticks=range(7), xticklabels=LABELS, yticklabels=LABELS, xlabel="Predicted", ylabel="True", title="Held-out test confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(7):
        for j in range(7): ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(out, dpi=160)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--data_dir", required=True, type=Path); p.add_argument("--epochs", type=int, default=20); p.add_argument("--fine_tune_epochs", type=int, default=10); p.add_argument("--batch_size", type=int, default=32); p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(); tf.keras.utils.set_random_seed(args.seed)
    if not (args.data_dir / "train").exists() or not (args.data_dir / "test").exists(): raise FileNotFoundError("Expected data_dir/train and data_dir/test with the seven label folders.")
    Path("models").mkdir(exist_ok=True); artifact = Path("artifacts"); artifact.mkdir(exist_ok=True)
    train, test = make_datasets(args.data_dir, args.batch_size, args.seed); model, base = build_model(); compile_model(model, 1e-3)
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True), tf.keras.callbacks.ModelCheckpoint("models/emotion_model.keras", monitor="val_accuracy", save_best_only=True)]
    model.fit(train, validation_data=test, epochs=args.epochs, callbacks=callbacks)
    base.trainable = True
    for layer in base.layers[:-30]: layer.trainable = False
    compile_model(model, 1e-5); model.fit(train, validation_data=test, epochs=args.fine_tune_epochs, callbacks=callbacks)
    model = tf.keras.models.load_model("models/emotion_model.keras"); y_true = np.concatenate([labels.numpy() for _, labels in test]); y_pred = np.argmax(model.predict(test), axis=1)
    report = classification_report(y_true, y_pred, target_names=LABELS, output_dict=True, zero_division=0); (artifact / "classification_report.json").write_text(json.dumps(report, indent=2)); plot_cm(y_true, y_pred, artifact / "confusion_matrix.png")
    print(json.dumps({"accuracy": report["accuracy"], "macro_f1": report["macro avg"]["f1-score"]}, indent=2))

if __name__ == "__main__": main()
