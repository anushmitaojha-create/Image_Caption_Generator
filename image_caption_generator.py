import argparse
import json
import os
import pickle
import random
import re
from pathlib import Path
from collections import defaultdict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "artifacts" / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, LearningRateScheduler
from tensorflow.keras.layers import Input, Dense, Dropout, Embedding, LSTM, BatchNormalization, Add
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tqdm.auto import tqdm

BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"
CAPTIONS_PATH = BASE_DIR / "captions.txt"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
tf.get_logger().setLevel("ERROR")


def artifact_paths(limit_images=None):
    suffix = f"limit_{limit_images}" if limit_images else "full"
    return {
        "features": ARTIFACTS_DIR / f"image_features_{suffix}.pkl",
        "tokenizer": ARTIFACTS_DIR / f"tokenizer_{suffix}.pkl",
        "model": ARTIFACTS_DIR / f"caption_model_{suffix}.keras",
        "checkpoint": ARTIFACTS_DIR / f"caption_model_best_{suffix}.keras",
        "metadata": ARTIFACTS_DIR / f"metadata_{suffix}.pkl",
        "history": ARTIFACTS_DIR / f"history_{suffix}.json",
        "evaluation": ARTIFACTS_DIR / f"evaluation_{suffix}.json",
        "plot": ARTIFACTS_DIR / f"training_loss_{suffix}.png",
    }


def set_random_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_caption_table(captions_path=CAPTIONS_PATH):
    if not Path(captions_path).is_file():
        raise FileNotFoundError(f"Captions file not found: {captions_path}")
    df = pd.read_csv(captions_path, sep="|")
    required = {"image_name", "caption_text"}
    if not required.issubset(df.columns):
        raise ValueError("captions.txt must have columns: image_name|caption_text")
    df = df[["image_name", "caption_text"]].dropna().copy()
    df["image_name"] = df["image_name"].astype(str).str.strip()
    df["caption_text"] = df["caption_text"].map(clean_text)
    df = df[(df["image_name"] != "") & (df["caption_text"] != "")].copy()
    df["caption"] = "start " + df["caption_text"] + " end"
    return df


def filter_existing_images(df, images_dir=IMAGES_DIR):
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images folder not found: {images_dir}")
    available = {p.name for p in images_dir.iterdir() if p.is_file()}
    if not available:
        raise ValueError(f"No images found in {images_dir}")
    result = df[df["image_name"].isin(available)].copy()
    if result.empty:
        raise ValueError("No caption filenames match files in the images folder.")
    if len(result) != len(df):
        print(f"Skipped {len(df) - len(result)} captions with missing images.")
    return result


def split_image_ids(image_ids, test_size=0.10, val_size=0.15, random_state=42):
    if len(image_ids) < 5:
        raise ValueError("At least 5 distinct images are required.")
    train_ids, temp_ids = train_test_split(
        list(image_ids), test_size=test_size + val_size, random_state=random_state
    )
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=test_size / (test_size + val_size), random_state=random_state
    )
    return set(train_ids), set(val_ids), set(test_ids)


def make_caption_lines(df):
    return [f"{r.image_name}\t{r.caption}" for r in df.itertuples(index=False)]


def build_tokenizer(captions):
    tokenizer = Tokenizer(oov_token="<unk>")
    tokenizer.fit_on_texts(captions)
    return tokenizer


def prepare_dataset(limit_images=None, seed=42):
    df = filter_existing_images(load_caption_table())
    ids = sorted(df["image_name"].unique())
    if limit_images is not None:
        if limit_images < 5:
            raise ValueError("--limit-images must be at least 5.")
        ids = ids[:limit_images]
        df = df[df["image_name"].isin(ids)].copy()
    train_ids, val_ids, test_ids = split_image_ids(ids, random_state=seed)
    train_df = df[df["image_name"].isin(train_ids)]
    val_df = df[df["image_name"].isin(val_ids)]
    test_df = df[df["image_name"].isin(test_ids)]
    train_caps, val_caps, test_caps = map(make_caption_lines, (train_df, val_df, test_df))
    tokenizer = build_tokenizer([line.split("\t", 1)[1] for line in train_caps])
    return train_ids, val_ids, test_ids, train_caps, val_caps, test_caps, tokenizer


def save_pickle(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(obj, f)


def load_pickle(path):
    with Path(path).open("rb") as f:
        return pickle.load(f)


def preprocess_image(path):
    image = load_img(path, target_size=(299, 299))
    return preprocess_input(img_to_array(image))


def build_feature_extractor():
    return InceptionV3(weights="imagenet", include_top=False, pooling="avg")


def extract_image_features(model, image_ids, images_dir=IMAGES_DIR, save_path=None,
                           batch_size=32, save_every=256, force_rebuild=False):
    if batch_size < 1:
        raise ValueError("Feature batch size must be positive.")
    image_ids = set(image_ids)
    features = {}
    if save_path and Path(save_path).exists() and not force_rebuild:
        features = {k: v for k, v in load_pickle(save_path).items() if k in image_ids}
    pending = [name for name in sorted(image_ids) if name not in features]
    progress = tqdm(total=len(image_ids), initial=len(features), desc="Extracting features")
    try:
        for start in range(0, len(pending), batch_size):
            names = pending[start:start + batch_size]
            batch = np.stack([preprocess_image(Path(images_dir) / n) for n in names])
            predictions = model.predict(batch, verbose=0)
            for name, vector in zip(names, predictions):
                features[name] = vector.astype(np.float32).flatten()
            progress.update(len(names))
            if save_path and (start // batch_size + 1) * batch_size % save_every < batch_size:
                save_pickle(save_path, features)
    finally:
        progress.close()
    if save_path:
        save_pickle(save_path, features)
    return features


def data_generator(captions, features, tokenizer, max_len, batch_size):
    while True:
        shuffled = captions.copy()
        random.shuffle(shuffled)
        for start in range(0, len(shuffled), batch_size):
            xs_img, xs_seq, ys = [], [], []
            for line in shuffled[start:start + batch_size]:
                image_id, caption = line.split("\t", 1)
                if image_id not in features:
                    continue
                seq = tokenizer.texts_to_sequences([caption])[0]
                for i in range(1, len(seq)):
                    xs_img.append(features[image_id])
                    xs_seq.append(pad_sequences([seq[:i]], maxlen=max_len, padding="post")[0])
                    ys.append(seq[i])
            if xs_img:
                yield (np.asarray(xs_img, np.float32), np.asarray(xs_seq, np.int32)), np.asarray(ys, np.int32)


def build_caption_model(vocab_size, max_len, cnn_dim=2048, embedding_dim=256,
                        lstm_units=256, dense_units=256, dropout_rate=0.25,
                        learning_rate=0.001):
    image_input = Input(shape=(cnn_dim,), name="features_input")
    image_branch = BatchNormalization()(image_input)
    image_branch = Dense(dense_units, activation="relu")(image_branch)
    image_branch = Dropout(dropout_rate)(image_branch)
    image_branch = BatchNormalization()(image_branch)
    text_input = Input(shape=(max_len,), name="sequence_input")
    text_branch = Embedding(vocab_size, embedding_dim, mask_zero=True)(text_input)
    text_branch = Dropout(dropout_rate)(text_branch)
    text_branch = LSTM(lstm_units, dropout=dropout_rate)(text_branch)
    merged = Add()([image_branch, text_branch])
    merged = Dense(dense_units, activation="relu")(merged)
    merged = Dropout(dropout_rate)(merged)
    output = Dense(vocab_size, activation="softmax")(merged)
    model = Model([image_input, text_input], output)
    model.compile(optimizer=Adam(learning_rate=learning_rate, clipnorm=1.0),
                  loss="sparse_categorical_crossentropy")
    return model


def train_model(train_caps, val_caps, train_features, val_features, tokenizer,
                epochs, batch_size, checkpoint_path, embedding_dim, lstm_units,
                dense_units, dropout_rate, learning_rate):
    if not train_caps or not val_caps or not train_features or not val_features:
        raise ValueError("Training and validation data must not be empty.")
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive.")
    vocab_size = len(tokenizer.word_index) + 1
    max_len = max(len(line.split("\t", 1)[1].split()) for line in train_caps)
    cnn_dim = len(next(iter(train_features.values())))
    if cnn_dim != 2048:
        raise ValueError(f"Expected 2048 InceptionV3 features, got {cnn_dim}.")
    model = build_caption_model(vocab_size, max_len, cnn_dim, embedding_dim,
                                lstm_units, dense_units, dropout_rate, learning_rate)
    train_gen = data_generator(train_caps, train_features, tokenizer, max_len, batch_size)
    val_gen = data_generator(val_caps, val_features, tokenizer, max_len, batch_size)
    steps = max(1, int(np.ceil(len(train_caps) / batch_size)))
    val_steps = max(1, int(np.ceil(len(val_caps) / batch_size)))
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
        ModelCheckpoint(str(checkpoint_path), monitor="val_loss", save_best_only=True, verbose=1),
        LearningRateScheduler(lambda epoch, lr: float(lr * tf.math.exp(-0.2))),
    ]
    history = model.fit(train_gen, steps_per_epoch=steps, validation_data=val_gen,
                        validation_steps=val_steps, epochs=epochs, callbacks=callbacks)
    return model, history, max_len, cnn_dim


def plot_history(history, path):
    plt.figure(figsize=(9, 5))
    plt.plot(history.history.get("loss", []), label="Training loss")
    plt.plot(history.history.get("val_loss", []), label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def save_history(history, path):
    with path.open("w", encoding="utf-8") as f:
        json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f, indent=2)


def blocked_token_ids(tokenizer):
    return {token_id for word, token_id in tokenizer.word_index.items() if word in {"start", "<unk>"}}


def predict_next(model, feature, sequence, tokenizer, max_len, min_words):
    padded = pad_sequences([sequence], maxlen=max_len, padding="post")
    prediction = model.predict((feature.reshape(1, -1), padded), verbose=0)[0].copy()
    for token_id in blocked_token_ids(tokenizer):
        if token_id < len(prediction):
            prediction[token_id] = 0
    end_id = tokenizer.word_index.get("end")
    if len(sequence) - 1 < min_words and end_id is not None:
        prediction[end_id] = 0
    if len(sequence) > 1:
        prediction[sequence[-1]] = 0
    return prediction


def greedy_caption(model, feature, tokenizer, max_len, cnn_dim, min_words=3,
                   repetition_penalty=1.35, return_details=False):
    sequence = [tokenizer.word_index["start"]]
    probabilities = []
    for _ in range(max_len):
        pred = predict_next(model, feature, sequence, tokenizer, max_len, min_words)
        for token in set(sequence):
            if token < len(pred):
                pred[token] /= repetition_penalty
        idx = int(np.argmax(pred))
        if pred[idx] <= 0:
            break
        word = tokenizer.index_word.get(idx)
        if not word or word == "end":
            break
        sequence.append(idx)
        probabilities.append(float(pred[idx]))
    caption = " ".join(tokenizer.index_word.get(i, "") for i in sequence[1:])
    result = {"caption": caption, "confidence": float(np.mean(probabilities)) if probabilities else 0.0,
              "token_probabilities": probabilities}
    return result if return_details else caption


def beam_search_caption(model, feature, tokenizer, max_len, cnn_dim, beam_width=5,
                        min_words=3, repetition_penalty=1.35, return_details=False):
    start = tokenizer.word_index["start"]
    end = tokenizer.word_index.get("end")
    beams = [([start], 0.0)]
    for _ in range(max_len):
        candidates = []
        for seq, score in beams:
            if seq[-1] == end:
                candidates.append((seq, score))
                continue
            pred = predict_next(model, feature, seq, tokenizer, max_len, min_words)
            for token in set(seq):
                if token < len(pred):
                    pred[token] /= repetition_penalty
            top = np.argsort(pred)[::-1][:max(beam_width * 2, 5)]
            for idx in top:
                if pred[idx] <= 0:
                    continue
                candidates.append((seq + [int(idx)], score + float(np.log(max(pred[idx], 1e-12)))))
        if not candidates:
            break
        beams = sorted(candidates, key=lambda x: x[1] / (len(x[0]) ** 0.7), reverse=True)[:beam_width]
    best = max(beams, key=lambda x: x[1] / (len(x[0]) ** 0.7))[0]
    words = []
    for idx in best[1:]:
        word = tokenizer.index_word.get(idx)
        if word == "end":
            break
        if word:
            words.append(word)
    caption = " ".join(words)
    result = {"caption": caption, "confidence": 0.0, "token_probabilities": []}
    return result if return_details else caption


def load_trained_components(paths):
    missing = [str(paths[k]) for k in ("model", "tokenizer", "metadata") if not paths[k].is_file()]
    if missing:
        raise FileNotFoundError("Missing trained artifacts: " + ", ".join(missing))
    model = load_model(paths["model"])
    tokenizer = load_pickle(paths["tokenizer"])
    metadata = load_pickle(paths["metadata"])
    if not {"max_caption_length", "cnn_output_dim"}.issubset(metadata):
        raise ValueError("Model metadata is incomplete.")
    if metadata["cnn_output_dim"] != 2048:
        raise ValueError("Expected 2048-dimensional InceptionV3 features.")
    return model, tokenizer, metadata


def generate_caption_for_image_path(image_path, paths=None, beam_width=5, min_words=3,
                                    feature_extractor=None, repetition_penalty=1.35,
                                    model=None, tokenizer=None, metadata=None):
    if model is None or tokenizer is None or metadata is None:
        model, tokenizer, metadata = load_trained_components(paths or artifact_paths())
    extractor = feature_extractor or build_feature_extractor()
    image = np.expand_dims(preprocess_image(image_path), axis=0)
    feature = extractor.predict(image, verbose=0).flatten()
    greedy = greedy_caption(model, feature, tokenizer, metadata["max_caption_length"],
                            metadata["cnn_output_dim"], min_words, repetition_penalty, True)
    beam = beam_search_caption(model, feature, tokenizer, metadata["max_caption_length"],
                               metadata["cnn_output_dim"], beam_width, min_words,
                               repetition_penalty, True)
    return {"greedy": greedy, "beam": beam}


def evaluate_bleu_scores(model, tokenizer, metadata, test_ids, test_features,
                         test_captions, evaluation_path, beam_width=5, min_words=3,
                         evaluation_limit=None):
    refs = defaultdict(list)
    for line in test_captions:
        image_id, caption = line.split("\t", 1)
        refs[image_id].append([w for w in caption.split() if w not in {"start", "end"}])
    ids = sorted(test_ids)
    if evaluation_limit:
        ids = ids[:evaluation_limit]
    references, greedy_preds, beam_preds = [], [], []
    for image_id in tqdm(ids, desc="Evaluating BLEU"):
        references.append(refs[image_id])
        greedy_preds.append(greedy_caption(model, test_features[image_id], tokenizer,
            metadata["max_caption_length"], metadata["cnn_output_dim"], min_words).split())
        beam_preds.append(beam_search_caption(model, test_features[image_id], tokenizer,
            metadata["max_caption_length"], metadata["cnn_output_dim"], beam_width, min_words).split())
    smooth = SmoothingFunction().method1
    result = {
        "evaluated_images": len(ids),
        "greedy_bleu_1": float(corpus_bleu(references, greedy_preds, weights=(1, 0, 0, 0), smoothing_function=smooth)),
        "greedy_bleu_4": float(corpus_bleu(references, greedy_preds, smoothing_function=smooth)),
        "beam_bleu_1": float(corpus_bleu(references, beam_preds, weights=(1, 0, 0, 0), smoothing_function=smooth)),
        "beam_bleu_4": float(corpus_bleu(references, beam_preds, smoothing_function=smooth)),
    }
    evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description="Train and run a Flickr8k image caption generator.")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--extract-features", action="store_true")
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--caption-image", type=Path)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--dropout-rate", type=float, default=0.25)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--lstm-units", type=int, default=256)
    parser.add_argument("--dense-units", type=int, default=256)
    parser.add_argument("--feature-batch-size", type=int, default=32)
    parser.add_argument("--limit-images", type=int)
    parser.add_argument("--evaluation-limit", type=int)
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--min-words", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    set_random_seeds(args.seed)
    paths = artifact_paths(args.limit_images)
    data = prepare_dataset(args.limit_images, args.seed)
    train_ids, val_ids, test_ids, train_caps, val_caps, test_caps, tokenizer = data
    print(f"Images: train={len(train_ids)}, validation={len(val_ids)}, test={len(test_ids)}")
    print(f"Captions: train={len(train_caps)}, validation={len(val_caps)}, test={len(test_caps)}")
    print(f"Vocabulary size: {len(tokenizer.word_index) + 1}")

    if args.check:
        print(f"TensorFlow: {tf.__version__}")
        print(f"Project: {BASE_DIR}")
        for key, path in paths.items():
            print(f"{key}: {'found' if path.exists() else 'missing'} - {path}")

    if args.extract_features:
        extractor = build_feature_extractor()
        extract_image_features(extractor, train_ids | val_ids | test_ids,
                               save_path=paths["features"], batch_size=args.feature_batch_size,
                               force_rebuild=args.force_extract)

    if args.train:
        if not paths["features"].exists():
            raise FileNotFoundError("Run --extract-features before --train.")
        features = load_pickle(paths["features"])
        if not (train_ids | val_ids).issubset(features):
            raise ValueError("Feature cache is incomplete. Run --extract-features again.")
        train_features = {k: features[k] for k in train_ids}
        val_features = {k: features[k] for k in val_ids}
        model, history, max_len, cnn_dim = train_model(
            train_caps, val_caps, train_features, val_features, tokenizer,
            args.epochs, args.batch_size, paths["checkpoint"], args.embedding_dim,
            args.lstm_units, args.dense_units, args.dropout_rate, args.learning_rate)
        model.save(paths["model"])
        save_pickle(paths["tokenizer"], tokenizer)
        save_pickle(paths["metadata"], {"max_caption_length": max_len, "cnn_output_dim": cnn_dim,
            "limit_images": args.limit_images, "beam_width": args.beam_width, "min_words": args.min_words})
        save_history(history, paths["history"])
        plot_history(history, paths["plot"])
        print(f"Saved model: {paths['model']}")

    if args.evaluate:
        model, saved_tokenizer, metadata = load_trained_components(paths)
        features = load_pickle(paths["features"])
        test_features = {k: features[k] for k in test_ids if k in features}
        if len(test_features) != len(test_ids):
            raise ValueError("Test features are missing. Run --extract-features again.")
        evaluate_bleu_scores(model, saved_tokenizer, metadata, test_ids, test_features,
                             test_caps, paths["evaluation"], args.beam_width,
                             args.min_words, args.evaluation_limit)

    if args.caption_image:
        if not args.caption_image.is_file():
            raise FileNotFoundError(args.caption_image)
        result = generate_caption_for_image_path(args.caption_image, paths,
                                                 args.beam_width, args.min_words)
        print("Greedy:", result["greedy"]["caption"])
        print("Beam:", result["beam"]["caption"])


if __name__ == "__main__":
    main()
