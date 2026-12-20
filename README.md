# Image Caption Generator Using InceptionV3 and LSTM

An image captioning application that generates natural-language descriptions
for images using a pretrained **InceptionV3 CNN encoder** and an **LSTM-based
decoder**. The project uses the Flickr8k image-caption dataset.

## Project structure

Keep the main training script exactly as supplied and save it in the project
root with this filename: `image_caption_generator.py`.

```text
Image-Caption-Generator/
├── image_caption_generator.py   # Main training and evaluation script (keep unchanged)
├── prepare_dataset.py           # Converts Flickr8k files to the expected format
├── app.py                       # Streamlit application
├── requirements.txt
├── README.md
├── ALGORITHM.md
├── .gitignore
├── images/                      # Local Flickr8k images; do not commit
├── captions.txt                 # Prepared captions; do not commit
└── artifacts/                   # Created by the training script
    ├── image_features_full.pkl
    ├── tokenizer_full.pkl
    ├── caption_model_full.keras
    ├── caption_model_best_full.keras
    ├── metadata_full.pkl
    ├── history_full.json
    ├── evaluation_full.json
    └── training_loss_full.png
```

The training script uses the `images/`, `captions.txt` and `artifacts/` paths
relative to its own location.

## Model architecture

1. **Image encoder:** InceptionV3 with ImageNet weights, its classification
   head removed, and global average pooling. It produces a 2,048-dimensional
   feature vector for each image.
2. **Text decoder:** An Embedding layer followed by an LSTM.
3. **Fusion and prediction:** The image representation and caption
   representation are added, passed through Dense layers, and sent to a
   softmax output layer that predicts the next word.

The model is trained on partial caption sequences. At each training step,
the model receives image features and the words generated so far, then learns
to predict the next word.

## Dataset preparation

The training script expects:

- An `images/` folder containing the image files.
- A pipe-separated `captions.txt` file with exactly these column names:
  `image_name` and `caption_text`.

If your Flickr8k download has an `Images/` folder and a CSV/TSV captions file,
run the helper script from the project root:

```bash
python prepare_dataset.py --images-source "PATH/TO/Images" --captions-source "PATH/TO/captions.txt"
```

For example, on Windows:

```bash
python prepare_dataset.py --images-source "D:\Datasets\Flickr8k\Images" --captions-source "D:\Datasets\Flickr8k\captions.txt"
```

The helper copies images into `images/` and creates the required
pipe-separated `captions.txt`. It also supports Flickr8k token files in which
each row contains `image.jpg#0`, a tab, and a caption.

Do not start training until the helper reports that caption rows match the
available image filenames.

## Installation

Use Python 3.10 or 3.11 for the pinned TensorFlow environment.

```bash
python -m venv .venv
```

Activate the environment, then install packages:

```bash
pip install -r requirements.txt
```

## Training workflow

Run commands from the project root.

### 1. Check the dataset and environment

```bash
python image_caption_generator.py --check
```

### 2. Extract InceptionV3 features

```bash
python image_caption_generator.py --extract-features
```

Feature extraction can take time. The script saves feature batches so that
completed work can be reused if extraction is interrupted.

### 3. Train the caption model

```bash
python image_caption_generator.py --train --epochs 15
```

### 4. Evaluate with BLEU

```bash
python image_caption_generator.py --evaluate
```

The evaluation writes BLEU-1 and BLEU-4 scores and sample predictions to
`artifacts/evaluation_full.json`.

### 5. Generate a caption from the command line

```bash
python image_caption_generator.py --caption-image "PATH/TO/your_image.jpg"
```

The script reports both Greedy Search and Beam Search captions.

### Quick smoke test

For a smaller test run, use the same `--limit-images` value in every command:

```bash
python image_caption_generator.py --extract-features --limit-images 500
python image_caption_generator.py --train --epochs 2 --limit-images 500
python image_caption_generator.py --evaluate --limit-images 500 --evaluation-limit 20
```

This is only a pipeline test, not a full model-quality experiment. The Streamlit
app can use these subset artifacts by setting `CAPTION_LIMIT_IMAGES=500` before
starting the app. Leave that variable unset to use the full-dataset artifacts.

## Run the Streamlit application

The app loads the model, tokenizer and metadata created by the training script.
It does not train the model when a visitor uploads an image.

```bash
streamlit run app.py
```

The default app expects these files in `artifacts/`:

- `caption_model_full.keras`
- `tokenizer_full.pkl`
- `metadata_full.pkl`

They must all come from the same training run. If you trained with
`--limit-images 500`, set `CAPTION_LIMIT_IMAGES=500` before launching Streamlit.

## Important compatibility note

The current app is designed for the artifact names and model inputs created by
`image_caption_generator.py`. It does not use the older
`image_caption_model.keras`, `caption_config.json`, `startseq`/`endseq`, or
`image_input`/`text_input` format.

The new script uses `start` and `end`, and saves its own model, tokenizer and
metadata files. Retrain using the new script before running this app. An older
model file cannot be assumed to be compatible.

## Evaluation and reporting

Record the actual results from your own run:

- Number of images used for training, validation and testing.
- Training and validation loss.
- BLEU-1 and BLEU-4 scores.
- A few generated captions alongside their reference captions.

Do not invent or estimate scores in the README. BLEU measures n-gram overlap
with reference captions and does not fully measure whether a caption is
visually or semantically correct.

## Notes

- The Flickr8k dataset and generated artifacts are excluded from Git by default.
- The InceptionV3 ImageNet weights may be downloaded automatically the first
  time the feature extractor is created.
- The model, tokenizer and metadata must be kept together as one training run.
- The training script is the source of truth for the implementation details.
