# Image Caption Generator

An image captioning project using **InceptionV3** for image feature extraction and an **LSTM** decoder to generate natural-language descriptions.

## Features
- Flickr8k dataset preparation
- InceptionV3 image feature extraction
- LSTM-based caption generation
- Greedy Search and Beam Search decoding
- BLEU-1 and BLEU-4 evaluation
- Streamlit interface for uploading images

## Project files
- `image_caption_generator.py` — training, inference and evaluation
- `prepare_dataset.py` — converts Flickr8k files to the required format
- `app.py` — Streamlit interface
- `ALGORITHM.md` — algorithm explanation
- `STREAMLIT_DEPLOYMENT.md` — deployment notes

## Requirements
Use Python 3.10 or 3.11. TensorFlow 2.15.1 is pinned in `requirements.txt`.

```bash
python -m venv .venv
```

Activate it, then install dependencies:

```bash
pip install -r requirements.txt
```

## Prepare Flickr8k
Obtain the Flickr8k images and captions from a legitimate dataset source. The image folder and captions file should belong to the same dataset.

```bash
python prepare_dataset.py --images-source "PATH/TO/Flickr8k/Images" --captions-source "PATH/TO/Flickr8k.token.txt"
```

This creates `images/` and `captions.txt` in the project directory. The captions file uses the columns `image_name|caption_text`.

## Train
Run commands from the project root:

```bash
python image_caption_generator.py --check
python image_caption_generator.py --extract-features
python image_caption_generator.py --train --epochs 15
python image_caption_generator.py --evaluate
```

For a smaller initial test:

```bash
python image_caption_generator.py --extract-features --limit-images 500
python image_caption_generator.py --train --limit-images 500 --epochs 2
python image_caption_generator.py --evaluate --limit-images 500 --evaluation-limit 20
```

Use the same `--limit-images` value for every step in a run.

## Run the app
For the full model:

```bash
streamlit run app.py
```

For a model trained with `--limit-images 500`, set `CAPTION_LIMIT_IMAGES=500` before launching Streamlit.

## Generated artifacts
Training creates model, tokenizer, metadata, feature-cache, history, evaluation and plot files under `artifacts/`. These are generated locally and are not included in this source bundle.

## Notes
- The first InceptionV3 initialization may download ImageNet weights.
- Training time depends on hardware. A GPU is recommended.
- The model must be trained before the Streamlit app can generate captions.
- This project is an educational implementation; BLEU scores are automatic text-overlap metrics and do not fully measure caption quality.
