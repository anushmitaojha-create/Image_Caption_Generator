# Algorithm Documentation

## 1. Objective
Generate a natural-language description of an input image by combining visual features with a recurrent language model.

## 2. Dataset preparation
Flickr8k provides images and multiple human-written captions per image. `prepare_dataset.py` copies supported image files into `images/` and converts the caption source into `captions.txt` with two columns: `image_name` and `caption_text`.

## 3. Text preprocessing
Captions are lowercased, punctuation and non-alphabetic characters are removed, and repeated whitespace is normalized. The tokens `start` and `end` mark the beginning and end of each caption.

## 4. Dataset split
Unique image filenames are split into training, validation and test sets. Splitting by image prevents captions belonging to the same image from leaking across sets.

## 5. Feature extraction
Each image is resized to 299 × 299 pixels and preprocessed using the InceptionV3 preprocessing function. InceptionV3 pretrained on ImageNet is used without its classification head. Global average pooling produces a 2048-dimensional feature vector per image. Features are cached in a pickle file to avoid repeated extraction.

## 6. Caption model
The model has two input branches:
- Image branch: batch normalization, dense projection and dropout.
- Text branch: token embedding, dropout and LSTM.

The two branches are added, passed through a dense layer and dropout, and mapped to a vocabulary-sized softmax output.

## 7. Training
For each caption, progressively longer token prefixes are used as input and the next token is the target. The image feature vector is paired with each prefix. Sparse categorical cross-entropy is optimized using Adam. Early stopping and model checkpointing monitor validation loss.

## 8. Caption generation
Greedy Search repeatedly selects the highest-probability next token. Beam Search keeps several candidate sequences and chooses a high-scoring sequence. Generation stops at the end token or the maximum caption length.

## 9. Evaluation
BLEU-1 and BLEU-4 compare generated captions with the human reference captions in the held-out test set. These scores measure n-gram overlap and should be interpreted alongside manual inspection.

## 10. High-level pseudocode

```text
Read image-caption pairs
Clean captions and add start/end tokens
Split unique image IDs into train, validation and test
Fit tokenizer using training captions
Extract and cache InceptionV3 features
Build image and text input branches
Train LSTM caption decoder using next-word prediction
Save model, tokenizer and metadata
Generate captions with Greedy Search and Beam Search
Evaluate generated captions using BLEU-1 and BLEU-4
```
