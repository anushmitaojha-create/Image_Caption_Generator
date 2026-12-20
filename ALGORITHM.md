# Algorithm Documentation — Image Caption Generator

## 1. Overview

This project generates a natural-language caption for an input image using an
encoder-decoder deep-learning architecture.

- **Encoder:** InceptionV3 extracts a 2,048-dimensional visual feature vector.
- **Decoder:** An LSTM processes the caption words generated so far.
- **Prediction layer:** A softmax layer estimates the next word in the caption.

The dataset used by the project is Flickr8k.

## 2. Dataset loading and validation

1. Read `captions.txt` as a pipe-separated file.
2. Require the columns `image_name` and `caption_text`.
3. Remove missing captions.
4. Clean each caption by converting it to lowercase, removing non-letter
   characters, and normalizing whitespace.
5. Add the special tokens `start` and `end`.
6. Keep only captions whose image files exist in the `images/` directory.
7. Split unique image filenames into training, validation and test sets.
   Splitting by image prevents captions for the same image from appearing in
   different sets.

## 3. Tokenization

1. Fit a Keras Tokenizer on training captions only.
2. Assign an integer ID to each word.
3. Use the tokenizer's out-of-vocabulary token for unseen words.
4. Determine the maximum caption length from the training captions.
5. Convert captions to integer sequences and pad them to the maximum length.

## 4. Image preprocessing and feature extraction

For each image:

1. Load the image.
2. Resize it to 299 × 299 pixels.
3. Convert it to a numerical array.
4. Apply InceptionV3 preprocessing.
5. Pass it through InceptionV3 with ImageNet weights, without the classification
   head and with global average pooling.
6. Store the resulting 2,048-dimensional feature vector against the image
   filename.

Feature vectors are cached in a pickle file so that completed extraction can
be reused.

## 5. Training sequence preparation

For a caption such as:

`start a dog runs through grass end`

the training process creates partial sequences:

| Input sequence | Target word |
|---|---|
| `start` | `a` |
| `start a` | `dog` |
| `start a dog` | `runs` |
| `start a dog runs` | `through` |

Each partial text sequence is paired with the feature vector of its image.
The target is the next word's integer ID.

## 6. Model architecture

### Image branch

1. Accept a 2,048-dimensional InceptionV3 feature vector.
2. Apply Batch Normalization.
3. Project the vector through a ReLU Dense layer.
4. Apply Dropout and another Batch Normalization layer.

### Caption branch

1. Accept a padded integer sequence.
2. Convert token IDs into vectors using an Embedding layer.
3. Apply Dropout.
4. Pass the sequence through an LSTM layer.

### Fusion and output

1. Add the image and caption representations.
2. Apply a ReLU Dense layer.
3. Apply Dropout.
4. Use a softmax output layer to predict a probability for every vocabulary
   word.

The model is compiled with sparse categorical cross-entropy and the Adam
optimizer.

## 7. Model training

1. Generate batches of image-feature and partial-caption inputs.
2. Train the model to predict the next word.
3. Monitor validation loss.
4. Save the best checkpoint using ModelCheckpoint.
5. Use EarlyStopping to stop when validation loss no longer improves.
6. Apply the learning-rate scheduler.
7. Save the final model, tokenizer, metadata and training history.
8. Plot training and validation loss.

## 8. Caption generation

The application extracts InceptionV3 features from an uploaded image and
generates a caption using one of two decoding methods.

### Greedy Search

1. Start with the token `start`.
2. Predict the next-word probability distribution.
3. Apply the repetition penalty and block invalid/repeated tokens.
4. Select the highest-ranked valid next word.
5. Append the word to the current sequence.
6. Stop when `end` is generated or the maximum caption length is reached.

### Beam Search

1. Start with a sequence containing the `start` token.
2. Expand each active candidate with several high-probability next words.
3. Accumulate log probabilities.
4. Apply length normalization when ranking candidate sequences.
5. Keep only the best candidates up to the configured beam width.
6. Return the highest-scoring completed candidate.

## 9. Evaluation

1. Keep the test images separate from training and validation images.
2. Generate captions for test images using Greedy Search and Beam Search.
3. Compare generated captions against the human-written reference captions.
4. Calculate corpus BLEU-1 and BLEU-4 using NLTK.
5. Save the scores and example predictions in the evaluation JSON file.

BLEU is an automatic n-gram overlap metric. It is useful for comparison but
does not fully capture semantic correctness or image understanding.

## 10. Overall pseudocode

```text
BEGIN

Load and validate the Flickr8k captions and image files.
Clean captions and add start/end tokens.
Split unique image IDs into train, validation and test sets.
Fit the tokenizer using training captions.

Load pretrained InceptionV3.
For each image:
    Resize and preprocess the image.
    Extract the 2,048-dimensional feature vector.
    Cache the feature vector.

Build the image branch and LSTM caption branch.
Combine both branches and predict the next vocabulary word.
Train using partial caption sequences.
Monitor validation loss and save model artifacts.

For a new image:
    Preprocess the image.
    Extract InceptionV3 features.
    Generate a caption using Greedy Search and Beam Search.
    Display the generated captions.

Evaluate test predictions using BLEU-1 and BLEU-4.
Save evaluation results.

END
```

## 11. Generated artifacts

The training script creates files in `artifacts/`, including:

- Extracted image features.
- Trained Keras model and best checkpoint.
- Fitted tokenizer.
- Metadata such as maximum caption length and model dimensions.
- Training history and loss plot.
- BLEU evaluation results.

The model, tokenizer and metadata must come from the same training run.
