# Image Caption Generator
### Teaching a computer to describe what it sees.

An image captioning project built using Deep Learning, InceptionV3, and an LSTM-based decoder.

The idea was simple: upload an image and see whether a model I trained could describe its contents in a sentence.

What followed involved learning about CNNs, sequence modelling, image features, model training, evaluation, and deployment.

This repository documents that process — including the implementation, the experiments, the problems I ran into, and the things I am still trying to improve.

---

## Why I Built This

I've been interested in understanding how AI systems work beyond simply using existing APIs.

I wanted to build something where I could understand the process behind the output: how an image is represented, how a model learns language patterns, and how those two things can work together.

Image captioning seemed like a good way to explore both computer vision and natural language processing in one project.

The question I wanted to investigate was:

**Can a model learn to look at an image and generate a meaningful sentence about it?**

That became the starting point for this project.

## What the Project Does

The application accepts an image and generates a short textual description.

It uses two main components:

- **InceptionV3:** Extracts visual features from the image using pretrained ImageNet weights.
- **LSTM:** Learns caption sequences and predicts the next word based on the image features and previously generated words.

The application also provides two caption-generation strategies:

- **Greedy Search:** Selects the most probable next word at each step.
- **Beam Search:** Keeps multiple candidate sequences while generating a caption.

I included both because I wanted to understand how different decoding strategies affect the final output.

## How I Approached It

### 01. Starting with the Dataset

I used the Flickr8k dataset, which contains images paired with human-written descriptions.

Working with the dataset involved more than just downloading images. I had to understand how the captions were structured, match filenames with images, clean the text, and prepare the data for training.

The dataset was divided into training, validation, and test sets.

| Split | Images | Captions |
|---|---:|---:|
| Training | 6,068 | 30,340 |
| Validation | 1,213 | 6,065 |
| Testing | 810 | 4,050 |
| **Total** | **8,091** | **40,455** |

Five captions with missing image files were skipped during dataset preparation.

### 02. Understanding the Image

An image contains far more information than can be directly passed into a language model.

I used pretrained InceptionV3 to extract a numerical feature representation of each image.

The network was configured without its final classification layer, using global average pooling to produce a 2,048-dimensional feature vector.

These features act as the visual input to the caption-generation model.

### 03. Teaching the Model to Generate Language

The next challenge was preparing the captions.

I cleaned the text, built a tokenizer, converted words into integer sequences, and added special start and end tokens.

The LSTM decoder learns to predict the next word using:

- The extracted image features.
- The words generated so far.

For example, given an image and the beginning of a caption, the model learns to predict what word should come next.

This process is repeated until the caption is complete.

### 04. Training and Debugging

This was one of the most interesting parts of the project.

I initially encountered a training issue involving LSTM sequence padding and TensorFlow's cuDNN implementation.

I had to investigate how the sequences were being prepared and make the padding consistent with the model's requirements.

After fixing the issue, I trained the model for up to 15 epochs, using validation loss and early stopping to retain the best weights.

The best validation loss recorded was approximately **3.2556**.

I also saved the trained model, tokenizer, metadata, and training history so that the application could use the trained components without having to train again.

### 05. Evaluating the Captions

I used BLEU scores to get an initial indication of how closely generated captions matched reference captions.

An initial evaluation on a small sample of 20 test images produced:

| Metric | Greedy Search | Beam Search |
|---|---:|---:|
| BLEU-1 | 0.6095 | 0.6478 |
| BLEU-4 | 0.1734 | 0.1701 |

These are preliminary results from a 20-image sample, not full test-set evaluation results.

They provide a starting point for comparison, but they do not tell the whole story about caption quality.

A caption can receive a reasonable evaluation score and still miss important details in an image.

That is something I want to investigate further.

### 06. Turning It into an Application

Once the model was trained, I wanted to make it usable outside a notebook.

I built a small Streamlit application where users can:

1. Upload an image.
2. Preview the uploaded image.
3. Generate a caption using Greedy Search.
4. Generate another caption using Beam Search.
5. Compare the generated descriptions.

The trained model files are hosted separately on Hugging Face, while the application is deployed using Streamlit Community Cloud.

This also gave me experience with model serialization, loading remote artifacts, dependency management, and deployment debugging.

---

## How the System Works

The overall workflow looks like this:

```text
             Input Image
                  |
                  v
          Image Preprocessing
                  |
                  v
             InceptionV3
                  |
                  v
          2048-D Image Features
                  |
                  |
                  v
          Image-Conditioned LSTM
                  ^
                  |
          Caption Tokenizer
                  |
                  v
         Next-Word Prediction
                  |
                  v
          Greedy / Beam Search
                  |
                  v
           Generated Caption
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | Deep learning and model training |
| InceptionV3 | Image feature extraction |
| LSTM | Caption sequence generation |
| NumPy | Numerical operations |
| Pandas | Dataset handling |
| Matplotlib | Training visualization |
| Pillow | Image processing |
| NLTK | BLEU evaluation |
| Scikit-learn | Dataset splitting |
| Streamlit | Web application |
| Hugging Face Hub | Hosting trained model files |

## Repository Structure

```text
Image_Caption_Generator/
│
├── app.py
├── image_caption_generator.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── Image_Caption_Generator.ipynb
```

Training artifacts and the Flickr8k dataset are stored separately rather than committed to this repository.

The trained model, tokenizer, and metadata are hosted in the Hugging Face repository.

## Try the Application

**GitHub Repository:**  
https://github.com/anushmitaojha-create/Image_Caption_Generator

**Hugging Face Model:**  
https://huggingface.co/anushmita/image-caption-generator

**Live Demo:**  
https://imagecaptiongenerator-dupmmeyobyvzjbnmgmbqbk.streamlit.app/

## Running the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/anushmitaojha-create/Image_Caption_Generator.git

cd Image_Caption_Generator
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application downloads the required trained model files from Hugging Face when they are needed.

## Things I Learned

This project helped me understand several concepts that I had previously encountered mostly in theory.

Some of the biggest takeaways were:

1. **Pretrained models are useful, but understanding their output matters.** Extracting image features is only one part of building a captioning system.
2. **Data preparation can affect the entire model.** Tokenization, sequence padding, and matching images with captions all matter.
3. **Training a model is an iterative process.** Debugging and understanding errors became just as important as writing the initial code.
4. **Evaluation metrics need context.** BLEU scores are useful, but they cannot fully measure whether a caption correctly describes an image.
5. **A working notebook is not the finished project.** Packaging the model, managing dependencies, and deploying an application introduced a different set of challenges.

## Current Limitations and Future Improvements

The project works end to end, but caption quality is not consistently reliable.

For example, during testing, an image of a colourful macaw produced a caption describing a boy sitting on grass.

That showed me that successfully running the model does not necessarily mean it understands every image correctly.

Some areas I would like to improve:

- Evaluate performance across the complete test set.
- Investigate incorrect visual predictions and feature extraction.
- Experiment with different decoder architectures.
- Improve caption fluency and object recognition.
- Compare generated captions against multiple human-written references.
- Explore attention-based image captioning models.

I have kept these as improvement goals rather than presenting them as completed features.

## A Final Note

This project started as an attempt to understand how computer vision and natural language processing could work together.

Along the way, I learned that building an AI application involves much more than choosing a model and running training.

There is data preparation, debugging, experimentation, evaluation, deployment, and a lot of small decisions that affect the final result.

It is not a perfect image captioning system, and I still have things I want to improve.

But it has been a valuable learning experience, and I hope this repository can also be useful to someone exploring deep learning for the first time.

**Feedback, suggestions, and constructive criticism are always welcome.**
