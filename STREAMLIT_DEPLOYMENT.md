# Streamlit Deployment Notes

## Before deployment

Train the model using `image_caption_generator.py`. The Streamlit app expects
the following default files:

- `artifacts/caption_model_full.keras`
- `artifacts/tokenizer_full.pkl`
- `artifacts/metadata_full.pkl`

These files must come from the same training run.

The app also creates the InceptionV3 feature extractor using ImageNet weights.
The first run may download those weights.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploying

The trained model can be large. Do not commit the Flickr8k dataset or feature
cache to GitHub. Store the model artifacts using an appropriate large-file or
model-hosting service if they exceed your repository or deployment limits, and
then add a download step to the app for those exact artifact files.

Do not use the older `image_caption_model.keras` file with this version unless
it was trained with the exact architecture and preprocessing in
`image_caption_generator.py`.
