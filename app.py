import os
import tempfile
from pathlib import Path
from huggingface_hub import hf_hub_download
import streamlit as st
from PIL import Image, UnidentifiedImageError
from image_caption_generator import (
    artifact_paths, build_feature_extractor,
    generate_caption_for_image_path, load_trained_components,
)

LIMIT_TEXT = os.getenv("CAPTION_LIMIT_IMAGES", "").strip()
LIMIT_IMAGES = int(LIMIT_TEXT) if LIMIT_TEXT else None
BEAM_WIDTH = int(os.getenv("CAPTION_BEAM_WIDTH", "5"))
MIN_WORDS = int(os.getenv("CAPTION_MIN_WORDS", "3"))

st.set_page_config(page_title="Image Caption Generator", page_icon="📷", layout="centered")
st.title("Image Caption Generator")
st.write("Upload an image to generate a caption using an InceptionV3 image encoder and LSTM decoder.")

@st.cache_resource(show_spinner="Loading trained model...")
def load_components():
    paths = artifact_paths(LIMIT_IMAGES)

    paths["model"] = Path(hf_hub_download(
        repo_id="anushmita/image-caption-generator",
        filename="caption_model_full.keras"
    ))

    paths["tokenizer"] = Path(hf_hub_download(
        repo_id="anushmita/image-caption-generator",
        filename="tokenizer_full.pkl"
    ))

    paths["metadata"] = Path(hf_hub_download(
        repo_id="anushmita/image-caption-generator",
        filename="metadata_full.pkl"
    ))

    model, tokenizer, metadata = load_trained_components(paths)
    extractor = build_feature_extractor()
    return paths, model, tokenizer, metadata, extractor

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
        if st.button("Generate caption", type="primary"):
            temp_path = None
            try:
                paths, model, tokenizer, metadata, extractor = load_components()
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp:
                    temp_path = Path(temp.name)
                image.save(temp_path, format="JPEG")
                with st.spinner("Generating captions..."):
                    result = generate_caption_for_image_path(
                        temp_path, paths, BEAM_WIDTH, MIN_WORDS,
                        feature_extractor=extractor, model=model,
                        tokenizer=tokenizer, metadata=metadata,
                    )
                st.subheader("Generated captions")
                st.markdown("**Greedy Search**")
                st.success(result["greedy"]["caption"].capitalize() or "No caption generated.")
                st.markdown("**Beam Search**")
                st.success(result["beam"]["caption"].capitalize() or "No caption generated.")
                st.caption("Greedy selects the next word with the highest probability. Beam Search compares several candidate sequences.")
            except FileNotFoundError as exc:
                st.error(f"{exc}\n\nTrain the model first and check the artifacts folder.")
            except Exception as exc:
                st.error(f"Could not generate a caption: {exc}")
            finally:
                if temp_path and temp_path.exists():
                    temp_path.unlink()
    except (UnidentifiedImageError, OSError):
        st.error("The uploaded file could not be read as an image.")
else:
    st.info("Upload an image to get started.")
