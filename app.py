import os
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from image_caption_generator import (
    artifact_paths,
    build_feature_extractor,
    generate_caption_for_image_path,
    load_trained_components,
)

PROJECT_DIR = Path(__file__).resolve().parent
LIMIT_VALUE = os.getenv("CAPTION_LIMIT_IMAGES", "").strip()
LIMIT_IMAGES = int(LIMIT_VALUE) if LIMIT_VALUE else None
BEAM_WIDTH = int(os.getenv("CAPTION_BEAM_WIDTH", "5"))
MIN_WORDS = int(os.getenv("CAPTION_MIN_WORDS", "3"))


st.set_page_config(
    page_title="Image Caption Generator",
    page_icon="📷",
    layout="centered",
)

st.title("Image Caption Generator")
st.write(
    "Upload an image and generate a description using an InceptionV3 "
    "image encoder and an LSTM caption decoder."
)


@st.cache_resource(show_spinner="Loading the trained caption model...")
def load_components():
    """Load model artifacts and the matching InceptionV3 feature extractor."""
    paths = artifact_paths(LIMIT_IMAGES)
    model, tokenizer, metadata = load_trained_components(paths)
    feature_extractor = build_feature_extractor()
    return paths, model, tokenizer, metadata, feature_extractor


uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG or PNG image.",
)

if uploaded_file is not None:
    try:
        uploaded_image = Image.open(uploaded_file).convert("RGB")
        st.image(uploaded_image, caption="Uploaded image", use_container_width=True)

        if st.button("Generate caption", type="primary"):
            temporary_path = None
            try:
                paths, model, tokenizer, metadata, feature_extractor = load_components()

                with tempfile.NamedTemporaryFile(
                    suffix=".jpg", delete=False
                ) as temporary_file:
                    temporary_path = Path(temporary_file.name)

                uploaded_image.save(temporary_path, format="JPEG")

                with st.spinner("Analyzing the image and generating captions..."):
                    results = generate_caption_for_image_path(
                        image_path=temporary_path,
                        paths=paths,
                        beam_width=BEAM_WIDTH,
                        min_words=MIN_WORDS,
                        feature_extractor=feature_extractor,
                        model=model,
                        tokenizer=tokenizer,
                        metadata=metadata,
                    )

                st.subheader("Generated captions")

                st.markdown("**Greedy Search**")
                greedy_caption = results["greedy"]["caption"]
                st.success(
                    greedy_caption.capitalize()
                    if greedy_caption
                    else "The model could not generate a caption."
                )

                st.markdown("**Beam Search**")
                beam_caption = results["beam"]["caption"]
                st.success(
                    beam_caption.capitalize()
                    if beam_caption
                    else "The model could not generate a caption."
                )

                st.caption(
                    "Greedy Search selects the most likely next word at each step. "
                    "Beam Search keeps several candidate sequences while generating."
                )

            except FileNotFoundError as error:
                st.error(
                    f"{error}\n\nTrain the model first and make sure the matching "
                    "model, tokenizer and metadata files are inside the artifacts folder."
                )
            except Exception as error:
                st.error(f"Could not generate a caption: {error}")
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

    except (UnidentifiedImageError, OSError):
        st.error("The uploaded file could not be read as an image.")
else:
    st.info("Upload an image to get started.")
