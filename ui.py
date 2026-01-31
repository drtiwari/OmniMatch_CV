import io
import requests
import streamlit as st
from PIL import Image, ImageDraw
import pandas as pd
from src.img_preprocessing import preprocess

# --- Page Config ---
st.set_page_config(page_title="OmniMatch CV", layout="wide")
st.title("🛰️ OmniMatch CV: Universal Object Detection")

# --- Sidebar Configuration ---
st.sidebar.header("Settings")
API_URL = st.sidebar.text_input("Backend URL", "http://localhost:8000/detect")

# --- Image Upload ---
uploaded_file = st.file_uploader("Upload an Image", type=["png", "jpg", "jpeg"])

if uploaded_file:
    # 1. Show Original Image
    img_bytes = uploaded_file.read()
    original_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(original_img, width="stretch")

    # 2. Show Post-Processed Image (Simulation of Backend Logic)
    with col2:
        st.subheader("Preprocessed (CLAHE/Filter)")
        processed_img = preprocess(original_img)
        st.image(processed_img, width="stretch")

    # --- Run Detection ---
    if st.button("Run Detection"):
        with st.spinner("Analyzing image..."):
            # Send to FastAPI
            files = {"file": (uploaded_file.name, img_bytes, uploaded_file.type)}
            response = requests.post(API_URL, files=files)

            if response.status_code == 200:
                data = response.json()
                detections = data.get("detections", [])

                # 3. Draw Bounding Boxes
                annotated_img = original_img.copy()
                draw = ImageDraw.Draw(annotated_img)

                for det in detections:
                    box = det["box"]
                    draw.rectangle(
                        [box["x1"], box["y1"], box["x2"], box["y2"]],
                        outline="lime",
                        width=5,
                    )

                st.divider()
                st.subheader("Final Detections")
                st.image(annotated_img, width="stretch")

                # 4. Detected Coordinates in Table
                if detections:
                    st.subheader("Detection Data")
                    df = pd.DataFrame(
                        [
                            {
                                "x1": d["box"]["x1"],
                                "y1": d["box"]["y1"],
                                "x2": d["box"]["x2"],
                                "y2": d["box"]["y2"],
                                "Score": d["score"],
                            }
                            for d in detections
                        ]
                    )
                    st.dataframe(df, width="stretch")
                else:
                    st.info("No objects detected above the threshold.")
            else:
                st.error(f"API Error: {response.status_code}")
