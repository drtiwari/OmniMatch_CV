import io
import os
import json
import requests
import streamlit as st
from PIL import Image, ImageDraw
import pandas as pd
from datetime import datetime
from src.img_preprocessing import preprocess

st.title("Inference Engine")

# 1. Display current active settings
st.sidebar.markdown(
    f"**Active Config**: Size {st.session_state.cfg['detection']['size']}px | "
    f"Stride {st.session_state.cfg['detection']['stride']}px | "
    f"Threshold {st.session_state.cfg['detection']['threshold']}"
)

# 2. Setup Results Directory (Flattened)
res_dir = st.session_state.cfg["paths"].get("result_dir")
os.makedirs(res_dir, exist_ok=True)

# 3. Sidebar UI
API_URL = st.sidebar.text_input("Backend URL", "http://localhost:8000/detect")

# 4. Image Upload
uploaded_file = st.file_uploader(
    "Upload Image for Full Scan", type=["png", "jpg", "jpeg"]
)

if uploaded_file:
    img_bytes = uploaded_file.read()
    original_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Target Image")
        st.image(original_img, width="stretch")
    with col2:
        st.subheader("Preprocessing Preview")
        st.image(preprocess(original_img), width="stretch")

    # --- Run Detection ---
    if st.button("Start Global Search"):
        with st.spinner("Analyzing image..."):
            # Prepare files and dynamic params
            files = {"file": (uploaded_file.name, img_bytes, uploaded_file.type)}
            params = {
                "size": st.session_state.cfg["detection"]["size"],
                "stride": st.session_state.cfg["detection"]["stride"],
                "threshold": st.session_state.cfg["detection"]["threshold"],
            }

            try:
                response = requests.post(
                    API_URL, files=files, params=params, timeout=300
                )

                if response.status_code == 200:
                    data = response.json()
                    detections = data.get("detections", [])

                    # 5. Filename setup with timestamp
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    base_name = os.path.splitext(uploaded_file.name)[0]

                    # 6. Create Annotated Image
                    annotated_img = original_img.copy()
                    draw = ImageDraw.Draw(annotated_img)
                    for det in detections:
                        box = det["box"]
                        score = det["score"]

                        # Define coordinates
                        shape = [box["x1"], box["y1"], box["x2"], box["y2"]]

                        # 2. Draw Bounding Box
                        draw.rectangle(shape, outline="#39FF14", width=2)

                        # 3. Draw Label (Similarity Score)
                        label = f"{score:.2f}"

                        # Calculate text position (top-left of box)
                        # If the box is at the very top of the image, move label inside the box
                        text_y = box["y1"] - 18 if box["y1"] > 18 else box["y1"] + 2
                        text_pos = (box["x1"] + 2, text_y)

                        # Draw a small background for the score to ensure contrast
                        # Adjusted width to ~40px for just the 0.XX number
                        draw.rectangle(
                            [
                                text_pos[0] - 2,
                                text_pos[1],
                                text_pos[0] + 38,
                                text_pos[1] + 15,
                            ],
                            fill="#39FF14",
                        )

                        # Draw the numerical score
                        draw.text(text_pos, label, fill="black")

                    # Save PNG and display
                    img_filename = f"{base_name}_{timestamp}_res.png"
                    img_path = os.path.join(res_dir, img_filename)
                    annotated_img.save(img_path)

                    # 7. Create JSONL Metadata
                    jsonl_filename = f"{base_name}_{timestamp}_meta.jsonl"
                    jsonl_path = os.path.join(res_dir, jsonl_filename)

                    with open(jsonl_path, "w") as f:
                        for det in detections:
                            # Log the context alongside each box
                            entry = {
                                "source": uploaded_file.name,
                                "timestamp": timestamp,
                                "params": params,
                                "box": det["box"],
                                "score": det["score"],
                            }
                            f.write(json.dumps(entry) + "\n")

                    # --- Display Results ---
                    st.divider()
                    st.success(f"Detections Saved to `{res_dir}`")
                    st.image(
                        annotated_img,
                        caption=f"Found {len(detections)} objects",
                        width="stretch",
                    )

                    if detections:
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

                        # Provide download links for the saved artifacts
                        c1, c2 = st.columns(2)
                        with c1:
                            with open(img_path, "rb") as file:
                                st.download_button(
                                    "Download Result Image",
                                    file,
                                    file_name=img_filename,
                                )
                        with col2:
                            with open(jsonl_path, "rb") as file:
                                st.download_button(
                                    "Download JSONL Data",
                                    file,
                                    file_name=jsonl_filename,
                                )
                    else:
                        st.info("No objects detected.")

                else:
                    st.error(f"API Error: {response.text}")
            except Exception as e:
                st.error(f"System Error: {e}")
