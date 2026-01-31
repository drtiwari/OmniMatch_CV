import streamlit as st
from PIL import Image
from streamlit_cropper import st_cropper

st.title("Target Calibration")
st.write("Upload a sample image and use the cropper to measure the object size.")

uploaded_file = st.file_uploader("Upload Sample Image", type=["png", "jpg", "jpeg"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    W, H = img.size

    # Dynamic Max Limit based on Image Dimensions
    image_max_dim = min(W, H)

    # --- SIDEBAR: Parameters with Dynamic Limits ---
    st.sidebar.header("Pipeline Parameters")

    # Ensure current values don't exceed the newly uploaded image's bounds
    safe_size = min(st.session_state.cfg["detection"]["size"], image_max_dim)

    current_size = st.sidebar.number_input(
        "Final Detection Size (px)",
        min_value=32,
        max_value=image_max_dim,
        value=safe_size,
        step=1,
    )

    current_stride = st.sidebar.number_input(
        "Final Stride (px)",
        min_value=8,
        max_value=image_max_dim // 2,
        value=min(st.session_state.cfg["detection"]["stride"], image_max_dim // 2),
        step=1,
    )

    st.session_state.cfg["detection"]["threshold"] = st.sidebar.slider(
        "Confidence Threshold",
        0.1,
        1.0,
        float(st.session_state.cfg["detection"]["threshold"]),
    )

    # Sync to session state
    st.session_state.cfg["detection"]["size"] = current_size
    st.session_state.cfg["detection"]["stride"] = current_stride

    # --- MAIN: Visual Cropper ---
    # initial_coords as (left, top, right, bottom)
    s = current_size
    initial_coords = ((W - s) // 2, (H - s) // 2, (W + s) // 2, (H + s) // 2)

    box_coords = st_cropper(
        img,
        realtime_update=True,
        box_color="#39FF14",
        aspect_ratio=None,
        default_coords=initial_coords,
        return_type="box",
        key="measurement_cropper",
    )

    if box_coords:
        real_w, real_h = int(box_coords["width"]), int(box_coords["height"])
        measured_size = max(real_w, real_h)

        st.metric(label="Measured Size (Visual)", value=f"{measured_size} px")
        st.info(f"If this looks correct, enter **{measured_size}** in the sidebar.")

        with st.expander("Preview Model Input Signature"):
            left, top = box_coords["left"], box_coords["top"]
            patch = img.crop((left, top, left + real_w, top + real_h))
            # Show the 224x224 version the model actually processes
            st.image(patch.resize((224, 224)), caption="Upscaled Model Signature")

st.success(f"Config Synced: Size={st.session_state.cfg['detection']['size']}px")
