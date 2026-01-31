import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import streamlit as st
import yaml


# Initialize Global Configuration in Session State
if "cfg" not in st.session_state:
    config_path = "app/config.yaml"
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            st.session_state.cfg = yaml.safe_load(f)
    else:
        # Fallback defaults if file is missing
        st.session_state.cfg = {
            "model": {"batch_size": 32},
            "detection": {
                "size": 224,
                "stride": 56,
                "threshold": 0.65,
                "iou_threshold": 0.3,
            },
            "paths": {"output_dir": "outputs"},
        }

# Define Pages
config_pg = st.Page("pages/config_page.py", title="1. Target Calibration")
run_pg = st.Page("pages/run_page.py", title="2. Run Detection")

# Setup Navigation
st.set_page_config(page_title="OmniMatch CV", layout="wide")
pg = st.navigation([config_pg, run_pg])
pg.run()
