import streamlit as st
import cv2
import numpy as np
import os
import json
from pathlib import Path
import tempfile
from main import VideoSummarizationPipeline
import config
from PIL import Image

# Set page config
st.set_page_config(
    page_title="BriefCam-Style Video Summarizer",
    page_icon="🎥",
    layout="wide"
)

# Custom CSS for modern look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
    }
    .stProgress > div > div > div > div {
        background-color: #ff4b4b;
    }
    </style>
    """, unsafe_allow_html=True)

def main():
    st.title("🎥 BriefCam-Style Video Summarizer")
    st.markdown("### Person-Centric Video Summarization & Analytics")
    
    # Sidebar for configuration
    st.sidebar.header("Summarization Control")
    max_density = st.sidebar.slider("Simultaneous People (Density)", 1, 20, config.MAX_SUMMARY_DENSITY, 1)
    st.sidebar.info("Lower density makes the video longer but less cluttered.")
    
    st.sidebar.header("Detection Settings")
    conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 0.9, config.CONFIDENCE_THRESHOLD, 0.05)
    
    st.sidebar.subheader("Trajectory Visuals")
    show_trajectories = st.sidebar.checkbox("Show Trajectories", value=config.SHOW_TRAJECTORIES)
    traj_style = st.sidebar.selectbox("Line Style", ["dotted", "solid"], index=0 if config.TRAJECTORY_STYLE == "dotted" else 1)
    traj_smoothing = st.sidebar.slider("Smoothing Intensity", 1, 15, config.TRAJECTORY_SMOOTHING, 2)
    transparency = st.sidebar.slider("Person Transparency", 0.1, 1.0, config.TRANSPARENCY_ALPHA, 0.1)
    
    # File uploader
    uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov"])
    
    if uploaded_file is not None:
        video_name = Path(uploaded_file.name).stem
        
        # Save uploaded file to temp
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_file.read())
        video_path = tfile.name
        
        st.video(video_path)
        
        if st.button("Process Video"):
            # Update config temporarily
            config.CONFIDENCE_THRESHOLD = conf_threshold
            config.SHOW_TRAJECTORIES = show_trajectories
            config.TRANSPARENCY_ALPHA = transparency
            config.MAX_SUMMARY_DENSITY = max_density
            config.TRAJECTORY_STYLE = traj_style
            config.TRAJECTORY_SMOOTHING = traj_smoothing
            
            output_dir = os.path.join(config.OUTPUT_DIR, video_name)
            os.makedirs(output_dir, exist_ok=True)
            
            with st.spinner("Processing video... This may take a few minutes."):
                summarizer = VideoSummarizationPipeline()
                summarizer.process_video(
                    video_path, 
                    output_dir, 
                    save_intermediate=True,
                    video_name=video_name  # Use original name for outputs
                )
            
            st.success("Processing complete!")
            
            # Load results
            summary_video_path = os.path.join(output_dir, f"{video_name}_summary.mp4")
            composite_image_path = os.path.join(output_dir, f"{video_name}_composite.jpg")
            stats_path = os.path.join(output_dir, f"{video_name}_stats.json")
            
            # Display results
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Summary Video")
                if os.path.exists(summary_video_path):
                    st.video(summary_video_path)
                else:
                    st.error(f"Summary video not found at {summary_video_path}")
            
            with col2:
                st.subheader("Composite Image")
                if os.path.exists(composite_image_path):
                    img = Image.open(composite_image_path)
                    st.image(img, use_column_width=True)
                else:
                    st.error(f"Composite image not found at {composite_image_path}")
            
            # Person Investigation
            st.divider()
            st.subheader("🕵️ Person Investigation")
            
            if os.path.exists(stats_path):
                with open(stats_path, 'r') as f:
                    stats = json.load(f)
                
                person_ids = [p['track_id'] for p in stats.get('persons', [])]
                selected_id = st.selectbox("Select a Person ID to investigate", person_ids)
                
                if selected_id:
                    # Find person stats
                    person_info = next(p for p in stats['persons'] if p['track_id'] == selected_id)
                    st.write(f"**Timestamp:** {person_info['timestamp']}")
                    st.write(f"**Confidence:** {person_info['confidence']:.2f}")
                    
                    # Show person crops
                    crops_dir = os.path.join(output_dir, f"{video_name}_crops", f"person_{selected_id}")
                    if os.path.exists(crops_dir):
                        crop_files = sorted(os.listdir(crops_dir))
                        if crop_files:
                            st.write(f"Captured {len(crop_files)} frames for this person.")
                            # Show a gallery of crops
                            cols = st.columns(5)
                            for i, cf in enumerate(crop_files[:15]): # Show first 15
                                with cols[i % 5]:
                                    st.image(os.path.join(crops_dir, cf))
                    else:
                        st.warning("Individual crops not found. Make sure --save-intermediate was used.")

            # Analytics Dashboard
            st.divider()
            st.subheader("📊 Analytics Dashboard")
            if os.path.exists(stats_path):
                st.write(f"**Total unique persons detected:** {stats.get('total_persons', 0)}")
                st.write(f"**Original video duration:** {stats.get('video_duration_seconds', 0):.2f}s")
                
                # Simple table of persons
                st.dataframe(stats.get('persons', []))

if __name__ == "__main__":
    main()
