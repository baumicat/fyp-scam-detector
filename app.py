import streamlit as st
import json
from main import analyze_content
import os
# streamlit run app.py
st.set_page_config(page_title="Scam & Deepfake Detector", layout="wide")

st.title("🛡️ Social Media Scam & Deepfake Detection")
st.markdown("Upload content (text, image, audio, or video) to analyze for scam likelihood.")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📤 Upload Content")
    
    # Text input
    text_input = st.text_area("📝 Paste text (caption, post, etc.)", height=100)
    
    # Image upload
    image_file = st.file_uploader("🖼️ Upload Image", type=["jpg", "jpeg", "png", "gif"])
    
    # Audio upload
    audio_file = st.file_uploader("🎵 Upload Audio", type=["wav", "mp3", "m4a"])
    
    # Video upload
    video_file = st.file_uploader("🎥 Upload Video", type=["mp4", "avi", "mov", "mkv"])

with col2:
    st.subheader("📊 Analysis Results")
    
    if st.button("🔍 Analyze", key="analyze_btn", use_container_width=True):
        if not (text_input or image_file or audio_file or video_file):
            st.warning("⚠️ Please provide at least one input (text, image, audio, or video)")
        else:
            # Save uploaded files temporarily
            temp_dir = "temp_uploads"
            os.makedirs(temp_dir, exist_ok=True)
            
            image_path = None
            audio_path = None
            video_path = None
            
            try:
                with st.spinner("Processing..."):
                    if image_file:
                        image_path = os.path.join(temp_dir, image_file.name)
                        with open(image_path, "wb") as f:
                            f.write(image_file.getbuffer())
                    
                    if audio_file:
                        audio_path = os.path.join(temp_dir, audio_file.name)
                        with open(audio_path, "wb") as f:
                            f.write(audio_file.getbuffer())
                    
                    if video_file:
                        video_path = os.path.join(temp_dir, video_file.name)
                        with open(video_path, "wb") as f:
                            f.write(video_file.getbuffer())
                    
                    # Run analysis
                    result = analyze_content(
                        text=text_input if text_input else None,
                        image_path=image_path,
                        audio_path=audio_path,
                        video_path=video_path
                    )
                
                # Display main result
                scam_likelihood = result['scam_likelihood']
                classification = result['classification']
                confidence = result['confidence']
                
                # Color based on likelihood
                if scam_likelihood > 0.7:
                    color = "🔴"
                    bg_color = "#ffcccc"
                elif scam_likelihood > 0.5:
                    color = "🟠"
                    bg_color = "#ffe6cc"
                else:
                    color = "🟢"
                    bg_color = "#ccffcc"
                
                st.markdown(f"""
                <div style="background-color: {bg_color}; padding: 20px; border-radius: 10px; border: 2px solid #999;">
                    <h2>{color} {classification}</h2>
                    <p><b>Scam Likelihood:</b> {scam_likelihood:.2%}</p>
                    <p><b>Confidence:</b> {confidence:.2%}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Per-modality breakdown
                st.subheader("📈 Per-Modality Analysis")
                per_modality = result['per_modality_analysis']
                
                cols = st.columns(4)
                modalities = ['text', 'image', 'audio', 'video']
                
                for idx, modality in enumerate(modalities):
                    with cols[idx]:
                        mod_data = per_modality[modality]
                        if mod_data['score'] is not None:
                            score = mod_data['score']
                            reason = mod_data['reason']
                            
                            # Color indicator
                            if score > 0.6:
                                indicator = "🔴"
                            elif score > 0.4:
                                indicator = "🟠"
                            else:
                                indicator = "🟢"
                            
                            st.metric(
                                label=f"{indicator} {modality.upper()}",
                                value=f"{score:.2%}",
                                delta=reason
                            )
                        else:
                            st.info(f"ℹ️ {modality.upper()}\nNot provided")
                
                # Top suspicious modality
                if result['top_suspicious_modality']:
                    st.warning(
                        f"⚠️ **Top Suspicious Modality:** {result['top_suspicious_modality'].upper()} "
                        f"({result['top_suspicious_score']:.2%})"
                    )
                
                # Cleanup
                for file_path in [image_path, audio_path, video_path]:
                    if file_path and os.path.exists(file_path):
                        os.remove(file_path)
            
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                import traceback
                st.error(traceback.format_exc())

st.markdown("---")
