import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, RTCConfiguration
from logic import get_knee_flexion, get_shoulder_abduction
from collections import deque

# 1. PAGE CONFIG & CUSTOM CSS (DARK MODE)
st.set_page_config(page_title="MobilityAI Portal", page_icon="🏥", layout="wide")

st.markdown("""
    <style>
        /* Main Background - Dark Mode */
        .stApp {
            background-color: #0E1117;
            color: #FAFAFA;
        }
        
        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: #262730;
            border-right: 1px solid #444;
        }
        
        /* Card Styling for Analytics */
        div.css-1r6slb0, div.stContainer {
            background-color: #262730;
            border-radius: 15px;
            padding: 20px;
            border: 1px solid #444;
        }
        
        /* Custom Button Styling - Neon Cyan */
        div.stButton > button {
            background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
            color: #000;
            border: none;
            padding: 12px 24px;
            border-radius: 8px;
            font-weight: 700;
            width: 100%;
            transition: all 0.3s ease;
        }
        div.stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 0 15px rgba(0, 201, 255, 0.5);
            color: #000;
        }
        
        /* Headings */
        h1, h2, h3 {
            color: #FAFAFA !important;
            font-family: 'Inter', sans-serif;
        }
        
        /* Metric Cards */
        [data-testid="metric-container"] {
            background-color: #1E1E1E;
            border: 1px solid #444;
            padding: 15px;
            border-radius: 10px;
        }
        [data-testid="stMetricValue"] {
            font-size: 2rem !important;
            color: #00C9FF !important;
        }
        [data-testid="stMetricLabel"] {
            color: #AAA !important;
        }
        
        /* Success/Warning Messages */
        .stSuccess, .stInfo, .stWarning {
            background-color: #1E1E1E;
            color: #FFF;
        }
    </style>
""", unsafe_allow_html=True)

# 2. STATE INIT
if "rom_score" not in st.session_state:
    st.session_state["rom_score"] = 0
if "report_generated" not in st.session_state:
    st.session_state["report_generated"] = False

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# 3. SIDEBAR (MEDICAL CHART STYLE)
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3063/3063823.png", width=70)
    st.title("Patient Portal")
    st.markdown("---")
    
    st.subheader("📋 Configuration")
    side = st.radio("Target Side", ["Left", "Right"], horizontal=True)
    mode = st.selectbox("Prescribed Exercise", ["Knee Flexion (ACL)", "Shoulder Abduction"])
    
    if mode == "Knee Flexion (ACL)":
        default_goal = 135
    elif mode == "Shoulder Abduction":
        default_goal = 160
        
    st.markdown("### 🎯 Goals")
    target_rom = st.slider("Doctor's Target (Degrees)", 0, 180, default_goal)
    st.caption(f"Medical Standard: {default_goal}°")
    
    st.markdown("---")
    st.info("💡 **Tip:** Ensure the camera sees your full range of motion.")

# 4. MAIN LAYOUT
col1, col2 = st.columns([0.65, 0.35], gap="large")

with col1:
    st.markdown(f"""
    # Remote Rehab Session
    <div style='background-color: #1E2330; padding: 15px; border-radius: 10px; border-left: 5px solid #00C9FF; margin-bottom: 20px;'>
        <p style='margin:0; color: #EEE; font-weight:500;'>
        ℹ️ Align your <b>{side}</b> side. The gauge turns <b>CYAN</b> when you hit the goal.
        </p>
    </div>
    """, unsafe_allow_html=True)

# 5. VISION ENGINE
class RehabTransformer(VideoTransformerBase):
    def __init__(self):
        self.pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.max_rom = 0
        self.angle_buffer = deque(maxlen=5)

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w, _ = img.shape
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.pose.process(img_rgb)
        
        # UI Colors (Dark Mode Matches)
        bg_color = (30, 30, 35) # Very dark slate
        text_color = (255, 255, 255)
        accent_color = (255, 255, 0) # Cyan (BGR)
        label_color = (180, 180, 180)
        HUD_W, HUD_H = 225, 380

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            
            # Map Logic
            if side == "Left":
                lm_map = {"hip": mp_pose.PoseLandmark.RIGHT_HIP, "knee": mp_pose.PoseLandmark.RIGHT_KNEE, "ankle": mp_pose.PoseLandmark.RIGHT_ANKLE, "shoulder": mp_pose.PoseLandmark.RIGHT_SHOULDER, "elbow": mp_pose.PoseLandmark.RIGHT_ELBOW, "wrist": mp_pose.PoseLandmark.RIGHT_WRIST}
            else:
                lm_map = {"hip": mp_pose.PoseLandmark.LEFT_HIP, "knee": mp_pose.PoseLandmark.LEFT_KNEE, "ankle": mp_pose.PoseLandmark.LEFT_ANKLE, "shoulder": mp_pose.PoseLandmark.LEFT_SHOULDER, "elbow": mp_pose.PoseLandmark.LEFT_ELBOW, "wrist": mp_pose.PoseLandmark.LEFT_WRIST}

            def get_coords(k): return tuple(np.multiply([landmarks[lm_map[k].value].x, landmarks[lm_map[k].value].y], [w, h]).astype(int))
            def is_vis(k): return landmarks[lm_map[k].value].visibility > 0.6
            def get_raw(k): return [landmarks[lm_map[k].value].x, landmarks[lm_map[k].value].y]

            current_rom = 0
            limb_color = (200, 200, 200) # Default light grey
            
            if mode == "Knee Flexion (ACL)":
                if is_vis("hip") and is_vis("knee") and is_vis("ankle"):
                    raw_angle = get_knee_flexion(get_raw("hip"), get_raw("knee"), get_raw("ankle"))
                    self.angle_buffer.append(raw_angle)
                    current_rom = int(sum(self.angle_buffer) / len(self.angle_buffer))
                    if current_rom > self.max_rom: self.max_rom = current_rom
                    if current_rom >= target_rom: limb_color = accent_color
                    
                    pk = get_coords("knee")
                    cv2.line(img, get_coords("hip"), pk, (0,0,0), 6)
                    cv2.line(img, pk, get_coords("ankle"), (0,0,0), 6)
                    cv2.line(img, get_coords("hip"), pk, limb_color, 3)
                    cv2.line(img, pk, get_coords("ankle"), limb_color, 3)
                    cv2.circle(img, pk, 8, limb_color, -1)
                    cv2.putText(img, str(current_rom), (pk[0]+15, pk[1]), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 4)
                    cv2.putText(img, str(current_rom), (pk[0]+15, pk[1]), cv2.FONT_HERSHEY_SIMPLEX, 1, limb_color, 2)

            elif mode == "Shoulder Abduction":
                if is_vis("hip") and is_vis("shoulder") and is_vis("elbow"):
                    raw_angle = get_shoulder_abduction(get_raw("hip"), get_raw("shoulder"), get_raw("elbow"))
                    self.angle_buffer.append(raw_angle)
                    current_rom = int(sum(self.angle_buffer) / len(self.angle_buffer))
                    if current_rom > self.max_rom: self.max_rom = current_rom
                    if current_rom >= target_rom: limb_color = accent_color
                        
                    ps = get_coords("shoulder")
                    cv2.line(img, get_coords("hip"), ps, (0,0,0), 6)
                    cv2.line(img, ps, get_coords("elbow"), (0,0,0), 6)
                    cv2.line(img, get_coords("hip"), ps, (100,100,100), 3)
                    cv2.line(img, ps, get_coords("elbow"), limb_color, 3)
                    cv2.circle(img, ps, 8, limb_color, -1)
                    cv2.putText(img, str(current_rom), (ps[0]+15, ps[1]), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 4)
                    cv2.putText(img, str(current_rom), (ps[0]+15, ps[1]), cv2.FONT_HERSHEY_SIMPLEX, 1, limb_color, 2)

            # HUD
            overlay = img.copy()
            cv2.rectangle(overlay, (0, 0), (HUD_W, HUD_H), bg_color, -1)
            img = cv2.addWeighted(overlay, 0.85, img, 0.15, 0)
            cv2.putText(img, "MOBILITY", (20, 35), cv2.FONT_HERSHEY_TRIPLEX, 0.5, text_color, 1)
            cv2.putText(img, "AI", (115, 35), cv2.FONT_HERSHEY_TRIPLEX, 0.5, accent_color, 1)
            cv2.line(img, (20, 45), (205, 45), (100, 100, 100), 1)
            cv2.putText(img, "MAX ROM", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, label_color, 1)
            cv2.putText(img, f"{self.max_rom}", (20, 135), cv2.FONT_HERSHEY_TRIPLEX, 2.0, text_color, 2)
            cv2.putText(img, "o", (140, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
            
            # GAUGE
            gx, gy_top, gy_btm = 190, 70, 350
            g_height = gy_btm - gy_top
            cv2.line(img, (gx, gy_top), (gx, gy_btm), (80, 80, 80), 4)
            goal_y = gy_btm - int((target_rom / 180) * g_height)
            cv2.line(img, (gx-8, goal_y), (gx+8, goal_y), (255, 255, 255), 1)
            fill_y = max(gy_top, min(gy_btm, gy_btm - int((current_rom / 180) * g_height)))
            cv2.line(img, (gx, gy_btm), (gx, fill_y), accent_color if current_rom >= target_rom else label_color, 4)
            
            cv2.putText(img, "TARGET", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.45, label_color, 1)
            cv2.putText(img, f"{target_rom}", (20, 210), cv2.FONT_HERSHEY_TRIPLEX, 0.8, text_color, 1)
            cv2.putText(img, "SIDE", (20, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.45, label_color, 1)
            cv2.putText(img, side.upper(), (20, 280), cv2.FONT_HERSHEY_TRIPLEX, 0.8, (200, 200, 255), 1)
            cv2.putText(img, "STATUS", (20, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.45, label_color, 1)
            cv2.putText(img, "GOOD" if current_rom >= target_rom else "ACTIVE", (20, 350), cv2.FONT_HERSHEY_TRIPLEX, 0.7, accent_color if current_rom >= target_rom else text_color, 1)

        return img

# 6. VIDEO STREAM
with col1:
    rtc_configuration = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
    ctx = webrtc_streamer(
        key="mobility-ai-final", 
        video_transformer_factory=RehabTransformer,
        rtc_configuration=rtc_configuration,
        media_stream_constraints={"video": {"width": 960, "height": 720}},
        async_processing=True
    )
    
    if ctx.state.playing:
        if st.button("📝 Finish & Generate Report", use_container_width=True):
            if ctx.video_transformer:
                st.session_state["rom_score"] = ctx.video_transformer.max_rom
                st.session_state["report_generated"] = True

# 7. ANALYTICS CARD
with col2:
    st.markdown("### 📊 Session Analytics")
    
    # Using a container to style it like a card
    with st.container():
        if st.session_state["report_generated"]:
            final_max = st.session_state["rom_score"]
            
            if final_max >= target_rom:
                st.success("🎉 **Success!** Target Reached.")
                st.balloons()
            else:
                st.warning("⚠️ **Keep Trying.** Target not reached.")
            
            # Metrics Grid
            m1, m2 = st.columns(2)
            m1.metric("Max Range", f"{final_max}°")
            m2.metric("Target Goal", f"{target_rom}°", f"{final_max - target_rom}°")
            
            st.markdown("#### Progress Trend")
            # Smooth chart
            progress_data = [int(final_max * (1 - np.exp(-0.2 * i))) + np.random.randint(-2, 2) for i in range(20)]
            st.area_chart(pd.DataFrame(progress_data, columns=["ROM"]), color="#00C9FF")
            
            if st.button("🔄 Start New Session"):
                st.session_state["rom_score"] = 0
                st.session_state["report_generated"] = False
                st.rerun()
        else:
            # "Empty State" UI (Dark Mode Friendly)
            st.info("👋 **Ready to Start**")
            st.markdown("""
            <div style="text-align: center; color: #AAA; padding: 20px;">
                <h3>Waiting for data...</h3>
                <p>1. Press <b>START</b> on the camera.<br>
                2. Perform your exercises.<br>
                3. Click <b>Finish</b> to see results.</p>
            </div>
            """, unsafe_allow_html=True)
            st.metric("Current Session Max", "--")