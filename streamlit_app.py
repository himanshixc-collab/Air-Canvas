"""Web version of Air Canvas:  streamlit run streamlit_app.py"""
import threading
import time

import av
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from app import App, TextBox
from main import load_detector, read_hands

st.set_page_config(page_title="Air Canvas", layout="wide")


@st.cache_resource
def download_lock():
    return threading.Lock()  # stops two visitors downloading the model at once


class Processor:
    def __init__(self):
        with download_lock():
            self.detector = load_detector()
        self.lock = threading.Lock()  # video and buttons run on different threads
        self.app = None
        self.size = None
        self.swap = False
        self.last = None
        self.start, self.last_ms = time.time(), -1

    def recv(self, frame):
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
        # the browser may change resolution mid-call, so keep the first size
        if self.size is None:
            self.size = (img.shape[1], img.shape[0])
        img = np.ascontiguousarray(cv2.resize(img, self.size))
        w, h = self.size
        now = time.time()
        self.last_ms = ms = max(int((now - self.start) * 1000), self.last_ms + 1)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        hands = read_hands(self.detector.detect_for_video(image, ms), w, h, self.swap)
        with self.lock:
            self.app = self.app or App(w, h)
            self.app.update(hands, now)
            self.app.render(img, now)
            for name, p in hands.items():
                x, y = p[0].astype(int)
                cv2.circle(img, tuple(p[8].astype(int)), 8, (0, 255, 255), 2)
                cv2.putText(img, name, (int(x) - 25, int(y) + 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0), 2)
            self.last = img
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    # ---------- buttons (replace the keyboard keys) ----------
    def press(self, key):
        with self.lock:
            if self.app:
                self.app.finish_editing()
                self.app.key(ord(key))

    def set_text(self, text):
        with self.lock:
            if not self.app:
                return
            if self.app.editing is None:
                box = TextBox(np.array([self.app.w / 2, self.app.h / 2]) - self.app.pan, self.app.colour)
                self.app.items.append(box)
                self.app.editing = box
            self.app.editing.text = text
            self.app.finish_editing()


st.title("Air Canvas")
st.caption("Press START and allow the camera. Left hand = mode, right hand = action.")

ctx = webrtc_streamer(
    key="air-canvas",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=Processor,
    media_stream_constraints={"video": {"width": {"ideal": 960}, "height": {"ideal": 540}}, "audio": False},
    async_processing=True,
)

processor = ctx.video_processor
if processor:
    processor.swap = st.toggle("Swap left and right hands")
    one, two, three, four = st.columns(4)
    if one.button("Undo"):
        processor.press("z")
    if two.button("Clear all"):
        processor.press("c")
    if three.button("New text box"):
        processor.press("t")
    if four.button("Take screenshot") and processor.last is not None:
        st.session_state.shot = cv2.imencode(".png", processor.last)[1].tobytes()
    with st.form("text", clear_on_submit=True):
        text = st.text_input("Text for the selected box (or a new one)")
        if st.form_submit_button("Add text") and text.strip():
            processor.set_text(text)

if "shot" in st.session_state:
    st.download_button("Download screenshot", st.session_state.shot, "air_canvas.png", "image/png")

with st.expander("Gestures"):
    st.markdown("""
| Feature | Left | Right |
|---|---|---|
| Draw | Open palm | 1 finger |
| Stop drawing | Fist | 1 finger |
| Erase lines | Fist | Fist, move over lines |
| Change colour | Any | 1 finger on the colour bar |
| Move object | Fist | Peace sign on it |
| Resize | Fist | Peace sign, spread or close fingers |
| Move canvas | Peace | Peace |
| 3D menu | Any | Open palm on drawing 3 sec |
| Rotate 3D | Open | Open palm on shape, move |
| Stretch | Pinch | Pinch |
| Quick 3D | Open or fist | Pinch a closed shape and pull |
| New text | Index finger | Index finger, making a T |
| Edit text | Any | Thumbs up on the text |
""")
