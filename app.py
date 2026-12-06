import math
import random
import time
import av
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

st.set_page_config(page_title="FaceTime Reactions Clone", layout="centered")
st.title("✨ FaceTime Hand Gesture Reactions")
st.markdown("""
Arahkan tangan Anda ke kamera dengan gestur berikut:
* 👎👎 **Dua Jempol ke Bawah:** Efek Hujan
* 🫶 **Hati dengan Dua Tangan:** Efek Cinta / Love
* 👍👍 **Dua Jempol ke Atas:** Efek Kembang Api
* 🤟 **Gestur Rock / Metal:** Efek Laser Pesta
""")

# Inisialisasi MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_selfie = mp.solutions.selfie_segmentation


def hitung_jarak(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def deteksi_gestur(hand_landmarks_list):
    if not hand_landmarks_list:
        return "NONE"

    # Gestur 2 tangan membentuk hati (Love)
    if len(hand_landmarks_list) == 2:
        h1 = hand_landmarks_list[0].landmark
        h2 = hand_landmarks_list[1].landmark
        if (
            hitung_jarak(h1[4], h2[4]) < 0.08
            and hitung_jarak(h1[8], h2[8]) < 0.08
        ):
            return "LOVE"

    thumbs_up, thumbs_down, rock_sign = 0, 0, 0
    for hand_lms in hand_landmarks_list:
        lm = hand_lms.landmark
        telunjuk = lm[8].y < lm[6].y
        tengah = lm[12].y < lm[10].y
        manis = lm[16].y < lm[14].y
        kelingking = lm[20].y < lm[18].y

        if telunjuk and kelingking and not tengah and not manis:
            rock_sign += 1

        if not telunjuk and not tengah and not manis and not kelingking:
            if lm[4].y < lm[3].y < lm[2].y:
                thumbs_up += 1
            elif lm[4].y > lm[3].y > lm[2].y:
                thumbs_down += 1

    if rock_sign >= 1:
        return "LASER"
    if thumbs_up >= 2:
        return "FIREWORKS"
    if thumbs_down >= 2:
        return "RAIN"
    return "NONE"


def gambar_hati(img, x, y, size, color):
    pts = []
    for t in np.linspace(0, 2 * np.pi, 30):
        hx = 16 * (np.sin(t) ** 3)
        hy = -(
            13 * np.cos(t)
            - 5 * np.cos(2 * t)
            - 2 * np.cos(3 * t)
            - np.cos(4 * t)
        )
        pts.append([int(x + hx * size), int(y + hy * size)])
    cv2.fillPoly(img, [np.array(pts, np.int32)], color)


class ReactionProcessor(VideoProcessorBase):

    def __init__(self):
        self.hands = mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        self.segment = mp_selfie.SelfieSegmentation(model_selection=1)
        self.particles = []
        self.active_effect = "NONE"
        self.effect_timer = 0

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w, _ = img.shape
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        hand_results = self.hands.process(rgb)
        seg_results = self.segment.process(rgb)
        mask = seg_results.segmentation_mask > 0.5

        gestur = deteksi_gestur(hand_results.multi_hand_landmarks)
        if gestur != "NONE":
            self.active_effect = gestur
            self.effect_timer = time.time() + 2.5

        if time.time() > self.effect_timer:
            self.active_effect = "NONE"
            self.particles.clear()

        bg_layer = img.copy()

        # 1. EFEK HUJAN
        if self.active_effect == "RAIN":
            bg_layer = cv2.convertScaleAbs(bg_layer, alpha=0.55, beta=-20)
            for _ in range(15):
                self.particles.append(
                    [random.randint(0, w), 0, random.randint(15, 25)]
                )
            for p in self.particles[:]:
                cv2.line(
                    bg_layer,
                    (p[0], p[1]),
                    (p[0] - 4, p[1] + 20),
                    (220, 220, 255),
                    1,
                )
                p[1] += p[2]
                if p[1] > h:
                    self.particles.remove(p)

        # 2. EFEK LOVE / HATI
        elif self.active_effect == "LOVE":
            pink_tint = np.full(bg_layer.shape, (180, 150, 255), dtype=np.uint8)
            bg_layer = cv2.addWeighted(bg_layer, 0.75, pink_tint, 0.25, 0)
            if random.random() < 0.35:
                self.particles.append([
                    random.randint(50, w - 50),
                    h,
                    random.uniform(0.8, 1.8),
                    random.randint(4, 8),
                ])
            for p in self.particles[:]:
                gambar_hati(bg_layer, p[0], p[1], p[2], (60, 40, 240))
                p[1] -= p[3]
                if p[1] < -30:
                    self.particles.remove(p)

        # 3. EFEK KEMBANG API
        elif self.active_effect == "FIREWORKS":
            bg_layer = cv2.convertScaleAbs(bg_layer, alpha=0.5, beta=-10)
            if random.random() < 0.12:
                cx, cy = (
                    random.randint(100, w - 100),
                    random.randint(50, h // 2),
                )
                warna = random.choice([
                    (0, 255, 255),
                    (255, 100, 255),
                    (100, 255, 100),
                    (255, 200, 50),
                ])
                for angle in range(0, 360, 15):
                    rad = math.radians(angle)
                    speed = random.uniform(3, 8)
                    self.particles.append([
                        cx,
                        cy,
                        math.cos(rad) * speed,
                        math.sin(rad) * speed,
                        warna,
                        25,
                    ])
            for p in self.particles[:]:
                cv2.circle(bg_layer, (int(p[0]), int(p[1])), 3, p[4], -1)
                p[0] += p[2]
                p[1] += p[3]
                p[5] -= 1
                if p[5] <= 0:
                    self.particles.remove(p)

        # 4. EFEK LASER PESTA
        elif self.active_effect == "LASER":
            bg_layer = cv2.convertScaleAbs(bg_layer, alpha=0.45, beta=-20)
            colors = [
                (0, 255, 0),
                (255, 0, 255),
                (0, 255, 255),
                (255, 150, 0),
                (0, 100, 255),
            ]
            for i in range(12):
                start_x = int(w * (i / 11))
                end_x = int((w / 2) + math.sin(time.time() * 4 + i) * (w / 2))
                cv2.line(
                    bg_layer, (start_x, 0), (end_x, h), colors[i % len(colors)], 2
                )

        output = np.where(mask[:, :, None], img, bg_layer)

        if hand_results.multi_hand_landmarks:
            for hand_lms in hand_results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    output,
                    hand_lms,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(
                        color=(0, 255, 0), thickness=2, circle_radius=3
                    ),
                    mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2),
                )

        cv2.putText(
            output,
            f"REACTION: {self.active_effect}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        return av.VideoFrame.from_ndarray(output, format="bgr24")


webrtc_streamer(
    key="facetime-reactions",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=ReactionProcessor,
    media_stream_constraints={"video": True, "audio": False},
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    },
    async_processing=True,
)
