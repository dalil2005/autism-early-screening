"""
app.py
=======
موقع Flask بسيط: يرفع المستخدم فيديو قصير، والسيرفر يستخرج مؤشرات
حركية بحتة (تتبع نظرة العين التقريبي، حركة اليدين) باستخدام MediaPipe.

⚠️ هذا عرض تقني (computer vision) فقط.
لا يوجد هنا أي "درجة خطر" أو نتيجة تشخيصية مرتبطة بالفيديو المرفوع -
فقط أرقام خام تصف حركة الجسم والعين في الفيديو، لأغراض تعليمية.
"""

import os
import tempfile
import traceback

from flask import Flask, request, jsonify, send_from_directory
import cv2
import mediapipe as mp
import numpy as np

app = Flask(__name__, static_folder="static")

MAX_VIDEO_SECONDS = 30  # نحدد مدة أقصى لتفادي معالجة طويلة/ملفات ضخمة
ALLOWED_EXT = {"mp4", "mov", "avi", "webm"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands


def estimate_gaze_on_camera(face_landmarks):
    try:
        left_iris = face_landmarks.landmark[468]
        left_eye_left = face_landmarks.landmark[33]
        left_eye_right = face_landmarks.landmark[133]
        eye_width = abs(left_eye_right.x - left_eye_left.x)
        if eye_width == 0:
            return False
        iris_pos = (left_iris.x - left_eye_left.x) / eye_width
        return 0.35 < iris_pos < 0.65
    except (IndexError, AttributeError):
        return False


def hand_movement_magnitude(prev_landmarks, curr_landmarks):
    if prev_landmarks is None or curr_landmarks is None:
        return 0.0
    diffs = []
    for p, c in zip(prev_landmarks.landmark, curr_landmarks.landmark):
        diffs.append(np.hypot(p.x - c.x, p.y - c.y))
    return float(np.mean(diffs)) if diffs else 0.0


def process_video(video_path):
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    )
    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("تعذر فتح ملف الفيديو")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames_in_file = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frames = int(MAX_VIDEO_SECONDS * fps)

    eye_contact_frames = 0
    total_face_frames = 0
    hand_movement_events = 0
    prev_hand_landmarks = None
    movement_threshold = 0.02
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame_idx >= max_frames:
            break
        frame_idx += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        face_result = face_mesh.process(rgb)
        if face_result.multi_face_landmarks:
            total_face_frames += 1
            landmarks = face_result.multi_face_landmarks[0]
            if estimate_gaze_on_camera(landmarks):
                eye_contact_frames += 1

        hand_result = hands.process(rgb)
        if hand_result.multi_hand_landmarks:
            curr = hand_result.multi_hand_landmarks[0]
            movement = hand_movement_magnitude(prev_hand_landmarks, curr)
            if movement > movement_threshold:
                hand_movement_events += 1
            prev_hand_landmarks = curr

    cap.release()
    face_mesh.close()
    hands.close()

    duration_sec = frame_idx / fps if fps else 0
    duration_min = max(duration_sec / 60, 1e-6)

    face_detection_rate = round(total_face_frames / max(frame_idx, 1), 3)
    eye_contact_rate_of_face_frames = (
        round(eye_contact_frames / max(total_face_frames, 1), 3)
        if total_face_frames else 0.0
    )
    eye_contact_per_min = round(eye_contact_frames / duration_min, 2)
    hand_movement_per_min = round(hand_movement_events / duration_min, 2)

    return {
        "frames_analyzed": frame_idx,
        "video_duration_sec": round(duration_sec, 1),
        "face_detected_in_frames_pct": round(face_detection_rate * 100, 1),
        "eye_contact_events": eye_contact_frames,
        "eye_contact_per_minute": eye_contact_per_min,
        "eye_contact_ratio_when_face_visible_pct": round(eye_contact_rate_of_face_frames * 100, 1),
        "hand_movement_events": hand_movement_events,
        "hand_movement_events_per_minute": hand_movement_per_min,
        "note": "هذه أرقام خام لحركة العين واليد فقط - لا علاقة لها بأي تقييم صحي.",
    }


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/extract", methods=["POST"])
def extract():
    if "video" not in request.files:
        return jsonify({"error": "لم يتم إرفاق فيديو"}), 400

    file = request.files["video"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "صيغة الملف غير مدعومة (استخدم mp4/mov/avi/webm)"}), 400

    tmp_path = None
    try:
        suffix = os.path.splitext(file.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        result = process_video(tmp_path)
        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"صار خطأ أثناء المعالجة: {str(e)}"}), 500

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
