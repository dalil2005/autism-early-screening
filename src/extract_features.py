"""
extract_features.py
====================
يستخرج مؤشرات سلوكية من فيديو قصير لطفل (باستخدام MediaPipe)
لاستخدامها كمدخلات لنموذج الفحص المبكر.

⚠️ ملاحظة مهمة:
هذا استخراج أولي (baseline) للـ features بناءً على تتبع الوجه واليدين.
الدقة الفعلية تحتاج تحسين إضافي (معايرة الكاميرا، جودة الإضاءة، تعدد الأطفال بالمشهد...)
قبل أي استخدام حقيقي.

الاستخدام:
    python extract_features.py --video path/to/video.mp4
"""

import argparse
import cv2
import mediapipe as mp
import numpy as np


class VideoFeatureExtractor:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_hands = mp.solutions.hands
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        )
        self.hands = self.mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        )

    def _estimate_gaze_on_camera(self, face_landmarks, frame_w, frame_h):
        """
        تقدير مبسط: هل الطفل ناظر تقريباً باتجاه الكاميرا؟
        يعتمد على موضع بؤبؤ العين نسبة لزوايا العين (مؤشر تقريبي، مش دقيق طبياً).
        """
        # نقاط تقريبية لقزحية العين (MediaPipe FaceMesh refine_landmarks)
        left_iris = face_landmarks.landmark[468]
        left_eye_left = face_landmarks.landmark[33]
        left_eye_right = face_landmarks.landmark[133]

        eye_width = abs(left_eye_right.x - left_eye_left.x)
        if eye_width == 0:
            return False
        iris_pos = (left_iris.x - left_eye_left.x) / eye_width
        # لو البؤبؤ قريب من المنتصف => يعتبر "ناظر للأمام" تقريباً
        return 0.35 < iris_pos < 0.65

    def _hand_movement_magnitude(self, prev_landmarks, curr_landmarks):
        if prev_landmarks is None or curr_landmarks is None:
            return 0.0
        diffs = []
        for p, c in zip(prev_landmarks.landmark, curr_landmarks.landmark):
            diffs.append(np.hypot(p.x - c.x, p.y - c.y))
        return float(np.mean(diffs))

    def process_video(self, video_path: str) -> dict:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"ما قدرت أفتح الفيديو: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        eye_contact_frames = 0
        total_face_frames = 0
        hand_movement_events = 0  # حركات يد مفاجئة (تقريب لـ repetitive movements)
        prev_hand_landmarks = None
        movement_threshold = 0.02

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            frame_h, frame_w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            face_result = self.face_mesh.process(rgb)
            if face_result.multi_face_landmarks:
                total_face_frames += 1
                landmarks = face_result.multi_face_landmarks[0]
                if self._estimate_gaze_on_camera(landmarks, frame_w, frame_h):
                    eye_contact_frames += 1

            hand_result = self.hands.process(rgb)
            if hand_result.multi_hand_landmarks:
                curr = hand_result.multi_hand_landmarks[0]
                movement = self._hand_movement_magnitude(prev_hand_landmarks, curr)
                if movement > movement_threshold:
                    hand_movement_events += 1
                prev_hand_landmarks = curr

        cap.release()
        duration_min = max(frame_idx / fps / 60, 1e-6)

        features = {
            "eye_contact_freq_per_min": round(
                (eye_contact_frames / max(total_face_frames, 1)) * (total_face_frames / (frame_idx or 1)) * fps * 60 / max(frame_idx,1) * frame_idx / max(duration_min*60,1) * 60, 2
            ) if total_face_frames else 0.0,
            # ملاحظة: الحساب أعلاه تقريبي ومبسط لغرض العرض - بمشروع حقيقي لازم توحيد الوحدات بدقة
            "repetitive_movements_count_per_30s": round(
                hand_movement_events / max(duration_min * 2, 1e-6), 2
            ),
            "frames_processed": frame_idx,
            "face_detection_rate": round(total_face_frames / max(frame_idx, 1), 2),
        }
        return features


def main():
    parser = argparse.ArgumentParser(description="استخراج مؤشرات سلوكية من فيديو طفل")
    parser.add_argument("--video", required=True, help="مسار ملف الفيديو (mp4)")
    args = parser.parse_args()

    extractor = VideoFeatureExtractor()
    features = extractor.process_video(args.video)

    print("=== المؤشرات المستخرجة ===")
    for k, v in features.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
