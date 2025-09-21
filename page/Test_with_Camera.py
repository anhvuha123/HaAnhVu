import streamlit as st
import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

st.title("📝 Làm bài test kèm giám sát camera")

questions = [
    {"q": "2 + 2 = ?", "a": ["3", "4", "5"], "c": 1},
    {"q": "Thủ đô Việt Nam?", "a": ["Hà Nội", "TP.HCM", "Đà Nẵng"], "c": 0}
]

answers = []
for i, q in enumerate(questions):
    ans = st.radio(q["q"], q["a"], key=f"q{i}")
    answers.append(ans)

if st.button("Nộp bài"):
    score = 0
    for i, q in enumerate(questions):
        if answers[i] == q["a"][q["c"]]:
            score += 1
    st.success(f"Bạn được {score}/{len(questions)} điểm")

    st.warning("🔴 Mở camera để giám sát... (ấn Stop để dừng)")
    cap = cv2.VideoCapture(0)
    stframe = st.empty()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        annotated = results[0].plot()

        # Đếm số người
        num_people = sum(1 for r in results[0].boxes if int(r.cls[0]) == 0)
        if num_people > 1:
            st.error("⚠️ Có người lạ xuất hiện trên camera!")

        stframe.image(annotated, channels="BGR")

        if st.button("Stop"):
            break
    cap.release()
