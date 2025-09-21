import streamlit as st
import os
import json
import cv2
import numpy as np
import face_recognition
from ultralytics import YOLO

# DB + Folder
os.makedirs("faces", exist_ok=True)
DB_FILE = "faces_db.json"
if os.path.exists(DB_FILE):
    with open(DB_FILE, "r", encoding="utf-8") as f:
        faces_db = json.load(f)
else:
    faces_db = {}

model = YOLO("yolov8n.pt")

st.title("📷 Quản lý khuôn mặt")

option = st.radio("Chọn chức năng:", ["Quét & Lưu", "Xem đã lưu", "Test theo ID", "Xóa ID"])

# Quét & Lưu
if option == "Quét & Lưu":
    st.info("Ấn **Start** để mở camera và quét khuôn mặt.")
    if st.button("Start"):
        cap = cv2.VideoCapture(0)
        stframe = st.empty()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame)
            annotated = results[0].plot()
            stframe.image(annotated, channels="BGR")

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            locs = face_recognition.face_locations(rgb)

            if len(locs) > 0:
                cap.release()
                name = st.text_input("Nhập ID cho khuôn mặt:")
                if name:
                    filename = f"faces/{name}.jpg"
                    cv2.imwrite(filename, frame)
                    faces_db[name] = filename
                    with open(DB_FILE, "w", encoding="utf-8") as f:
                        json.dump(faces_db, f, indent=4, ensure_ascii=False)
                    st.success(f"Đã lưu khuôn mặt {name}")
                break

# Xem đã lưu
elif option == "Xem đã lưu":
    if not faces_db:
        st.warning("Chưa có khuôn mặt nào.")
    else:
        for fid, fpath in faces_db.items():
            st.image(fpath, caption=f"ID: {fid}", width=150)

# Test theo ID
elif option == "Test theo ID":
    test_id = st.selectbox("Chọn ID:", list(faces_db.keys()))
    if st.button("Test"):
        known_img = face_recognition.load_image_file(faces_db[test_id])
        known_enc = face_recognition.face_encodings(known_img)[0]

        cap = cv2.VideoCapture(0)
        stframe = st.empty()
        matched = False

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            results = model(frame)
            annotated = results[0].plot()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            encs = face_recognition.face_encodings(rgb)

            for enc in encs:
                match = face_recognition.compare_faces([known_enc], enc, tolerance=0.5)
                if match[0]:
                    matched = True
                    st.success(f"Khớp với ID {test_id}")
                    break

            stframe.image(annotated, channels="BGR")
            if matched:
                break
        cap.release()

# Xóa ID
elif option == "Xóa ID":
    del_id = st.selectbox("Chọn ID để xóa:", list(faces_db.keys()))
    if st.button("Xóa"):
        if del_id in faces_db:
            os.remove(faces_db[del_id])
            del faces_db[del_id]
            with open(DB_FILE, "w", encoding="utf-8") as f:
                json.dump(faces_db, f, indent=4, ensure_ascii=False)
            st.success(f"Đã xóa {del_id}")
