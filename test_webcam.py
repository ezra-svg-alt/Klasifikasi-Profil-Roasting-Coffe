import cv2
from ultralytics import YOLO

# --- KONFIGURASI ---
MODEL_PATH = 'runs/detect/train/weights/best.pt'
CAMERA_INDEX = 1      # Ubah ke 0 untuk webcam laptop, atau 1/2 untuk webcam eksternal
CONF_THRESHOLD = 0.65 # Ambang batas 65% agar latar belakang meja tidak ikut terdeteksi

# Muat model hasil training
model = YOLO(MODEL_PATH)

# Buka kamera
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("Webcam tidak terdeteksi! Coba ubah CAMERA_INDEX menjadi 0 atau 1.")
    exit()

print("Kamera aktif. Arahkan ke biji kopi. Tekan 'q' pada jendela video untuk berhenti.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame kamera.")
        break

    # Jalankan deteksi real-time menggunakan GPU (device=0)
    results = model(frame, conf=CONF_THRESHOLD, device=0, verbose=False)

    count_light = 0
    count_medium = 0
    count_dark = 0

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            class_name = model.names[cls_id].lower()

            if 'light' in class_name:
                count_light += 1
            elif 'medium' in class_name:
                count_medium += 1
            elif 'dark' in class_name:
                count_dark += 1

    # Hitung total & persentase
    total = count_light + count_medium + count_dark
    pct_l = (count_light / total * 100) if total > 0 else 0
    pct_m = (count_medium / total * 100) if total > 0 else 0
    pct_d = (count_dark / total * 100) if total > 0 else 0

    # Gambar bounding box
    annotated_frame = results[0].plot()

    # Tampilkan informasi jumlah dan persentase di layar laptop
    cv2.rectangle(annotated_frame, (5, 5), (580, 68), (0, 0, 0), -1)
    text_jumlah = f"Jumlah -> Dark: {count_dark} | Med: {count_medium} | Light: {count_light}"
    text_persen = f"Persen -> Dark: {pct_d:.0f}% | Med: {pct_m:.0f}% | Light: {pct_l:.0f}% (Total: {total})"

    cv2.putText(annotated_frame, text_jumlah, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(annotated_frame, text_persen, (12, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    cv2.imshow("Uji Deteksi Roasting Kopi - YOLOv8n", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()