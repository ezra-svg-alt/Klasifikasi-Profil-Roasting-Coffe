import cv2
import numpy as np
from ultralytics import YOLO

# --- KONFIGURASI DEFAULT (HASIL KALIBRASI) ---
MODEL_PATH = 'runs/detect/train/weights/best.pt'
CAMERA_INDEX = 1          # Ubah ke 0, 1, atau 2 sesuai webcam eksternalmu
CONF_THRESHOLD = 0.25     # Diturunkan agar biji kecil/miring tetap lolos verifikasi YOLO

fokus_val = 35            # Nilai fokus optimal (0 = Auto)
batas_dark_int = 18       # 18 berarti 0.18
batas_med_int = 26        # 26 berarti 0.26

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("Webcam tidak terdeteksi! Ubah CAMERA_INDEX.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if fokus_val == 0:
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
else:
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_FOCUS, fokus_val)

WINDOW_NAME = "Deteksi Valid Per Biji - YOLOv8n"
cv2.namedWindow(WINDOW_NAME)

COLORS = {
    'dark': (255, 120, 0),     # Biru
    'medium': (0, 165, 255),   # Oranye
    'light': (0, 255, 255)     # Kuning
}

print("Kamera aktif! Letakkan biji di dalam kotak zona scan. Tekan [Q] untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if batas_med_int <= batas_dark_int:
        batas_med_int = batas_dark_int + 1

    batas_dark = batas_dark_int / 100.0
    batas_med = batas_med_int / 100.0

    h_frame, w_frame, _ = frame.shape
    display_frame = frame.copy()

    # Tentukan Zona Scan Aktif agar meja gelap di pinggir & panel UI atas tidak mengganggu Otsu
    roi_x1 = int(w_frame * 0.12)
    roi_y1 = 145
    roi_x2 = int(w_frame * 0.88)
    roi_y2 = int(h_frame * 0.94)

    scale_factor = (w_frame * h_frame) / (640 * 480)
    min_area = int(350 * scale_factor)     # Lebih sensitif untuk biji berukuran kecil
    max_area = int(25000 * scale_factor)

    # 1. Segmentasi khusus di dalam Zona Scan Aktif
    roi_gray = cv2.cvtColor(frame[roi_y1:roi_y2, roi_x1:roi_x2], cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(roi_gray, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    individual_beans = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area < area < (max_area * 3):
            rx, ry, w, h = cv2.boundingRect(cnt)
            x = rx + roi_x1
            y = ry + roi_y1

            # Abaikan kontur yang menempel tepat di garis batas zona scan
            if rx <= 4 or ry <= 4 or (rx + w) >= (roi_x2 - roi_x1 - 4) or (ry + h) >= (roi_y2 - roi_y1 - 4):
                continue

            roi_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(roi_mask, [cnt - [rx, ry]], -1, 255, -1)

            # 2. Pisahkan biji menempel menggunakan Distance Transform & Watershed
            dist = cv2.distanceTransform(roi_mask, cv2.DIST_L2, 5)
            max_dist = dist.max()
            if max_dist > 0:
                _, sure_fg = cv2.threshold(dist, 0.58 * max_dist, 255, 0)
                sure_fg = np.uint8(sure_fg)
                num_peaks, markers = cv2.connectedComponents(sure_fg)

                if num_peaks <= 2:
                    if min_area < area < max_area:
                        individual_beans.append((x, y, w, h, roi_mask))
                else:
                    markers = markers + 1
                    unknown = cv2.subtract(roi_mask, sure_fg)
                    markers[unknown == 255] = 0
                    roi_bgr = frame[y:y+h, x:x+w].copy()
                    markers = cv2.watershed(roi_bgr, markers)

                    for m_id in range(2, num_peaks + 1):
                        sub_mask = np.uint8(markers == m_id) * 255
                        sub_area = cv2.countNonZero(sub_mask)
                        if min_area < sub_area < max_area:
                            sx, sy, sw, sh = cv2.boundingRect(sub_mask)
                            individual_beans.append((x + sx, y + sy, sw, sh, sub_mask[sy:sy+sh, sx:sx+sw]))

    crops = []
    bean_features = []
    lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    for (x, y, w, h, b_mask) in individual_beans:
        # Filter bentuk geometris agar bayangan garis tipis tidak ikut terhitung
        aspect_ratio = w / float(h) if h > 0 else 0
        if not (0.40 <= aspect_ratio <= 2.50):
            continue

        pad = int(max(w, h) * 0.30)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w_frame, x + w + pad)
        y2 = min(h_frame, y + h + pad)

        crop_bgr = frame[y1:y2, x1:x2].copy()
        crop_lab = lab_frame[y1:y2, x1:x2]

        full_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        full_mask[y - y1 : y - y1 + h, x - x1 : x - x1 + w] = b_mask

        dilated_mask = cv2.dilate(full_mask, np.ones((9, 9), np.uint8), iterations=1)
        bg_pixels = crop_lab[:, :, 0][dilated_mask == 0]
        bg_L = float(np.median(bg_pixels)) if len(bg_pixels) > 0 else 200.0
        bg_L = max(bg_L, 80.0)

        eroded_mask = cv2.erode(full_mask, np.ones((5, 5), np.uint8), iterations=1)
        bean_pixels = crop_lab[:, :, 0][eroded_mask == 255]
        if len(bean_pixels) == 0:
            bean_pixels = crop_lab[:, :, 0][full_mask == 255]
        bean_L = float(np.median(bean_pixels)) if len(bean_pixels) > 0 else 50.0

        reflectance_ratio = bean_L / bg_L

        norm_gain = min(215.0 / bg_L, 2.2)
        norm_crop = np.clip(crop_bgr.astype(np.float32) * norm_gain, 0, 255).astype(np.uint8)

        crops.append(norm_crop)
        bean_features.append((x, y, w, h, reflectance_ratio))

    count_light = 0
    count_medium = 0
    count_dark = 0

    # 3. Verifikasi objek dengan YOLOv8n + Klasifikasi Terkalibrasi
    if len(crops) > 0:
        results = model(crops, conf=CONF_THRESHOLD, device=0, verbose=False)

        for i, r in enumerate(results):
            x, y, w, h, ratio = bean_features[i]

            if len(r.boxes) > 0:
                best_box = r.boxes[0]
                cls_id = int(best_box.cls[0])
                yolo_class = model.names[cls_id].lower()

                if 'green' in yolo_class:
                    continue

                if ratio <= batas_dark:
                    count_dark += 1
                    label = f"Dark ({ratio:.2f})"
                    color = COLORS['dark']
                elif ratio <= batas_med:
                    count_medium += 1
                    label = f"Med ({ratio:.2f})"
                    color = COLORS['medium']
                else:
                    count_light += 1
                    label = f"Light ({ratio:.2f})"
                    color = COLORS['light']

                cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(display_frame, label, (x, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Gambar garis batas Zona Scan Aktif
    cv2.rectangle(display_frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (160, 160, 160), 1)

    # 4. Panel Kiri Atas: Ringkasan Jumlah & Persentase
    total = count_light + count_medium + count_dark
    pct_l = (count_light / total * 100) if total > 0 else 0
    pct_m = (count_medium / total * 100) if total > 0 else 0
    pct_d = (count_dark / total * 100) if total > 0 else 0

    cv2.rectangle(display_frame, (10, 10), (580, 78), (0, 0, 0), -1)
    text_jumlah = f"Jumlah -> Dark: {count_dark} | Med: {count_medium} | Light: {count_light}"
    text_persen = f"Persen -> Dark: {pct_d:.0f}% | Med: {pct_m:.0f}% | Light: {pct_l:.0f}% (Total: {total})"
    cv2.putText(display_frame, text_jumlah, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv2.putText(display_frame, text_persen, (18, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)

    # 5. Panel Kanan Atas: Kontrol Parameter Angka Langsung
    px1 = w_frame - 370
    cv2.rectangle(display_frame, (px1, 10), (w_frame - 10, 132), (0, 0, 0), -1)
    cv2.putText(display_frame, f"[1/2] Fokus      : {fokus_val}", (px1 + 12, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 1)
    cv2.putText(display_frame, f"[3/4] Batas Dark : {batas_dark_int} ({batas_dark:.2f})", (px1 + 12, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 160, 50), 1)
    cv2.putText(display_frame, f"[5/6] Batas Med  : {batas_med_int} ({batas_med:.2f})", (px1 + 12, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 180, 255), 1)
    cv2.putText(display_frame, "[E] Ketik Angka | [Q] Keluar", (px1 + 12, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)

    cv2.imshow(WINDOW_NAME, display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == ord('Q'):
        break
    elif key == ord('1'):
        fokus_val = max(0, fokus_val - 1)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if fokus_val == 0 else 0)
        if fokus_val > 0:
            cap.set(cv2.CAP_PROP_FOCUS, fokus_val)
    elif key == ord('2'):
        fokus_val = min(255, fokus_val + 1)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_FOCUS, fokus_val)
    elif key == ord('3'):
        batas_dark_int = max(1, batas_dark_int - 1)
    elif key == ord('4'):
        batas_dark_int = min(98, batas_dark_int + 1)
    elif key == ord('5'):
        batas_med_int = max(batas_dark_int + 1, batas_med_int - 1)
    elif key == ord('6'):
        batas_med_int = min(99, batas_med_int + 1)
    elif key == ord('e') or key == ord('E'):
        print("\n--- INPUT PARAMETER ANGKA (Tekan Enter untuk lewati) ---")
        try:
            in_f = input(f"Masukkan angka Fokus (0-255) [saat ini {fokus_val}]: ").strip()
            if in_f != "":
                fokus_val = max(0, min(255, int(in_f)))
                cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if fokus_val == 0 else 0)
                if fokus_val > 0:
                    cap.set(cv2.CAP_PROP_FOCUS, fokus_val)

            in_d = input(f"Masukkan angka Batas Dark (misal 18) [saat ini {batas_dark_int}]: ").strip()
            if in_d != "":
                batas_dark_int = max(1, min(98, int(in_d)))

            in_m = input(f"Masukkan angka Batas Med (misal 26) [saat ini {batas_med_int}]: ").strip()
            if in_m != "":
                batas_med_int = max(batas_dark_int + 1, min(99, int(in_m)))
            print("Parameter diperbarui! Klik kembali jendela kamera.\n")
        except ValueError:
            print("Input harus berupa bilangan bulat!\n")

cap.release()
cv2.destroyAllWindows()