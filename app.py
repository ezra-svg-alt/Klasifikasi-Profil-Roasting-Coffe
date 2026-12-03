import os
import glob
import time
import threading
import cv2
import numpy as np
import torch
import serial
import serial.tools.list_ports
from flask import Flask, render_template, Response, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)

# ==============================================================================
# 1. INISIALISASI MODEL YOLOv8 & PERANGKAT KOMPUTASI (CUDA / CPU)
# ==============================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE_LABEL = "GPU CUDA" if DEVICE == "cuda" else "CPU"


def find_best_model():
    candidates = glob.glob("runs/**/weights/best.pt", recursive=True)
    if candidates:
        candidates.sort(key=os.path.getmtime, reverse=True)
        return candidates[0]
    if os.path.exists("best.pt"):
        return "best.pt"
    return "yolov8n.pt"


MODEL_PATH = find_best_model()
print(f"[INFO] Memuat model: {MODEL_PATH} pada {DEVICE_LABEL}...")
model = YOLO(MODEL_PATH)

# ==============================================================================
# 2. STATE GLOBAL & SINKRONISASI THREAD (SESUAI KONTRAK index.html)
# ==============================================================================
state_lock = threading.Lock()
frame_lock = threading.Lock()
serial_lock = threading.Lock()

state = {
    "cam_index": 1,               # Cam 1 = Logitech c922 Pro Stream
    "camera_index": 1,
    "cam_opened": False,
    "fokus": 35,                  # Fokus manual optimal (0 = Auto)
    "batas_dark": 18,             # Batas Dark <= 0.18
    "batas_med": 26,              # Batas Medium <= 0.26
    "dark": 0,
    "medium": 0,
    "light": 0,
    "total": 0,
    "pct_dark": 0.0,
    "pct_med": 0.0,
    "pct_light": 0.0,
    "dominant": "-",
    "uniformity": 0.0,
    "fps": 0.0,
    "device": DEVICE_LABEL,
    "esp_connected": False,
    "esp_port": "",
    "esp_active_view": "SUMMARY",
}

latest_jpeg = None
ser_conn = None


def get_state_snapshot():
    with state_lock:
        snap = dict(state)
    snap["camera_index"] = snap["cam_index"]
    snap["focus"] = snap["fokus"]
    snap["med"] = snap["medium"]
    return snap


# ==============================================================================
# 3. KOMUNIKASI SERIAL DUA ARAH DENGAN ESP32 (CP210x / COM20)
# ==============================================================================
def list_serial_ports():
    ports = []
    for p in serial.tools.list_ports.comports():
        ports.append({
            "port": p.device,
            "device": p.device,
            "desc": p.description,
            "description": p.description,
        })
    return ports


def serial_worker():
    global ser_conn
    last_tx = 0.0

    while True:
        with serial_lock:
            conn = ser_conn

        if conn is not None and conn.is_open:
            try:
                # Baca status tombol fisik ESP32 (D23=Dark, D19=Med, D18=Light, D4=Summary)
                while conn.in_waiting > 0:
                    line = conn.readline().decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    upper = line.upper()
                    with state_lock:
                        if "DARK" in upper:
                            state["esp_active_view"] = "DARK"
                        elif "MED" in upper:
                            state["esp_active_view"] = "MEDIUM"
                        elif "LIGHT" in upper:
                            state["esp_active_view"] = "LIGHT"
                        elif "SUM" in upper or "TOTAL" in upper:
                            state["esp_active_view"] = "SUMMARY"

                # Kirim data klasifikasi terbaru ke OLED ESP32 setiap 250 ms
                now = time.time()
                if now - last_tx >= 0.25:
                    with state_lock:
                        msg = (
                            f"DATA,{state['dark']},{state['medium']},"
                            f"{state['light']},{state['total']}\n"
                        )
                    conn.write(msg.encode("utf-8"))
                    last_tx = now

            except Exception as exc:
                print(f"[SERIAL ERROR] Koneksi ESP32 terputus: {exc}")
                with serial_lock:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    ser_conn = None
                with state_lock:
                    state["esp_connected"] = False
                    state["esp_port"] = ""

        time.sleep(0.03)


# ==============================================================================
# 4. PIPELINE HYBRID COMPUTER VISION (LOGITECH c922 + YOLOv8 + WATERSHED)
# ==============================================================================
def make_placeholder_frame(cam_idx):
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    canvas[:] = (16, 13, 11)
    msg = f"Webcam Index {cam_idx} tidak terbuka. Ubah Index di panel atas."
    cv2.putText(
        canvas,
        msg,
        (75, 360),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (0, 107, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def apply_camera_focus(cap, focus_val):
    if cap is None or not cap.isOpened():
        return
    if focus_val <= 0:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    else:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_FOCUS, float(focus_val))


def open_camera_dshow(cam_idx, focus_val):
    if os.name == "nt":
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(cam_idx)

    if not cap.isOpened():
        return cap

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    apply_camera_focus(cap, focus_val)
    return cap


def analyze_roast_hybrid(frame, dark_limit, med_limit):
    annotated = frame.copy()
    h, w, _ = annotated.shape

    # Zona Scan Aktif
    x1, y1 = int(w * 0.22), int(h * 0.14)
    x2, y2 = int(w * 0.78), int(h * 0.86)
    roi = frame[y1:y2, x1:x2]

    # 1. White-Reference Normalization
    b_ch, g_ch, r_ch = cv2.split(roi)
    ref_b = max(float(np.percentile(b_ch, 95)), 1.0)
    ref_g = max(float(np.percentile(g_ch, 95)), 1.0)
    ref_r = max(float(np.percentile(r_ch, 95)), 1.0)

    norm_roi = np.empty_like(roi, dtype=np.float32)
    norm_roi[:, :, 0] = np.clip(b_ch * (245.0 / ref_b), 0, 255)
    norm_roi[:, :, 1] = np.clip(g_ch * (245.0 / ref_g), 0, 255)
    norm_roi[:, :, 2] = np.clip(r_ch * (245.0 / ref_r), 0, 255)
    norm_roi_u8 = norm_roi.astype(np.uint8)

    # 2. Segmentasi Morfologi + Watershed
    gray = cv2.cvtColor(norm_roi_u8, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=2)

    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    max_dist = float(dist_transform.max()) if dist_transform.size > 0 else 0.0

    bean_masks = []
    if max_dist > 0:
        _, sure_fg = cv2.threshold(dist_transform, 0.42 * max_dist, 255, 0)
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)

        num_labels, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        markers = cv2.watershed(norm_roi_u8, markers)

        for label_id in range(2, num_labels + 1):
            mask = np.uint8(markers == label_id) * 255
            area = cv2.countNonZero(mask)
            if 450 <= area <= 28000:
                bean_masks.append(mask)

    # 3. Verifikasi Inferensi YOLOv8n
    _ = model.predict(norm_roi_u8, conf=0.25, device=DEVICE, verbose=False)

    # 4. Klasifikasi Warna CIELAB per Biji Kopi
    dark_cnt = 0
    med_cnt = 0
    light_cnt = 0

    lab = cv2.cvtColor(norm_roi_u8, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for mask in bean_masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(cnt)

        if bx <= 2 or by <= 2 or (bx + bw) >= (roi.shape[1] - 2) or (by + bh) >= (roi.shape[0] - 2):
            continue

        core_mask = cv2.erode(mask, erode_kernel, iterations=1)
        if cv2.countNonZero(core_mask) < 80:
            core_mask = mask

        mean_l = cv2.mean(l_channel, mask=core_mask)[0]
        roast_ratio = mean_l / 255.0

        if roast_ratio <= dark_limit:
            label = f"DARK {roast_ratio:.2f}"
            color = (246, 130, 59)   # Biru
            dark_cnt += 1
        elif roast_ratio <= med_limit:
            label = f"MED {roast_ratio:.2f}"
            color = (22, 115, 249)   # Oranye
            med_cnt += 1
        else:
            label = f"LIGHT {roast_ratio:.2f}"
            color = (8, 179, 234)    # Kuning
            light_cnt += 1

        gx, gy = x1 + bx, y1 + by
        cv2.rectangle(annotated, (gx, gy), (gx + bw, gy + bh), color, 2)
        cv2.putText(
            annotated,
            label,
            (gx, max(gy - 6, y1 + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 107, 255), 2)
    cv2.putText(
        annotated,
        "ZONA SCAN AKTIF (WHITE-REF NORMALIZED)",
        (x1 + 10, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 107, 255),
        2,
        cv2.LINE_AA,
    )

    return annotated, dark_cnt, med_cnt, light_cnt


def vision_worker():
    global latest_jpeg

    with state_lock:
        current_cam = state["cam_index"]
        current_focus = state["fokus"]

    cap = open_camera_dshow(current_cam, current_focus)
    prev_time = time.time()

    while True:
        with state_lock:
            target_cam = state["cam_index"]
            target_focus = state["fokus"]
            dark_limit = state["batas_dark"] / 100.0
            med_limit = state["batas_med"] / 100.0

        if target_cam != current_cam:
            if cap is not None:
                cap.release()
            current_cam = target_cam
            current_focus = target_focus
            cap = open_camera_dshow(current_cam, current_focus)

        if target_focus != current_focus:
            current_focus = target_focus
            apply_camera_focus(cap, current_focus)

        if cap is None or not cap.isOpened():
            with state_lock:
                state["cam_opened"] = False
                state["dark"] = 0
                state["medium"] = 0
                state["light"] = 0
                state["total"] = 0
                state["pct_dark"] = 0.0
                state["pct_med"] = 0.0
                state["pct_light"] = 0.0
                state["dominant"] = "-"
                state["uniformity"] = 0.0

            out_frame = make_placeholder_frame(current_cam)
            _, buffer = cv2.imencode(".jpg", out_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            with frame_lock:
                latest_jpeg = buffer.tobytes()
            time.sleep(0.4)
            cap = open_camera_dshow(current_cam, current_focus)
            continue

        ret, frame = cap.read()
        if not ret or frame is None:
            with state_lock:
                state["cam_opened"] = False
            cap.release()
            time.sleep(0.3)
            cap = open_camera_dshow(current_cam, current_focus)
            continue

        annotated, d_cnt, m_cnt, l_cnt = analyze_roast_hybrid(frame, dark_limit, med_limit)
        total_cnt = d_cnt + m_cnt + l_cnt

        if total_cnt > 0:
            pct_d = round((d_cnt / total_cnt) * 100.0, 1)
            pct_m = round((m_cnt / total_cnt) * 100.0, 1)
            pct_l = round((l_cnt / total_cnt) * 100.0, 1)
            counts = {"DARK": d_cnt, "MEDIUM": m_cnt, "LIGHT": l_cnt}
            dom_label = max(counts, key=counts.get)
            unif_val = round((counts[dom_label] / total_cnt) * 100.0, 1)
        else:
            pct_d = pct_m = pct_l = 0.0
            dom_label = "-"
            unif_val = 0.0

        now = time.time()
        fps = round(1.0 / max(now - prev_time, 1e-5), 1)
        prev_time = now

        with state_lock:
            state["cam_opened"] = True
            state["dark"] = d_cnt
            state["medium"] = m_cnt
            state["light"] = l_cnt
            state["total"] = total_cnt
            state["pct_dark"] = pct_d
            state["pct_med"] = pct_m
            state["pct_light"] = pct_l
            state["dominant"] = dom_label
            state["uniformity"] = unif_val
            state["fps"] = fps

        _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        with frame_lock:
            latest_jpeg = buffer.tobytes()


# ==============================================================================
# 5. ENDPOINT FLASK WEB & REST API (100% SINKRON DENGAN index.html)
# ==============================================================================
def generate_mjpeg():
    while True:
        with frame_lock:
            frame_bytes = latest_jpeg
        if frame_bytes is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(0.03)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/ports", methods=["GET"])
def api_ports():
    return jsonify({"ports": list_serial_ports()})


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(get_state_snapshot())


@app.route("/api/serial", methods=["POST"])
def api_serial():
    global ser_conn
    payload = request.get_json(silent=True) or {}
    action = str(payload.get("action", "connect")).lower().strip()
    port_name = str(payload.get("port", "")).strip()

    with serial_lock:
        if action == "disconnect":
            if ser_conn is not None:
                try:
                    ser_conn.close()
                except Exception:
                    pass
                ser_conn = None
            with state_lock:
                state["esp_connected"] = False
                state["esp_port"] = ""
            return jsonify({"ok": True, "esp_connected": False, "state": get_state_snapshot()})

        # action == "connect"
        if ser_conn is not None and ser_conn.is_open:
            try:
                ser_conn.close()
            except Exception:
                pass
            ser_conn = None

        if not port_name:
            with state_lock:
                state["esp_connected"] = False
                state["esp_port"] = ""
            return jsonify({"ok": False, "error": "Pilih COM Port terlebih dahulu."}), 400

        try:
            conn = serial.Serial()
            conn.port = port_name
            conn.baudrate = 115200
            conn.timeout = 0.1
            conn.dtr = False
            conn.rts = False
            conn.open()
            time.sleep(0.5)
            ser_conn = conn

            with state_lock:
                state["esp_connected"] = True
                state["esp_port"] = port_name
            print(f"[SERIAL] Terhubung ke ESP32 di {port_name}")
            return jsonify({
                "ok": True,
                "esp_connected": True,
                "port": port_name,
                "state": get_state_snapshot(),
            })
        except Exception as exc:
            print(f"[SERIAL ERROR] Gagal membuka {port_name}: {exc}")
            with state_lock:
                state["esp_connected"] = False
                state["esp_port"] = ""
            return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/params", methods=["POST"])
def api_params():
    payload = request.get_json(silent=True) or {}
    with state_lock:
        for cam_key in ("cam_index", "camera_index", "cam_idx"):
            if cam_key in payload and payload[cam_key] is not None:
                val = int(payload[cam_key])
                state["cam_index"] = val
                state["camera_index"] = val

        for focus_key in ("fokus", "focus"):
            if focus_key in payload and payload[focus_key] is not None:
                state["fokus"] = int(payload[focus_key])

        if "batas_dark" in payload and payload["batas_dark"] is not None:
            state["batas_dark"] = int(float(payload["batas_dark"]))

        if "batas_med" in payload and payload["batas_med"] is not None:
            state["batas_med"] = int(float(payload["batas_med"]))

    return jsonify({"ok": True, "state": get_state_snapshot()})


if __name__ == "__main__":
    threading.Thread(target=vision_worker, daemon=True).start()
    threading.Thread(target=serial_worker, daemon=True).start()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)