import os
import sys
import csv
import json
import time
import threading
from datetime import datetime

import cv2
import numpy as np
import requests
import paho.mqtt.client as mqtt
from ultralytics import YOLO

# =====================================================================
# TETAPAN (CONFIG)
# =====================================================================
DEVICE_ID = "cam01"

# [UBAH] Sumber camera: 0/1/2 untuk webcam, atau URL strim telefon
# DroidCam (iPhone): "http://192.168.1.30:4747/video"
CAMERA_SOURCE = "http://192.168.1.30:4747/video"

# [BARU] Putaran imej: None, "cw" (90 ikut jam), "ccw" (90 lawan jam), "180"
ROTATE = "cw"

TOKEN = os.getenv("TELEGRAM_TOKEN", "ISI_TOKEN_ANDA")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "ISI_CHAT_ID_ANDA")

MQTT_HOST = "127.0.0.1"
MQTT_PORT = 1883
TOPIC_STATUS = "farm/camera/status"
TOPIC_MATURITY = "farm/plant/maturity"
TOPIC_INTRUDER = "farm/intruder"
TOPIC_ALERT = "farm/alert"

MIN_AREA = 1500             # 100 - 50000
INTRUDER_CONF = 0.50        # 0.10 - 0.99
INTRUDER_COOLDOWN = 30      # >= 5 saat
RIPE_PCT_THRESHOLD = 50     # 1 - 100
MIN_PLANTS = 1              # >= 1
HOLD_SECONDS = 3            # 0 - 60
HARVEST_COOLDOWN = 300      # >= 10 saat
MQTT_INTERVAL = 2           # 1 - 60 saat

YOLO_MODEL = "yolov8n.pt"
YOLO_IMGSZ = 416

COCO_INTRUDERS = {
    0:  ("person", "human"),
    14: ("bird",   "animal"),
    15: ("cat",    "animal"),
    16: ("dog",    "animal"),
    17: ("horse",  "animal"),
    18: ("sheep",  "animal"),
    19: ("cow",    "animal"),
}

# Gantikan julat HSV dengan nilai daripada hsv_tuner.py anda
CLASSES = [
    ("unripe",   (0, 200, 0),
        [((35, 60, 40), (85, 255, 255))]),
    ("turning",  (0, 165, 255),
        [((11, 120, 100), (25, 255, 255))]),
    ("ripe",     (0, 0, 255),
        [((0, 120, 111), (10, 255, 255)), ((170, 120, 111), (179, 255, 255))]),
    ("overripe", (80, 0, 120),
        [((0, 120, 40), (10, 255, 110)), ((170, 120, 40), (179, 255, 110))]),
]

LOG_DIR = "logs"
EVIDENCE_DIR = "evidence"
# =====================================================================


def validate_config():
    errors = []

    def chk(name, value, lo, hi):
        if not (lo <= value <= hi):
            errors.append(f"{name}={value} di luar julat {lo} hingga {hi}")

    chk("MIN_AREA", MIN_AREA, 100, 50000)
    chk("INTRUDER_CONF", INTRUDER_CONF, 0.10, 0.99)
    chk("INTRUDER_COOLDOWN", INTRUDER_COOLDOWN, 5, 10**6)
    chk("RIPE_PCT_THRESHOLD", RIPE_PCT_THRESHOLD, 1, 100)
    chk("MIN_PLANTS", MIN_PLANTS, 1, 10**6)
    chk("HOLD_SECONDS", HOLD_SECONDS, 0, 60)
    chk("HARVEST_COOLDOWN", HARVEST_COOLDOWN, 10, 10**6)
    chk("MQTT_INTERVAL", MQTT_INTERVAL, 1, 60)
    if not DEVICE_ID.strip():
        errors.append("DEVICE_ID kosong")
    if not COCO_INTRUDERS:
        errors.append("COCO_INTRUDERS kosong")
    if "ripe" not in [c[0] for c in CLASSES]:
        errors.append("CLASSES mesti ada kelas 'ripe'")
    if ROTATE not in (None, "cw", "ccw", "180"):          # [BARU]
        errors.append("ROTATE mesti None, 'cw', 'ccw' atau '180'")
    if errors:
        print("RALAT TETAPAN:")
        for e in errors:
            print(" -", e)
        sys.exit(1)


validate_config()
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(EVIDENCE_DIR, exist_ok=True)

telegram_enabled = not (TOKEN.startswith("ISI") or CHAT_ID.startswith("ISI"))
if not telegram_enabled:
    print("AMARAN: Token/Chat ID Telegram belum diisi. Telegram dimatikan.")


# =====================================================================
# UTILITI
# =====================================================================
def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def now_text():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


csv_lock = threading.Lock()


def append_csv(path, header, row):
    with csv_lock:
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(header)
            w.writerow(row)


# =====================================================================
# [BARU] CAMERA: buka, putaran, sambung semula
# =====================================================================
def open_camera():
    if isinstance(CAMERA_SOURCE, int):
        c = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_DSHOW)
    else:
        c = cv2.VideoCapture(CAMERA_SOURCE)
    c.set(cv2.CAP_PROP_BUFFERSIZE, 1)      # kurangkan kelewatan
    return c


ROTATE_CODES = {
    "cw": cv2.ROTATE_90_CLOCKWISE,
    "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE,
    "180": cv2.ROTATE_180,
}


def fix_rotation(img):
    if ROTATE in ROTATE_CODES:
        return cv2.rotate(img, ROTATE_CODES[ROTATE])
    return img


# =====================================================================
# MQTT
# =====================================================================
mqtt_connected = False
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                     client_id=f"{DEVICE_ID}-script")
client.will_set(
    TOPIC_STATUS,
    json.dumps({"device_id": DEVICE_ID, "status": "offline",
                "timestamp": now_iso()}),
    qos=1, retain=True)


def on_connect(c, userdata, flags, reason_code, properties):
    global mqtt_connected
    mqtt_connected = (reason_code == 0)
    print("MQTT:", "disambung" if mqtt_connected else f"gagal ({reason_code})")
    if mqtt_connected:
        c.publish(TOPIC_STATUS,
                  json.dumps({"device_id": DEVICE_ID, "status": "online",
                              "timestamp": now_iso()}),
                  qos=1, retain=True)


def on_disconnect(c, userdata, disconnect_flags, reason_code, properties):
    global mqtt_connected
    mqtt_connected = False
    print("MQTT terputus, akan cuba sambung semula")


client.on_connect = on_connect
client.on_disconnect = on_disconnect
client.connect_async(MQTT_HOST, MQTT_PORT, 60)
client.loop_start()


def publish_json(topic, payload, qos=0, retain=False):
    try:
        text = json.dumps(payload)
    except (TypeError, ValueError) as e:
        print("Payload tidak sah, tidak dihantar:", e)
        return False
    if not mqtt_connected:
        return False
    client.publish(topic, text, qos=qos, retain=retain)
    return True


# =====================================================================
# TELEGRAM
# =====================================================================
def tg_send_photo(path, caption):
    if not telegram_enabled:
        return False
    try:
        with open(path, "rb") as f:
            r = requests.post(
                f"https://api.telegram.org/bot{TOKEN}/sendPhoto",
                data={"chat_id": CHAT_ID, "caption": caption[:1024]},
                files={"photo": f}, timeout=20)
        ok = r.status_code == 200
        if not ok:
            print("Telegram ralat:", r.status_code, r.text[:150])
        return ok
    except Exception as e:
        print("Telegram gagal:", e)
        return False


def tg_send_text(text):
    if not telegram_enabled:
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TOKEN}/sendMessage",
            data={"chat_id": CHAT_ID, "text": text[:4000]}, timeout=15)
        return r.status_code == 200
    except Exception as e:
        print("Telegram gagal:", e)
        return False


def dispatch_alert(alert_type, severity, message, image_path, caption,
                   t0, on_done=None):
    def run():
        sent = tg_send_photo(image_path, caption)
        delay = round(time.time() - t0, 2)
        publish_json(TOPIC_ALERT, {
            "device_id": DEVICE_ID,
            "timestamp": now_iso(),
            "alert_type": alert_type,
            "severity": severity,
            "message": message[:200],
            "telegram_sent": sent,
        }, qos=1)
        print(f"Alert {alert_type}: telegram_sent={sent}, delay={delay}s")
        if on_done:
            on_done(sent, delay)
    threading.Thread(target=run, daemon=True).start()
# =====================================================================
# [NEW] TELEGRAM COMMANDS (reply on request)
# =====================================================================
state_lock = threading.Lock()
stop_event = threading.Event()
latest = {
    "display": None, "counts": None, "total": 0, "ripe_pct": 0.0,
    "fps": 0.0, "stamp": None, "ts": 0.0,
    "last_intruder": None, "last_harvest": None,
}


def update_state(**kw):
    with state_lock:
        latest.update(kw)


def get_state():
    with state_lock:
        return dict(latest)


def tg_send_image(img, caption):
    """Send an in-memory image (numpy array) to the authorised chat."""
    if not telegram_enabled or img is None:
        return False
    try:
        ok, buf = cv2.imencode(".jpg", img)
        if not ok:
            return False
        r = requests.post(
            f"https://api.telegram.org/bot{TOKEN}/sendPhoto",
            data={"chat_id": CHAT_ID, "caption": caption[:1024]},
            files={"photo": ("snapshot.jpg", buf.tobytes(), "image/jpeg")},
            timeout=20)
        if r.status_code != 200:
            print("Telegram error:", r.status_code, r.text[:150])
        return r.status_code == 200
    except Exception as e:
        print("Telegram failed:", e)
        return False


def freshness_note(s):
    if s["display"] is None:
        return None
    age = time.time() - s["ts"]
    if age > 10:
        return f"WARNING: last frame is {age:.0f}s old (camera stream may be down)"
    return None


def cmd_chili():
    s = get_state()
    if s["display"] is None or s["counts"] is None:
        tg_send_text("Camera not ready yet. Try again in a few seconds.")
        return
    c = s["counts"]
    lines = [
        "CHILI STATUS",
        f"Ripe: {c['ripe']} / {s['total']} ({s['ripe_pct']:.0f}%)",
        f"Unripe {c['unripe']} | Turning {c['turning']} | Overripe {c['overripe']}",
        f"Time: {s['stamp']}",
        f"Camera: {DEVICE_ID}",
    ]
    if s["total"] == 0:
        lines.insert(1, "No chilies detected in view.")
    elif s["ripe_pct"] >= RIPE_PCT_THRESHOLD:
        lines.insert(1, "Harvest threshold reached.")
    note = freshness_note(s)
    if note:
        lines.append(note)
    tg_send_image(s["display"], "\n".join(lines))


def cmd_snapshot():
    s = get_state()
    if s["display"] is None:
        tg_send_text("Camera not ready yet. Try again in a few seconds.")
        return
    caption = f"Live snapshot\nTime: {s['stamp']}\nCamera: {DEVICE_ID}"
    note = freshness_note(s)
    if note:
        caption += "\n" + note
    tg_send_image(s["display"], caption)


def cmd_status():
    s = get_state()
    age = (time.time() - s["ts"]) if s["ts"] else None
    text = (
        f"STATUS ({DEVICE_ID})\n"
        f"Camera: {'online' if age is not None and age < 10 else 'NO RECENT FRAME'}\n"
        f"FPS: {s['fps']}\n"
        f"MQTT: {'connected' if mqtt_connected else 'disconnected'}\n"
        f"Chilies in view: {s['total']} (ripe {s['ripe_pct']:.0f}%)\n"
        f"Last intruder: {s['last_intruder'] or 'none'}\n"
        f"Last harvest alert: {s['last_harvest'] or 'none'}\n"
        f"Time: {now_text()}"
    )
    tg_send_text(text)


def cmd_help():
    tg_send_text(
        "Commands:\n"
        "/chili - chilli data + live photo\n"
        "/snapshot - live photo\n"
        "/status - system status\n"
        "/help - this message")


COMMANDS = {
    "/chili": cmd_chili, "/chilli": cmd_chili,
    "chili": cmd_chili, "chilli": cmd_chili,
    "/snapshot": cmd_snapshot, "snapshot": cmd_snapshot, "photo": cmd_snapshot,
    "/status": cmd_status, "status": cmd_status,
    "/help": cmd_help, "/start": cmd_help, "help": cmd_help,
}


def telegram_listener():
    """Long-polls Telegram for messages and answers commands."""
    base = f"https://api.telegram.org/bot{TOKEN}"
    offset = None

    # Ignore messages sent while the script was off
    try:
        r = requests.get(f"{base}/getUpdates",
                         params={"offset": -1, "timeout": 0}, timeout=10)
        res = r.json().get("result", [])
        if res:
            offset = res[-1]["update_id"] + 1
    except Exception as e:
        print("Telegram listener init:", e)

    # Show the commands in Telegram's menu (optional, ignore failure)
    try:
        requests.post(f"{base}/setMyCommands", json={"commands": [
            {"command": "chili", "description": "Chilli data + live photo"},
            {"command": "snapshot", "description": "Live photo"},
            {"command": "status", "description": "System status"},
            {"command": "help", "description": "List commands"},
        ]}, timeout=10)
    except Exception:
        pass

    print("Telegram command listener running")
    while not stop_event.is_set():
        try:
            r = requests.get(
                f"{base}/getUpdates",
                params={"offset": offset, "timeout": 25,
                        "allowed_updates": json.dumps(["message"])},
                timeout=35)
            if r.status_code == 409:
                print("Telegram: another program is polling this bot "
                      "(close other scripts/webhooks). Retrying...")
                time.sleep(5)
                continue
            if r.status_code != 200:
                time.sleep(3)
                continue
            for u in r.json().get("result", []):
                offset = u["update_id"] + 1
                msg = u.get("message")
                if not msg:
                    continue
                if str(msg["chat"]["id"]) != str(CHAT_ID):
                    print("Ignored message from unauthorised chat:",
                          msg["chat"]["id"])
                    continue
                text = (msg.get("text") or "").strip().lower()
                if not text:
                    continue
                word = text.split()[0].split("@")[0]
                handler = COMMANDS.get(word)
                print("Telegram request:", word)
                if handler:
                    handler()
                else:
                    tg_send_text("Unknown command. Send /help")
        except requests.exceptions.RequestException:
            time.sleep(3)           # network hiccup, retry
        except Exception as e:
            print("Telegram listener error:", e)
            time.sleep(3)

# =====================================================================
# MODEL & CAMERA
# =====================================================================
print("Memuatkan model YOLO...")
model = YOLO(YOLO_MODEL)

cap = open_camera()                                       # [UBAH]
if not cap.isOpened():
    print("Camera atau strim tidak dapat dibuka. "
          "Semak CAMERA_SOURCE (URL/indeks) dan sambungan Wi-Fi.")
    sys.exit(1)

kernel = np.ones((5, 5), np.uint8)
last_mqtt = 0.0
last_intruder = 0.0
last_harvest = 0.0
condition_since = None
fps = 0.0
prev_t = time.time()

if telegram_enabled:
    threading.Thread(
        target=tg_send_text,
        args=(f"Smart Farm {DEVICE_ID} dimulakan: {now_text()}",),
        daemon=True).start()
if telegram_enabled:
    threading.Thread(target=telegram_listener, daemon=True).start()
print("Berjalan. Tekan 'q' pada tetingkap camera untuk berhenti.")

try:
    while True:
        ok, frame = cap.read()
        if not ok:                                        # [UBAH] sambung semula
            print("Strim terputus, cuba sambung semula...")
            cap.release()
            time.sleep(2)
            cap = open_camera()
            continue

        frame = fix_rotation(frame)                       # [BARU] betulkan putaran

        t_now = time.time()
        inst = 1.0 / max(t_now - prev_t, 1e-6)
        fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
        prev_t = t_now
        h_img, w_img = frame.shape[:2]
        display = frame.copy()

        # ---------------- Intruder (YOLO COCO) ----------------
        res = model(frame, conf=INTRUDER_CONF, imgsz=YOLO_IMGSZ,
                    classes=list(COCO_INTRUDERS.keys()), verbose=False)[0]
        dets = []
        for b in res.boxes:
            cid = int(b.cls[0])
            conf = float(b.conf[0])
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, x2), min(h_img, y2)
            name, cat = COCO_INTRUDERS[cid]
            dets.append({"type": name, "category": cat, "conf": conf,
                         "bbox": [x1, y1, x2, y2]})
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(display, f"INTRUDER {name} {conf:.2f}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # ---------------- Kematangan cili (warna HSV) ----------------
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (7, 7), 0), cv2.COLOR_BGR2HSV)
        counts = {}
        for name, color, ranges in CLASSES:
            mask = np.zeros(hsv.shape[:2], np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            for d in dets:                               # abaikan kawasan orang
                if d["type"] == "person":
                    x1, y1, x2, y2 = d["bbox"]
                    mask[y1:y2, x1:x2] = 0
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            n = 0
            for c in contours:
                if cv2.contourArea(c) < MIN_AREA:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
                cv2.putText(display, name, (x, max(15, y - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                n += 1
            counts[name] = n

        total = sum(counts.values())
        ripe_pct = round(counts["ripe"] / total * 100, 1) if total else 0.0
        ripe_pct = min(100.0, max(0.0, ripe_pct))

        # ---------------- Paparan skrin ----------------
        y = 25
        for name, n in counts.items():
            cv2.putText(display, f"{name}: {n}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y += 25
        cv2.putText(display, f"Ripe {ripe_pct:.0f}%  Total {total}  FPS {fps:.1f}",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        status_text = ("MQTT OK" if mqtt_connected else "MQTT OFF") + \
                      (" | TG OK" if telegram_enabled else " | TG OFF")
        cv2.putText(display, status_text, (10, h_img - 10),
                update_state(display=display, counts=dict(counts), total=total,
                     ripe_pct=ripe_pct, fps=round(fps, 1),
                     stamp=now_text(), ts=t_now)
                    
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # ---------------- Data berkala: MQTT + CSV ----------------
        if t_now - last_mqtt >= MQTT_INTERVAL:
            stamp_iso = now_iso()
            payload = {
                "device_id": DEVICE_ID, "timestamp": stamp_iso,
                "counts": counts, "total": total,
                "ripe_pct": ripe_pct, "fps": round(fps, 1),
            }
            publish_json(TOPIC_MATURITY, payload, qos=0)
            append_csv(
                os.path.join(LOG_DIR, "maturity_log.csv"),
                ["timestamp", "unripe", "turning", "ripe", "overripe",
                 "total", "ripe_pct", "fps"],
                [stamp_iso, counts["unripe"], counts["turning"],
                 counts["ripe"], counts["overripe"], total, ripe_pct,
                 round(fps, 1)])
            last_mqtt = t_now

        # ---------------- Event: intruder ----------------
        if dets and t_now - last_intruder >= INTRUDER_COOLDOWN:
            best = sorted(dets, key=lambda d: (d["type"] != "person",
                                               -d["conf"]))[0]
            event_id = "INT-" + datetime.now().strftime("%Y%m%d-%H%M%S")
            img_name = f"intruder_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            img_path = os.path.join(EVIDENCE_DIR, img_name)
            cv2.imwrite(img_path, display)
            stamp_iso = now_iso()

            publish_json(TOPIC_INTRUDER, {
                "device_id": DEVICE_ID, "event_id": event_id,
                "timestamp": stamp_iso, "type": best["type"],
                "category": best["category"],
                "confidence": round(best["conf"], 2),
                "count": len(dets), "bbox": best["bbox"],
                "image": img_name,
            }, qos=1)

            caption = (f"INTRUDER DETECTED\n"
                       f"Type: {best['type']} ({best['category']})\n"
                       f"Confidence: {best['conf']:.2f}\n"
                       f"Count: {len(dets)}\n"
                       f"Time: {now_text()}\nCamera: {DEVICE_ID}")
            severity = "critical" if best["type"] == "person" else "warning"

            def log_intruder(sent, delay, _e=event_id, _t=stamp_iso,
                             _b=best, _i=img_name):
                append_csv(
                    os.path.join(LOG_DIR, "intruder_log.csv"),
                    ["event_id", "timestamp", "type", "confidence",
                     "image", "telegram_sent", "delay_s"],
                    [_e, _t, _b["type"], round(_b["conf"], 2), _i, sent, delay])

            dispatch_alert("intruder", severity,
                           f"Intruder: {best['type']} ({best['conf']:.2f})",
                           img_path, caption, time.time(), log_intruder)
            last_intruder = t_now
                        update_state(last_intruder=
                         f"{best['type']} ({best['conf']:.2f}) at {now_text()}")

        # ---------------- Event: cili sedia dituai ----------------
        condition = total >= MIN_PLANTS and ripe_pct >= RIPE_PCT_THRESHOLD
        if condition:
            if condition_since is None:
                condition_since = t_now
            held = (t_now - condition_since) >= HOLD_SECONDS
            if held and t_now - last_harvest >= HARVEST_COOLDOWN:
                img_name = f"harvest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                img_path = os.path.join(EVIDENCE_DIR, img_name)
                cv2.imwrite(img_path, display)
                caption = (f"HARVEST READY\n"
                           f"Ripe: {counts['ripe']} / {total} ({ripe_pct:.0f}%)\n"
                           f"Unripe {counts['unripe']} | Turning {counts['turning']} "
                           f"| Overripe {counts['overripe']}\n"
                           f"Time: {now_text()}\nCamera: {DEVICE_ID}")
                msg = f"Chili ready to harvest: {counts['ripe']}/{total} ripe ({ripe_pct:.0f}%)"
                dispatch_alert("harvest_ready", "info", msg,
                               img_path, caption, time.time())
                last_harvest = t_now
                                update_state(last_harvest=now_text())
        else:
            condition_since = None

        cv2.imshow("Smart Farm Camera", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    stop_event.set()
    cap.release()
    cv2.destroyAllWindows()
    try:
        if mqtt_connected:
            info = client.publish(
                TOPIC_STATUS,
                json.dumps({"device_id": DEVICE_ID, "status": "offline",
                            "timestamp": now_iso()}),
                qos=1, retain=True)
            info.wait_for_publish(timeout=2)
    except Exception:
        pass
    client.loop_stop()
    client.disconnect()
    print("Dihentikan.")
       
