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
        errors.append("ROTATE mesti None,
