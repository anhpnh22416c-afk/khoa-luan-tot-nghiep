import os
from pathlib import Path
from io import BytesIO

import streamlit as st
import numpy as np
import pandas as pd
import cv2
from PIL import Image

import torch
from torchvision import models, transforms
from ultralytics import YOLO
from gtts import gTTS


# =========================
# PATHS (repo-relative)
# =========================
ROOT = Path(__file__).parent
WEIGHTS_DIR = ROOT / "weights"
ASSETS_DIR  = ROOT / "assets"

YOLO_COCO_WEIGHTS = "yolo11n.pt"  # ultralytics tự tải
YOLO_SIGN_WEIGHTS = WEIGHTS_DIR / "yolo_sign_best.pt"
RESNET_CKPT       = WEIGHTS_DIR / "best_resnet_cls.pth"
CLASS_MAP_CSV     = ASSETS_DIR / "class_map.csv"

# Optional: nếu bạn không commit weights vào repo, bạn có thể set URL qua secrets/env
YOLO_SIGN_URL = os.getenv("YOLO_SIGN_URL", "").strip()
RESNET_URL    = os.getenv("RESNET_URL", "").strip()


# =========================
# DEFAULT PARAMS
# =========================
LIMIT_NOTE = (
    "Lưu ý: Hệ thống có thể bỏ sót biển báo ở rất xa, bị che khuất, mờ hoặc rung, "
    "ngược sáng hoặc kích thước quá nhỏ so với khung hình."
)

COCO_FOCUS = ["person", "bicycle", "motorcycle", "car", "bus", "truck", "traffic light", "stop sign"]
COCO_VI = {
    "person": "người",
    "bicycle": "xe đạp",
    "motorcycle": "xe máy",
    "car": "ô tô",
    "bus": "xe buýt",
    "truck": "xe tải",
    "traffic light": "đèn tín hiệu giao thông",
    "stop sign": "biển dừng (STOP)",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# HELPERS
# =========================
def ensure_file(path: Path, url: str):
    """Download file if missing (for Streamlit Cloud / no weights committed)."""
    if path.exists():
        return
    if not url:
        raise FileNotFoundError(
            f"Missing file: {path}. "
            f"Bạn cần commit vào repo hoặc set env var URL (YOLO_SIGN_URL / RESNET_URL)."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request
    urllib.request.urlretrieve(url, str(path))

def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def clean_for_tts(s: str) -> str:
    s = s.replace("\n", ". ").replace("=", " ").replace("_", " ")
    while ".." in s:
        s = s.replace("..", ".")
    return s.strip()

def gtts_audio_bytes_vi(text: str) -> bytes:
    fp = BytesIO()
    gTTS(text=text, lang="vi").write_to_fp(fp)
    return fp.getvalue()

def pos_text(x1, y1, x2, y2, W, H):
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    lr = "bên trái" if cx < W/2 else "bên phải"
    tb = "phía trên" if cy < H/2 else "phía dưới"
    return f"{tb} {lr}"


# =========================
# LOAD MODELS (cache_resource)
# =========================
@st.cache_resource
def load_all():
    # Ensure weights exist (download if needed)
    ensure_file(YOLO_SIGN_WEIGHTS, YOLO_SIGN_URL)
    ensure_file(RESNET_CKPT, RESNET_URL)

    # mapping old_name -> new_name (Vietnamese label)
    if not CLASS_MAP_CSV.exists():
        raise FileNotFoundError(f"Missing {CLASS_MAP_CSV}. Put it in assets/class_map.csv")

    df_map = pd.read_csv(CLASS_MAP_CSV, encoding="utf-8", engine="python")
    # file bạn đang dùng có cột: old_name,new_name
    if "old_name" not in df_map.columns or "new_name" not in df_map.columns:
        raise ValueError("class_map.csv phải có 2 cột: old_name,new_name")

    old_to_vi = dict(zip(df_map["old_name"].astype(str), df_map["new_name"].astype(str)))

    # YOLO
    yolo_coco = YOLO(YOLO_COCO_WEIGHTS)
    yolo_sign = YOLO(str(YOLO_SIGN_WEIGHTS))

    # ResNet18 classifier (hỗ trợ cả 2 format ckpt bạn từng lưu)
    ckpt = torch.load(RESNET_CKPT, map_location=DEVICE)

    if isinstance(ckpt, dict):
        classes = ckpt.get("classes", None)
        state = ckpt.get("model_state", None)
        if state is None:
            state = ckpt.get("model", None)
        if state is None and "state_dict" in ckpt:
            state = ckpt["state_dict"]
    else:
        classes = None
        state = ckpt

    if classes is None:
        raise ValueError("Không thấy key 'classes' trong ckpt ResNet. Hãy dùng ckpt bạn train có lưu classes.")

    resnet = models.resnet18(weights=None)
    resnet.fc = torch.nn.Linear(resnet.fc.in_features, len(classes))
    resnet.load_state_dict(state)
    resnet.to(DEVICE)
    resnet.eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std =[0.229, 0.224, 0.225])
    ])

    return yolo_coco, yolo_sign, resnet, tf, classes, old_to_vi


def classify_crop(crop_bgr, resnet, tf, classes):
    pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    x = tf(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = resnet(x)
        prob = torch.softmax(out, dim=1)
        conf, idx = prob.max(1)
    return classes[idx.item()], float(conf.item())


def build_description_vi(coco_counts: dict, sign_items: list, W: int, H: int):
    # COCO summary
    focus = []
    for k in COCO_FOCUS:
        if coco_counts.get(k, 0) > 0:
            focus.append(f"{coco_counts[k]} {COCO_VI.get(k, k)}")

    other = [(k, v) for k, v in coco_counts.items() if k not in COCO_FOCUS]
    other.sort(key=lambda x: x[1], reverse=True)
    other_top = other[:6]

    parts = []
    if focus:
        parts.append("Trong hình có " + ", ".join(focus) + ".")
    else:
        parts.append("Trong hình không phát hiện rõ các thực thể giao thông phổ biến theo COCO ở ngưỡng hiện tại.")

    if other_top:
        extra = ", ".join([f"{v} {k}" for k, v in other_top])
        parts.append(f"Thực thể khác (tham khảo): {extra}.")

    # Signs
    if sign_items:
        parts.append(f"Phát hiện {len(sign_items)} biển báo. Chi tiết:")
        for i, d in enumerate(sign_items, 1):
            x1, y1, x2, y2 = d["bbox"]
            where = pos_text(x1, y1, x2, y2, W, H)
            parts.append(
                f"- Biển báo {i} ({where}): {d['vi_label']} "
                f"(det {d['det_conf']:.2f}, cls {d['cls_conf']:.2f})."
            )
    else:
        parts.append("Không phát hiện được biển báo giao thông rõ ràng trong ảnh.")

    parts.append(LIMIT_NOTE)
    return "\n".join(parts)


# =========================
# STREAMLIT UI
# =========================
st.set_page_config(page_title="Assistive Vision — Traffic Scene (YOLO + Sign + CLS + TTS)", layout="wide")
st.title("Assistive Vision (Demo) — Traffic Scene Description for Low-Vision Users")
st.caption(f"Device: {DEVICE}. Deploy-ready for GitHub/Streamlit Cloud.")

with st.sidebar:
    st.header("Ngưỡng & hiển thị")
    conf_coco = st.slider("COCO conf", 0.05, 0.90, 0.30, 0.05)
    iou_coco  = st.slider("COCO IoU",  0.10, 0.90, 0.55, 0.05)

    conf_sign = st.slider("Sign YOLO conf", 0.05, 0.90, 0.35, 0.05)
    iou_sign  = st.slider("Sign YOLO IoU",  0.10, 0.90, 0.45, 0.05)
    cls_min   = st.slider("Min classifier conf", 0.00, 1.00, 0.35, 0.05)

    show_crops = st.checkbox("Hiển thị crop biển báo", value=False)

uploaded = st.file_uploader("Upload ảnh giao thông (jpg/png/webp)", type=["jpg", "jpeg", "png", "webp"])

if uploaded:
    yolo_coco, yolo_sign, resnet, tf, classes, old_to_vi = load_all()

    # Read image
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        st.error("Không đọc được ảnh. Hãy thử ảnh khác.")
        st.stop()

    H, W = img_bgr.shape[:2]

    # ==============
    # A) YOLO COCO
    # ==============
    r_coco = yolo_coco.predict(source=img_bgr, conf=conf_coco, iou=iou_coco, verbose=False)[0]
    imgA_bgr = r_coco.plot()
    imgA_rgb = bgr_to_rgb(imgA_bgr)

    coco_counts = {}
    for b in r_coco.boxes:
        cls_id = int(b.cls.item())
        name = r_coco.names.get(cls_id, str(cls_id))
        coco_counts[name] = coco_counts.get(name, 0) + 1

    # ==============
    # B) YOLO SIGN + RESNET CLS
    # ==============
    r_sign = yolo_sign.predict(source=img_bgr, conf=conf_sign, iou=iou_sign, verbose=False)[0]
    imgB_bgr = img_bgr.copy()

    sign_items = []
    crops_for_show = []

    if r_sign.boxes is not None and len(r_sign.boxes) > 0:
        for b in r_sign.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            det_conf = float(b.conf.item())

            x1 = max(0, min(W - 1, x1)); x2 = max(0, min(W, x2))
            y1 = max(0, min(H - 1, y1)); y2 = max(0, min(H, y2))
            if x2 <= x1 or y2 <= y1:
                continue

            crop = img_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            old_label, cls_conf = classify_crop(crop, resnet, tf, classes)
            if cls_conf < cls_min:
                # vẫn có thể giữ nếu muốn, nhưng mặc định bỏ các kết quả quá yếu
                continue

            vi_label = old_to_vi.get(str(old_label), str(old_label))

            sign_items.append({
                "bbox": (x1, y1, x2, y2),
                "old_label": str(old_label),
                "vi_label": vi_label,
                "det_conf": det_conf,
                "cls_conf": cls_conf,
            })

            if show_crops:
                crops_for_show.append((vi_label, crop))

    # sort top->bottom left->right
    sign_items.sort(key=lambda d: ((d["bbox"][1] + d["bbox"][3]) // 2, (d["bbox"][0] + d["bbox"][2]) // 2))

    # Draw sign boxes on imgB
    for i, d in enumerate(sign_items, 1):
        x1, y1, x2, y2 = d["bbox"]
        label = f"{i}: {d['old_label']} ({d['cls_conf']:.2f})"
        cv2.rectangle(imgB_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(imgB_bgr, label, (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

    imgB_rgb = bgr_to_rgb(imgB_bgr)

    # ==============
    # DESCRIPTION + TTS
    # ==============
    description_vi = build_description_vi(coco_counts, sign_items, W, H)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Ảnh A — Thực thể giao thông tổng quát (YOLO11 COCO)")
        st.image(imgA_rgb, use_container_width=True)
        st.subheader("Thống kê COCO (trọng tâm giao thông)")
        st.json({k: coco_counts.get(k, 0) for k in COCO_FOCUS})

    with col2:
        st.subheader("Ảnh B — Biển báo (YOLO biển báo + ResNet phân loại)")
        st.image(imgB_rgb, use_container_width=True)
        st.subheader("Danh sách biển báo")
        if sign_items:
            for i, d in enumerate(sign_items, 1):
                st.write(f"{i}. {d['vi_label']}  | code: {d['old_label']}  | det={d['det_conf']:.2f}, cls={d['cls_conf']:.2f}")
        else:
            st.info("Chưa phát hiện biển báo (hoặc bị lọc do conf thấp).")

    if show_crops and crops_for_show:
        st.markdown("---")
        st.subheader("Crops biển báo (để kiểm tra chất lượng phân loại)")
        for name, crop in crops_for_show[:24]:
            st.image(bgr_to_rgb(crop), caption=name, width=220)

    st.markdown("---")
    st.subheader("MÔ TẢ TIẾNG VIỆT (COCO + Biển báo)")
    st.text(description_vi)

    st.subheader("Đọc giọng (gTTS)")
    if st.button("Tạo & phát audio"):
        text_tts = clean_for_tts("Mô tả tiếng Việt. " + description_vi)
        audio_bytes = gtts_audio_bytes_vi(text_tts)
        st.audio(audio_bytes, format="audio/mp3")

    # Download description
    st.download_button(
        "Tải mô tả (.txt)",
        data=description_vi.encode("utf-8"),
        file_name="description_vi.txt",
        mime="text/plain"
    )

else:
    st.info("Hãy upload 1 ảnh để bắt đầu.")
