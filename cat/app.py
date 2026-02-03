import os
import uuid
import numpy as np
from PIL import Image, ImageOps

from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename

import tensorflow as tf

# =========================
# CONFIG
# =========================
MODEL_PATH = "/Users/ttdat/Documents/4 môn tốt nghiệp/truyền thông xã hội/cat/cats_and_dogs_small_1.h5"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

#  LUÔN CHỈ GIỮ ĐÚNG 3 ẢNH
KEEP_LAST_UPLOADS = 3

# Label mapping (theo model Kaggle)
CLASS_0_LABEL = "dog"
CLASS_1_LABEL = "cat"
INDEX_TO_LABEL = {0: CLASS_0_LABEL, 1: CLASS_1_LABEL}

# =========================
# FLASK APP
# =========================
app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "static"))
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =========================
# CLEANUP: GIỮ ĐÚNG 3 ẢNH
# =========================
def cleanup_uploads(folder: str, keep_last: int = 3):
    """
    Luôn chỉ giữ đúng keep_last ảnh mới nhất trong folder.
    """
    if not os.path.isdir(folder):
        return

    files = []
    for name in os.listdir(folder):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            continue
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            files.append(path)

    # sort: mới -> cũ (mtime), nếu trùng thì sort theo tên
    files.sort(
        key=lambda p: (os.path.getmtime(p), os.path.basename(p)),
        reverse=True
    )

    # xoá các file vượt quá keep_last
    for old_path in files[keep_last:]:
        try:
            os.remove(old_path)
        except Exception:
            pass


# DỌN NGAY KHI APP START
cleanup_uploads(UPLOAD_FOLDER, keep_last=KEEP_LAST_UPLOADS)


# LOAD MODEL (1 LẦN)
model = tf.keras.models.load_model(MODEL_PATH)
_, H, W, C = model.input_shape


# UTILS
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    img = ImageOps.exif_transpose(img)   # tránh ảnh xoay sai
    img = img.resize((W, H))

    x = np.array(img, dtype=np.float32)
    x = x / 255.0
    x = np.expand_dims(x, axis=0)
    return x


def predict_cat_dog(image_path: str):
    x = preprocess_image(image_path)
    y = model.predict(x, verbose=0)
    y0 = y[0]

    # Sigmoid (1 output)
    if np.size(y0) == 1:
        prob_class1 = float(y0[0])
        if prob_class1 >= 0.5:
            label = CLASS_1_LABEL
            conf = prob_class1
        else:
            label = CLASS_0_LABEL
            conf = 1.0 - prob_class1
        return label, conf

    # Softmax (2 outputs)
    probs = np.array(y0).astype(float)
    idx = int(np.argmax(probs))
    label = INDEX_TO_LABEL.get(idx, f"class_{idx}")
    conf = float(probs[idx])
    return label, conf



# ROUTES
@app.route("/", methods=["GET"])
def home():
    return render_template("index_cat.html", result=None)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return render_template("index_cat.html", result={"error": "Thiếu file ảnh."})

    file = request.files["image"]
    if file.filename == "":
        return render_template("index_cat.html", result={"error": "Bạn chưa chọn ảnh."})

    if not allowed_file(file.filename):
        return render_template("index_cat.html", result={"error": "Chỉ hỗ trợ png / jpg / jpeg / webp."})

    # Lưu ảnh
    ext = secure_filename(file.filename).rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(save_path)

    #  DỌN SAU MỖI LẦN UPLOAD
    cleanup_uploads(app.config["UPLOAD_FOLDER"], keep_last=KEEP_LAST_UPLOADS)

    image_url = url_for("static", filename=f"uploads/{unique_name}")

    try:
        label, conf = predict_cat_dog(save_path)
        result = {
            "label": label,
            "confidence": round(conf * 100, 2),
            "image_url": image_url
        }
    except Exception as e:
        result = {"error": f"Lỗi dự đoán: {str(e)}"}

    return render_template("index_cat.html", result=result)


@app.route("/predict_api", methods=["POST"])
def predict_api():
    if "image" not in request.files:
        return jsonify({"error": "Missing image file"}), 400

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid image file"}), 400

    ext = secure_filename(file.filename).rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(save_path)

    cleanup_uploads(app.config["UPLOAD_FOLDER"], keep_last=KEEP_LAST_UPLOADS)

    image_url = url_for("static", filename=f"uploads/{unique_name}")

    try:
        label, conf = predict_cat_dog(save_path)
        return jsonify({
            "label": label,
            "confidence": float(conf),
            "image_url": image_url
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
