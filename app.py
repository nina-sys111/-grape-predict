import os
from uuid import uuid4

from flask import Flask, render_template, request, jsonify, url_for

from config import UPLOAD_FOLDER, ALLOWED_EXTENSIONS, MAX_CONTENT_LENGTH
from services.predictor import UnifiedPredictor

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

predictor = UnifiedPredictor()

@app.after_request
def add_no_cache_headers(response):
    """开发阶段关闭浏览器缓存，避免前端样式更新后页面仍显示旧版。"""
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/models", methods=["GET"])
def models():
    return jsonify(predictor.available_models())


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models": predictor.model_status()})


@app.route("/api/predict/image", methods=["POST"])
def predict_image():
    if "image" not in request.files:
        return jsonify({"success": False, "message": "未检测到上传图片"}), 400

    file = request.files["image"]
    model = request.form.get("model", "RF")
    compare_all = request.form.get("compare_all", "false").lower() == "true"
    use_time = request.form.get("use_time", "false").lower() == "true"
    time_value = request.form.get("time", None)

    if file.filename == "":
        return jsonify({"success": False, "message": "文件名为空"}), 400
    if not allowed_file(file.filename):
        return jsonify({"success": False, "message": "图片格式不支持"}), 400

    ext = file.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid4().hex}.{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    try:
        result = predictor.predict_image(
            image_path=save_path,
            model_name=model,
            compare_all=compare_all,
            use_time=use_time,
            time_value=time_value,
        )
        result["image_url"] = url_for("static", filename=f"uploads/{filename}")
        return jsonify({"success": True, "message": "预测完成", "data": result})
    except Exception as exc:
        return jsonify({"success": False, "message": str(exc)}), 500


@app.route("/api/predict/lab", methods=["POST"])
def predict_lab():
    data = request.get_json(force=True)
    try:
        result = predictor.predict_lab(data)
        return jsonify({"success": True, "message": "预测完成", "data": result})
    except Exception as exc:
        return jsonify({"success": False, "message": str(exc)}), 400


if __name__ == "__main__":
    app.run()