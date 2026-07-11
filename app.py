import os
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, url_for
from PIL import Image
import uuid

# ✅ App setup
app = Flask(__name__, template_folder="templates", static_folder="static")

UPLOAD_FOLDER = os.path.join("static", "uploads")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ✅ Load model
model = tf.keras.models.load_model("ovarian_model.keras")


@app.route("/", methods=["GET", "POST"])
def index():
    print("👉 Route is being accessed")

    if request.method == "POST":
        try:
            # ✅ Check file
            if "file" not in request.files:
                return render_template("index.html", error="No file uploaded")

            file = request.files["file"]

            if file.filename == "":
                return render_template("index.html", error="No file selected")

            # ✅ Validate file type
            if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                return render_template("index.html", error="Invalid file type")

            # ✅ Save file with unique name
            filename = str(uuid.uuid4()) + "_" + file.filename
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            print("✅ File saved:", filepath)

            # ✅ Process image
            img = Image.open(filepath).convert("RGB")
            img = img.resize((224, 224))

            img = np.array(img) / 255.0
            img = np.expand_dims(img, axis=0)

            # ✅ Prediction
            pred = model.predict(img)[0][0]
            print("🔍 Prediction value:", pred)

            # ✅ Result logic
            if pred < 0.5:
                result = "Cancerous"
                confidence = round((1 - float(pred)) * 100, 2)
            else:
                result = "Normal"
                confidence = round(float(pred) * 100, 2)

            # ✅ Image path for display
            image_url = url_for('static', filename='uploads/' + filename)

            # ✅ RETURN RESULT PAGE (NO REDIRECT)
            return render_template(
                "results.html",
                prediction=result,
                confidence=confidence,
                image_path=image_url
            )

        except Exception as e:
            print("❌ ERROR:", str(e))
            return render_template("index.html", error=str(e))

    # ✅ GET request
    return render_template("index.html")


# ✅ Test route
@app.route("/test")
def test():
    return "<h1>Flask is working perfectly ✅</h1>"


if __name__ == "__main__":
    app.run(debug=True)