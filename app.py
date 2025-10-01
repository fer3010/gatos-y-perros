from flask import Flask, request, render_template
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import io

app = Flask(__name__)

# Cargar modelo entrenado
model = keras.models.load_model("modelofernando.h5")

# Tamaño de imagen esperado por el modelo
image_size = (180, 180)

def prepare_image(image_bytes):
    # Abrir imagen con PIL
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    # Redimensionar
    img = img.resize(image_size)
    # Convertir a array numpy y normalizar
    img_array = np.array(img) / 255.0
    # Añadir dimensión batch
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = ""
    if request.method == "POST":
        if "file" not in request.files:
            prediction_text = "No se subió ningún archivo"
        else:
            file = request.files["file"]
            if file.filename == "":
                prediction_text = "No se seleccionó ningún archivo"
            else:
                image_bytes = file.read()
                img = prepare_image(image_bytes)
                prediction = model.predict(img)[0][0]
                label = "Perro" if prediction > 0.5 else "Gato"
                confidence = prediction if prediction > 0.5 else 1 - prediction
                prediction_text = f"Predicción: {label} con confianza {confidence:.2f}"

    return render_template("index.html", prediction=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)