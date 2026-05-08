import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
from tensorflow.keras import applications

# Config
IMG_SIZE = (380, 380)
BOX_SIZE = 190  # ~5cm in pixels (~190x190 px)
class_labels = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy",
    "Leaf Blast",
    "Leaf Sclad",
    "Narrow Brown Spot"
]

solutions = {
    "Bacterial Leaf Blight": "Use resistant varieties, avoid over-irrigation, apply copper-based fungicides.",
    "Brown Spot": "Apply potassium fertilizers and use fungicides like Mancozeb.",
    "Healthy": "No action needed. Keep monitoring regularly.",
    "Leaf Blast": "Use fungicides like Tricyclazole, and avoid excess nitrogen.",
    "Leaf Sclad": "Use clean seeds and proper spacing. Apply recommended fungicides.",
    "Narrow Brown Spot": "Improve field drainage and apply appropriate fungicide sprays."
}

# Load model
model_path = r"C:\Users\rajib\Downloads\paddyshield\model\model_keras_format.keras"
model = tf.keras.models.load_model(model_path)

def predict_image(image_path):
    img = tf.keras.utils.load_img(image_path, target_size=IMG_SIZE)
    img_array = tf.keras.utils.img_to_array(img)
    img_array = applications.efficientnet.preprocess_input(img_array)
    img_array = tf.expand_dims(img_array, 0)
    pred = model.predict(img_array)
    predicted_class = class_labels[np.argmax(pred)]
    confidence = np.max(pred) * 100
    return img, predicted_class, confidence

def create_button(master, text, command):
    btn = tk.Button(master, text=text, command=command,
                    bg="white", fg="black",
                    font=("Segoe UI", 12, "bold"),
                    relief="groove", bd=2, padx=20, pady=10,
                    cursor="hand2",
                    activebackground="#f0f0f0")
    btn.bind("<Enter>", lambda e: btn.config(bg="#e6e6e6"))
    btn.bind("<Leave>", lambda e: btn.config(bg="white"))
    return btn

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Paddy Plant Disease Predictor")
        self.geometry("800x550")
        self.configure(bg="#f9f9f9")

        # Title label
        self.header_label = tk.Label(self, text="🌾 Paddy Plant Disease Predictor 🌾",
                                     font=("Segoe UI", 24, "bold"), bg="#f9f9f9", fg="#b22222")
        self.header_label.grid(row=0, column=0, columnspan=2, pady=20, sticky="n")

        # Upload text above white box
        self.upload_label = tk.Label(self, text="Upload Image", font=("Segoe UI", 14, "bold"), bg="#f9f9f9")
        self.upload_label.grid(row=1, column=0, pady=(10, 5), sticky="s")

        # White box for image display with fixed size
        self.image_frame = tk.Frame(self, bg="white", bd=2, relief="solid",
                                    width=BOX_SIZE, height=BOX_SIZE)
        self.image_frame.grid(row=2, column=0, padx=(40, 20), pady=5, sticky="n")
        self.image_frame.grid_propagate(False)  # fix size

        self.image_label = tk.Label(self.image_frame, bg="white")
        self.image_label.place(relx=0.5, rely=0.5, anchor="center")

        # Detecting text below white box
        self.detect_label = tk.Label(self, text="", font=("Segoe UI", 12, "italic"),
                                     bg="#f9f9f9", fg="#007acc")
        self.detect_label.grid(row=3, column=0, pady=(5, 20), sticky="n")

        # Buttons frame (vertical stack) on right
        self.buttons_frame = tk.Frame(self, bg="#f9f9f9")
        self.buttons_frame.grid(row=1, column=1, rowspan=3, padx=(20, 40), pady=10, sticky="n")

        self.btn_browse = create_button(self.buttons_frame, "📁 Select Image", self.browse_image)
        self.btn_browse.pack(pady=15, fill="x")

        self.btn_reset = create_button(self.buttons_frame, "🔄 Reset", self.reset_app)
        self.btn_reset.pack(pady=15, fill="x")

        self.btn_help = create_button(self.buttons_frame, "❓ Help", self.show_help)
        self.btn_help.pack(pady=15, fill="x")

        # Result label below buttons & image box
        self.result_label = tk.Label(self, text="",
                                     font=("Segoe UI", 14), bg="#f9f9f9", fg="#800000",
                                     wraplength=340, justify="left", padx=10, pady=10)
        self.result_label.grid(row=4, column=0, columnspan=2, sticky="we", padx=40, pady=(10, 30))

        # Configure grid weights
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)

    def browse_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png")]
        )
        if not file_path:
            return

        try:
            self.detect_label.config(text="Detecting... Please wait.")
            self.update_idletasks()

            img, pred_class, conf = predict_image(file_path)
            # Resize to fit box while maintaining aspect ratio
            img_resized = img.resize((BOX_SIZE, BOX_SIZE))
            img_tk = ImageTk.PhotoImage(img_resized)
            self.image_label.configure(image=img_tk)
            self.image_label.image = img_tk

            solution = solutions.get(pred_class, "No solution found.")
            self.result_label.config(
                text=f"Predicted Class: {pred_class}\nConfidence: {conf:.2f}%\n\nSuggested Solution:\n{solution}",
                fg="#800000"
            )
            self.detect_label.config(text="")  # clear detecting message

        except Exception as e:
            self.detect_label.config(text="")
            messagebox.showerror("Error", f"Prediction failed.\n{e}")

    def reset_app(self):
        self.image_label.configure(image="")
        self.image_label.image = None
        self.result_label.config(text="")
        self.detect_label.config(text="")

    def show_help(self):
        messagebox.showinfo("Help", "📸 Step-by-Step Instructions:\n\n"
                                    "1. Click 'Select Image' to choose a rice leaf image.\n"
                                    "2. Wait for the prediction and solution.\n"
                                    "3. Use 'Reset' to start over.\n\n"
                                    "Make sure the image is clear and shows the leaf disease well.")

if __name__ == "__main__":
    app = App()
    app.mainloop()
