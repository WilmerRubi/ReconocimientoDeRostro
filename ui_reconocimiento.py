#librerias necesarias
import tkinter as tk  #interfaz grafica
from tkinter import filedialog  #selección de archivos
from PIL import Image, ImageTk  #manejo de imagenes
import numpy as np  #operaciones matematicas
import pickle  #cargar el modelo
import json  #leer archivo de configuracion
from cargar_datos import vectorizar  #funcion para convertir imagen a vector

#definicion de funciones de activación
def relu(Z):
    return np.maximum(0, Z)

def sigmoide(Z):
    return 1 / (1 + np.exp(-Z))

#forward propagation
def forward_propagation(X, W1, b1, W2, b2, W3, b3):
    Z1 = W1 @ X + b1
    A1 = relu(Z1)
    
    Z2 = W2 @ A1 + b2
    A2 = relu(Z2)
    
    Z3 = W3 @ A2 + b3
    A3 = sigmoide(Z3)
    
    return A3

# interfaz
class FaceRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Reconocimiento de Rostros")
        self.root.geometry("800x600")
        
        self.selected_image_path = None
        
        #carga el modelo 
        self.load_model_and_info()
        
        tk.Label(root, text="Proyecto IA 1700 Reconocimiento de rostro", 
                 font=("Arial", 18, "bold"), fg="#1e3a8a").pack(pady=10)
        tk.Label(root, text="Wilmer Rubi 20201003604", font=("Arial", 10)).pack()
        
        main_frame = tk.Frame(root)
        main_frame.pack(pady=10, fill="both", expand=True)
        
        left_panel = tk.Frame(main_frame)
        left_panel.pack(side="left", fill="both", expand=True, padx=10)
        
        tk.Label(left_panel, text="Cargar Imagen", font=("Arial", 12, "bold")).pack(anchor="w")
        tk.Button(left_panel, text="Seleccionar Imagen", command=self.load_image).pack(fill="x")
        
        self.image_label = tk.Label(left_panel)
        self.image_label.pack(pady=10)
        
        tk.Button(left_panel, text="Reiniciar", command=self.reset).pack(side="left", expand=True, fill="x")
        tk.Button(left_panel, text="Salir", command=root.quit, fg="red").pack(side="right", expand=True, fill="x")
        
        right_panel = tk.Frame(main_frame)
        right_panel.pack(side="right", fill="both", expand=True, padx=10)
        
        tk.Label(right_panel, text="Resultado del Análisis", font=("Arial", 12, "bold")).pack(anchor="w")
        self.result_label = tk.Label(right_panel, text="", font=("Arial", 12), 
                                     wraplength=300, justify="left")
        self.result_label.pack(pady=10)
        
        self.prob_label = tk.Label(right_panel, text="", font=("Arial", 10))
        self.prob_label.pack()
        
        tk.Label(right_panel, text="Información del Modelo", 
                 font=("Arial", 12, "bold")).pack(anchor="w", pady=(20, 5))
        self.info_label = tk.Label(right_panel, text="", font=("Arial", 9), 
                                   justify="left", bg="#f1f5f9", padx=10, pady=5)
        self.info_label.pack(anchor="w", fill="x")
        
        self.update_info_label()
    
    def load_model_and_info(self):
        with open("modelo.pkl", "rb") as f:
            self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = pickle.load(f)
        with open("info_modelo.json", "r") as f:
            self.info = json.load(f)
    
    def update_info_label(self):
        layers = self.info.get("hidden_layers", "?")
        neurons = self.info.get("neurons", [])
        accuracy = self.info.get("accuracy", 0)
        
        neurons_text = ", ".join(str(n) for n in neurons)
        texto = (
            f"Capas ocultas: {layers}\n"
            f"Neurona(s) por capa: {neurons_text}\n"
            f"Precisión entrenamiento: {accuracy:.2f}%"
        )
        self.info_label.config(text=texto)
    
    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Imagenes", "*.png;*.jpg;*.jpeg")])
        if not file_path:
            return  
        self.selected_image_path = file_path
        
        img = Image.open(file_path)
        img.thumbnail((200, 200)) 
        img_tk = ImageTk.PhotoImage(img)
        self.image_label.configure(image=img_tk)
        self.image_label.image = img_tk 
        self.analyze_image()
    
    def analyze_image(self):
        self.result_label.config(text="Analizando imagen")
        self.root.update_idletasks()
        
        try:
            X = vectorizar(self.selected_image_path, size=(64, 64))
        except Exception as e:
            self.result_label.config(text=f"error al procesar la imagen: {e}")
            return
        
        output = forward_propagation(X, self.W1, self.b1, self.W2, self.b2, self.W3, self.b3)
        prob = output[0, 0] * 100  # porcentaje
        has_face = prob > 50  # decisión
        
        if has_face:
            self.result_label.config(text=f"✅ Es Dwayne ")
        else:
            self.result_label.config(text=f"❌ No es Dwayne ")
        self.prob_label.config(
            text=f"Probabilidad de que sea Dwayne: {prob:.2f}%\n"
                 f"Probabilidad de no sea Dwayne: {100 - prob:.2f}%"
        )

    def reset(self):
        self.image_label.config(image="")
        self.result_label.config(text="")
        self.prob_label.config(text="")
        self.selected_image_path = None

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceRecognitionApp(root)
    root.mainloop()

