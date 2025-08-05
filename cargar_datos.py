#librerias necesarias
from PIL import Image  #manejo de imagenes
import numpy as np     #operaciones numericas y matrices
import os              #manejo de archivos y directorios

#Abre la imagen, la convierte a escala de grises y redimensiona
def vectorizar(ruta, size=(64, 64)):
    img = Image.open(ruta).convert("L").resize(size)
    vector = np.array(img).reshape(-1, 1) / 255.0 
    return vector

#carga el dataset ubicado en la misma carpeta del proyecto y crea la lista de datos y etiquetas
def cargar_dataset(base_path, size=(64, 64)):
    carpeta_rostro = os.path.join(base_path, "positivos")
    carpeta_negativos = os.path.join(base_path, "negativos")
    X, Y = [], []

    #tipo de imagenes aceptadas
    def es_imagen(f):
        return f.lower().endswith(('.png', '.jpg', '.jpeg'))

    #procesa las imagenes positivas
    for nombre_archivo in os.listdir(carpeta_rostro):
        if es_imagen(nombre_archivo):
            ruta = os.path.join(carpeta_rostro, nombre_archivo)
            x = vectorizar(ruta, size)
            X.append(x)
            Y.append([1])  # etiqueta positiva

    #procesa las imagenes negativas
    for nombre_archivo in os.listdir(carpeta_negativos):
        if es_imagen(nombre_archivo):
            ruta = os.path.join(carpeta_negativos, nombre_archivo)
            x = vectorizar(ruta, size)
            X.append(x)
            Y.append([0])  # etiqueta negativa

    #convierte listas en arrays
    X = np.hstack(X)
    Y = np.array(Y).reshape(1, -1)

    indices = np.random.permutation(X.shape[1])
    X = X[:, indices]
    Y = Y[:, indices]

    print(f"imagenes positivas: {np.sum(Y==1)}")
    print(f"imagenes negativas: {np.sum(Y==0)}")

    return X, Y

if __name__ == "__main__":
    base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
    cargar_dataset(base_path)