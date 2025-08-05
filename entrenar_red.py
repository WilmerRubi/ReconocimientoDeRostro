#librerias necesarias
import numpy as np  #calculos numéricos
import pickle       #guarda el modelo entrenado
import json         #guarda informacion del modelo
import os           #manejo de archivos y directorios
import time         #mide el tiempo de entrenamiento
from cargar_datos import cargar_dataset  #carga el dataset de cargar_datos

#funcion de activacion sigmoide
def sigmoide(Z): return 1 / (1 + np.exp(-Z))

#derivada de la sigmoide
def derivada_sigmoide(A): return A * (1 - A)

#funcion ReLU 
def relu(Z): return np.maximum(0, Z)

#derivada de ReLU 
def relu_derivative(Z): return (Z > 0).astype(float)

#pesos de la red 
def initialize_parameters(input_size, hidden1_size, hidden2_size):
    W1 = np.random.randn(hidden1_size, input_size) * 0.01
    b1 = np.zeros((hidden1_size, 1))
    W2 = np.random.randn(hidden2_size, hidden1_size) * 0.01
    b2 = np.zeros((hidden2_size, 1))
    W3 = np.random.randn(1, hidden2_size) * 0.01
    b3 = np.zeros((1, 1))
    return W1, b1, W2, b2, W3, b3

#forward propagation
def forward_propagation(X, W1, b1, W2, b2, W3, b3):
    Z1 = W1 @ X + b1
    A1 = relu(Z1)
    Z2 = W2 @ A1 + b2
    A2 = relu(Z2)
    Z3 = W3 @ A2 + b3
    A3 = sigmoide(Z3)
    return A3, (X, Z1, A1, Z2, A2, Z3, A3)

#calcula el costo 
def costo(A3, Y):
    m = Y.shape[1]
    return -np.sum(Y * np.log(A3 + 1e-8) + (1 - Y) * np.log(1 - A3 + 1e-8)) / m

#backward propagation
def backward_propagation(X, Y, W3, W2, cache):
    X, Z1, A1, Z2, A2, Z3, A3 = cache
    m = Y.shape[1]

    dZ3 = A3 - Y
    dW3 = (dZ3 @ A2.T) / m
    db3 = np.sum(dZ3, axis=1, keepdims=True) / m

    dA2 = W3.T @ dZ3
    dZ2 = dA2 * relu_derivative(Z2)
    dW2 = (dZ2 @ A1.T) / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m

    dA1 = W2.T @ dZ2
    dZ1 = dA1 * relu_derivative(Z1)
    dW1 = (dZ1 @ X.T) / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m

    return dW1, db1, dW2, db2, dW3, db3

#actualiza los pesos con los gradientes
def update_parameters(W1, b1, W2, b2, W3, b3, dW1, db1, dW2, db2, dW3, db3, lr):
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2
    W3 -= lr * dW3
    b3 -= lr * db3
    return W1, b1, W2, b2, W3, b3

#entrena la red
def train(X, Y, hidden1_size=512, hidden2_size=256, epochs=1000, lr=0.05):
    input_size = X.shape[0]
    W1, b1, W2, b2, W3, b3 = initialize_parameters(input_size, hidden1_size, hidden2_size)

    for i in range(epochs):
        A3, cache = forward_propagation(X, W1, b1, W2, b2, W3, b3)
        cost = costo(A3, Y)
        dW1, db1, dW2, db2, dW3, db3 = backward_propagation(X, Y, W3, W2, cache)
        W1, b1, W2, b2, W3, b3 = update_parameters(W1, b1, W2, b2, W3, b3,
                                                  dW1, db1, dW2, db2, dW3, db3, lr)

        if i % 50 == 0 or i == epochs - 1:
            print(f"Epoch {i}: cost = {cost:.4f}")

    return W1, b1, W2, b2, W3, b3

#prediccion binaria
def predecir(X, W1, b1, W2, b2, W3, b3):
    A3, _ = forward_propagation(X, W1, b1, W2, b2, W3, b3)
    return (A3 > 0.5).astype(int)

#codigo principal
if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_path = os.path.join(current_dir, "dataset")

    X, Y = cargar_dataset(base_path, size=(64, 64))
    print("entrenando la red neuronal con 2 capas ocultas")

    start_time = time.time()

    hidden1, hidden2 = 512, 256
    W1, b1, W2, b2, W3, b3 = train(X, Y, hidden1, hidden2, epochs=1000, lr=0.05)

    end_time = time.time()
    elapsed = end_time - start_time

    #evaluacion
    predictions = predecir(X, W1, b1, W2, b2, W3, b3)
    accuracy = float(np.mean(predictions == Y) * 100)

    #estadisticas
    positivas = int(np.sum(Y))
    negativas = int(Y.shape[1] - positivas)

    #guarda modelo
    with open("modelo.pkl", "wb") as f:
        pickle.dump((W1, b1, W2, b2, W3, b3), f)

    #guarda info
    info = {
        "hidden_layers": 2,
        "neurons": [hidden1, hidden2],
        "accuracy": accuracy,
        "positivas": positivas,
        "negativas": negativas,
    }
    with open("info_modelo.json", "w") as f:
        json.dump(info, f)

    print(f"imagenes positivas: {positivas}")
    print(f"imagenes negativas: {negativas}")
    print(f"precision: {accuracy:.2f}%")

