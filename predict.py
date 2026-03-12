import mlflow.sklearn
from sklearn.datasets import load_wine
import numpy as np

# Wskazanie adresu
mlflow.set_tracking_uri("http://127.0.0.1:5000")
RUN_ID = "136315e379a1461898a59b043f40d29c"
model_uri = f"runs:/{RUN_ID}/model"

print(f"Ładowanie modelu: {model_uri}")

# Załadowanie modelu
loaded_model = mlflow.sklearn.load_model(model_uri)

# Pobranie kilku próbek ze zbioru
wine = load_wine()
sample_data = wine.data[:3]  # Bierzemy 3 pierwsze próbki
true_labels = wine.target[:3]

# Predykcje na załadowanym modelu
predictions = loaded_model.predict(sample_data)
probabilities = loaded_model.predict_proba(sample_data)

# Wyświetlenie wyników
print("\nWyniki:")
for i in range(len(sample_data)):
    print(f"Próbka {i+1}:")
    print(f"  Prawdziwa klasa: {true_labels[i]}")
    print(f"  Przewidziana klasa przez model: {predictions[i]}")
    print(f"  Prawdopodobieństwa klas: {np.round(probabilities[i], 3)}\n")