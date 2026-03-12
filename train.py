import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# wskazanie adresu
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# ustawienie nazwy
mlflow.set_experiment("Lab2")

# Załadowanie zbioru Wine
wine = load_wine()
X = wine.data
y = wine.target

# Podział na zbiór treningowy i testowy
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Listy hiperparametrów do przetestowania w pętli
n_estimators_list = [10, 50, 100]
max_depth_list = [2, 5, None]

print("Rozpoczecie logowania...")

for n_estimators in n_estimators_list:
    for max_depth in max_depth_list:
        with mlflow.start_run():
            print(f"Trenowanie: n_estimators={n_estimators}, max_depth={max_depth}")

            # 4a. Inicjalizacja modelu
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42
            )

            # 4b. Trenowanie modelu
            model.fit(X_train, y_train)

            # 4c. Predykcje
            y_pred = model.predict(X_test)

            # 4d. Obliczenie metryki
            acc = accuracy_score(y_test, y_pred)

            # 4e. Logowanie hiperparametrów do MLflow
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("max_depth", max_depth)

            # 4f. Logowanie metryki do MLflow
            mlflow.log_metric("accuracy", acc)

            # 4g. Logowanie modelu (jako argument pozycyjny bez 'artifact_path')
            mlflow.sklearn.log_model(model, "model")

print("Trening i logowanie zakończone")