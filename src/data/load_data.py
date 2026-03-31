import psycopg
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =========================
# 🔹 CARGA DE DATOS
# =========================
def load_data():
    try:
        conn = psycopg.connect(
            "dbname=stock_db user=postgres password=1234 host=localhost port=5432"
        )

        query = "SELECT * FROM stock_prices;"
        df = pd.read_sql(query, conn)

        conn.close()

        print("✅ Datos cargados correctamente")
        return df

    except Exception as e:
        print("❌ Error de conexión:")
        print(e)


# =========================
# 🔹 TARGET
# =========================
def create_target(df):
    df = df.sort_values(by=["ticker", "Datetime"])

    df["future_close"] = df.groupby("ticker")["Close"].shift(-1)
    df["target"] = (df["future_close"] > df["Close"]).astype(int)

    df = df.dropna()

    print("✅ Target creado correctamente")
    print(df[["ticker", "Close", "future_close", "target"]].head())

    return df


# =========================
# 🔹 FEATURES
# =========================
def build_features(df):
    df = df.sort_values(by=["ticker", "Datetime"])

    df["return_1"] = df.groupby("ticker")["Close"].pct_change()

    df["ma_3"] = (
        df.groupby("ticker")["Close"]
        .rolling(window=3)
        .mean()
        .reset_index(level=0, drop=True)
    )

    df["volatility_3"] = (
        df.groupby("ticker")["Close"]
        .rolling(window=3)
        .std()
        .reset_index(level=0, drop=True)
    )

    df["momentum_3"] = df.groupby("ticker")["Close"].pct_change(periods=3)

    df = df.dropna()

    print("✅ Features creadas")
    print(
        df[
            ["ticker", "Close", "return_1", "ma_3", "volatility_3", "momentum_3"]
        ].head()
    )

    return df


# =========================
# 🔹 DATASET ML
# =========================
def prepare_ml_data(df):
    features = ["return_1", "ma_3", "volatility_3", "momentum_3"]

    X = df[features]
    y = df["target"]

    print("✅ Dataset listo para ML")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    return X, y


# =========================
# 🔹 SPLIT TEMPORAL
# =========================
def train_test_split_time(X, y, split_ratio=0.8):
    split_index = int(len(X) * split_ratio)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    print("✅ Split temporal realizado")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    return X_train, X_test, y_train, y_test


# =========================
# 🔹 LOGISTIC REGRESSION
# =========================
def train_logistic(X_train, y_train, X_test, y_test):
    model = LogisticRegression(class_weight="balanced")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n📊 Logistic Regression")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))

    return model


# =========================
# 🔹 RANDOM FOREST
# =========================
def train_random_forest(X_train, y_train, X_test, y_test):
    model = RandomForestClassifier(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n🌳 Random Forest")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))

    # 🔥 Feature Importance
    feature_importance = pd.Series(
        model.feature_importances_, index=X_train.columns
    )

    print("\n🔥 Feature Importance:")
    print(feature_importance.sort_values(ascending=False))

    # 💾 Guardar modelo
    joblib.dump(model, "model.pkl")
    print("\n💾 Modelo guardado como model.pkl")

    return model


# =========================
# 🚀 MAIN
# =========================
if __name__ == "__main__":
    df = load_data()
    df = create_target(df)
    df = build_features(df)

    X, y = prepare_ml_data(df)

    X_train, X_test, y_train, y_test = train_test_split_time(X, y)

    # Modelos
    model_lr = train_logistic(X_train, y_train, X_test, y_test)
    model_rf = train_random_forest(X_train, y_train, X_test, y_test)
    
    