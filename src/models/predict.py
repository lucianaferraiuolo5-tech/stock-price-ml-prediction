import psycopg
import pandas as pd
import joblib


# =========================
# 🔹 CARGAR DATOS NUEVOS
# =========================
def load_latest_data():
    conn = psycopg.connect(
        "dbname=stock_db user=postgres password=1234 host=localhost port=5432"
    )

    query = """
    SELECT *
    FROM stock_prices
    ORDER BY "Datetime" DESC
    LIMIT 50;
    """

    df = pd.read_sql(query, conn)
    conn.close()

    df = df.sort_values(by=["ticker", "Datetime"])

    return df


# =========================
# 🔹 CREAR FEATURES
# =========================
def build_features(df):
    df["return_1"] = df.groupby("ticker")["Close"].pct_change()

    df["ma_3"] = (
        df.groupby("ticker")["Close"]
        .rolling(3)
        .mean()
        .reset_index(level=0, drop=True)
    )

    df["volatility_3"] = (
        df.groupby("ticker")["Close"]
        .rolling(3)
        .std()
        .reset_index(level=0, drop=True)
    )

    df["momentum_3"] = df.groupby("ticker")["Close"].pct_change(3)

    df = df.dropna()

    return df


# =========================
# 🔹 PREDICCIÓN
# =========================
def predict():
    # 1. cargar datos
    df = load_latest_data()

    # 2. crear features
    df = build_features(df)

    # 3. tomar última fila (dato más reciente)
    latest = df.iloc[-1]

    features = ["return_1", "ma_3", "volatility_3", "momentum_3"]
    X = pd.DataFrame([latest[features]])

    # 4. cargar modelo
    model = joblib.load("model.pkl")

    # 5. predecir
    prediction = model.predict(X)[0]
    proba = model.predict_proba(X)[0]

    print("\n📊 RESULTADO PREDICCIÓN")
    print("Ticker:", latest["ticker"])
    print("Último precio:", latest["Close"])

    if prediction == 1:
        print("📈 Predicción: SUBE")
    else:
        print("📉 Predicción: BAJA")

    print("\n🔢 Probabilidades:")
    print("Baja:", round(proba[0], 2))
    print("Sube:", round(proba[1], 2))


# =========================
# 🚀 MAIN
# =========================
if __name__ == "__main__":
    predict()
    