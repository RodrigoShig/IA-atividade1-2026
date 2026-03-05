import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import pandas as pd
import os
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from keras.models import Sequential
from keras.layers import Dense, LSTM
from keras.callbacks import EarlyStopping

for folder in ['models', 'plots']:
    if not os.path.exists(folder):
        os.makedirs(folder)

tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
start_date = "2019-01-01"
window_size = 30 

def create_windows(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])
    return np.array(X), np.array(y)

results_summary = []

for ticker in tickers:
    print(f"\n Processando {ticker}...")
    
    # Coleta
    df = yf.download(ticker, start=start_date)
    series = df[['Close']].dropna()

    # Preparação
    scaler = MinMaxScaler(feature_range=(0, 1))
    series_scaled = scaler.fit_transform(series.values)
    joblib.dump(scaler, f'models/scaler_{ticker}.pkl')
    
    X, y = create_windows(series_scaled, window_size)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Modelo
    model = Sequential([
        LSTM(50, activation='tanh', input_shape=(window_size, 1)),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    model.fit(X_train, y_train, batch_size=32, epochs=30, 
              validation_split=0.1, callbacks=[early_stop], verbose=0)
    
    model.save(f'models/modelo_{ticker}.keras')

    # Previsão e Avaliação
    y_pred = model.predict(X_test)
    y_test_inv = scaler.inverse_transform(y_test)
    y_pred_inv = scaler.inverse_transform(y_pred)
    rmse = np.sqrt(mean_squared_error(y_test_inv, y_pred_inv))

    plt.figure(figsize=(12, 8))
    
    # Análise Exploratória
    plt.subplot(2, 1, 1)
    plt.plot(series, label="Fechamento", color='blue', alpha=0.5)
    plt.plot(series.rolling(20).mean(), label="Média Móvel 20d", color='orange')
    plt.title(f"Histórico e Tendência: {ticker}")
    plt.legend()

    # Real vs Previsto
    plt.subplot(2, 1, 2)
    test_dates = series.index[-len(y_test_inv):]
    plt.plot(test_dates, y_test_inv, label="Real", color='green')
    plt.plot(test_dates, y_pred_inv, label="Previsto (IA)", color='red', linestyle='--')
    plt.title(f"Desempenho do Modelo (RMSE: {rmse:.2f})")
    plt.legend()
    
    plt.tight_layout()
    
    
    plt.savefig(f'plots/resultado_{ticker}.png')
    plt.close() 
    print(f"Gráfico de {ticker} salvo em /plots")

    # PREVISÃO 
    last_window = series_scaled[-window_size:].reshape(1, window_size, 1)
    next_day_pred = model.predict(last_window)
    next_day_price = scaler.inverse_transform(next_day_pred)


    results_summary.append({
        "Ticker": ticker,
        "RMSE": rmse,
        "Previsao": next_day_price[0][0]
        })

# RELATÓRIO FINAL
print("\n" + "="*60)
print(f"{'ATIVO':<10} | {'RMSE (Erro)':<15} | {'PREVISÃO PRÓX. DIA':<20}")
print("-"*60)
for res in results_summary:
    print(f"{res['Ticker']:<10} | {res['RMSE']:<15.2f} | ${res['Previsao']:<20.2f}")
print("="*60)
print("Gráficos detalhados salvos na pasta /plots")

print("\n--- PROCESSO CONCLUÍDO COM SUCESSO ---")