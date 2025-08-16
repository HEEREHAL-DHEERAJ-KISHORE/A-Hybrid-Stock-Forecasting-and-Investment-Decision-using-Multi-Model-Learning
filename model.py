from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.linear_model import LinearRegression
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import yfinance as yf
import numpy as np
import pandas as pd
from datetime import date, timedelta
import plotly.graph_objs as go
import warnings
import tensorflow as tf
warnings.filterwarnings('ignore')

def calculate_mape(y_true, y_pred):
    """Calculate Mean Absolute Percentage Error"""
    return np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100

def hybrid_prediction(stock, n_days):
    try:
        # Input validation
        if not stock or not isinstance(stock, str):
            raise ValueError("Invalid stock symbol provided")
        if not isinstance(n_days, int) or n_days < 1 or n_days > 30:
            raise ValueError("n_days must be an integer between 1 and 30")
        
        # Set fixed random seeds for consistent model training
        np.random.seed(42)
        tf.random.set_seed(42)
        import os
        os.environ['PYTHONHASHSEED'] = '42'
        os.environ['TF_DETERMINISTIC_OPS'] = '1'
        os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
        
        # Load stock data with better error handling - Use 6 months of data
        try:
            ticker = yf.Ticker(stock)
            df = ticker.history(period='6mo')
        except Exception as e:
            raise ValueError(f"Failed to download data for {stock}: {str(e)}")
            
        if df.empty:
            raise ValueError(f"No data found for stock {stock}")
        
        # Reset index and handle missing values
        df.reset_index(inplace=True)
        
        df['Close'] = df['Close'].ffill()
        

        
        # Enhanced Feature Engineering
        df['Day'] = np.arange(len(df))
        df['lag1'] = df['Close'].shift(1)
        df['lag2'] = df['Close'].shift(2)
        df['lag3'] = df['Close'].shift(3)
        df['ema_10'] = df['Close'].ewm(span=10, adjust=False).mean()
        df['ema_20'] = df['Close'].ewm(span=20, adjust=False).mean()
        
        # Volatility features
        df['returns'] = df['Close'].pct_change()
        df['volatility'] = df['returns'].rolling(window=10).std()
        
        # Handle missing High/Low data safely
        if 'High' in df.columns and 'Low' in df.columns:
            df['price_range'] = df['High'] - df['Low']
            df['price_range_pct'] = df['price_range'] / df['Close']
        else:
            # If High/Low not available, use Close price variation
            df['price_range'] = df['Close'] * 0.02  # 2% default range
            df['price_range_pct'] = 0.02 * np.ones(len(df))  # 2% default range for all rows
        
        # RSI calculation
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        # Handle division by zero in RSI calculation
        rs = np.where(loss > 0, gain / loss, 0)
        df['rsi_14'] = 100 - (100 / (1 + rs))
        
        # MACD
        df['macd'] = df['ema_10'] - df['ema_20']
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        
        # Bollinger Bands
        df['bb_middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        # Handle division by zero in bb_position calculation
        bb_range = df['bb_upper'] - df['bb_lower']
        df['bb_position'] = np.where(bb_range > 0, (df['Close'] - df['bb_lower']) / bb_range, 0.5)
        
        # Forward fill missing values - handle each column separately to avoid DataFrame assignment issues
        for col in ['lag1', 'lag2', 'lag3', 'ema_10', 'ema_20', 'rsi_14', 'volatility', 
                   'price_range_pct', 'macd', 'macd_signal', 'bb_position']:
            if col in df.columns:
                df[col] = df[col].ffill()
        df.dropna(inplace=True)
        
        # Features & Target
        features = ['Day', 'lag1', 'lag2', 'lag3', 'ema_10', 'ema_20', 'rsi_14', 
                   'volatility', 'price_range_pct', 'macd', 'macd_signal', 'bb_position']
        X = df[features].values
        y = df['Close'].values
        
        if len(X) < 50:
            raise ValueError(f"Insufficient data for {stock}. Need at least 50 data points, got {len(X)}")
        
        x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.1, shuffle=False)
        
        # Calculate historical volatility for realistic forecasting
        historical_volatility = df['returns'].std()
        current_price = df['Close'].iloc[-1]
        
        def generate_realistic_forecast(model, base_input, n_days, model_name):
            """Generate realistic forecasts with market dynamics"""
            predictions = []
            forecast_input = base_input.copy()
            
            for day in range(n_days):
                # Get base prediction
                pred = model.predict(forecast_input.values)[0]
                
                # Add realistic market dynamics
                # 1. Add volatility-based noise (reduced magnitude)
                volatility_noise = np.random.normal(0, historical_volatility * current_price * 0.05)
                
                # 2. Add balanced trend-based adjustment (more neutral)
                trend_factor = 1 + (np.random.normal(0, 0.01))  # Smaller trend variation
                
                # 3. More balanced mean reversion (less aggressive)
                if pred > current_price * 1.2:  # Only adjust if prediction is very high
                    pred = pred * 0.99
                elif pred < current_price * 0.8:  # Only adjust if prediction is very low
                    pred = pred * 1.01
                
                # 4. Apply market dynamics
                final_pred = pred * trend_factor + volatility_noise
                
                # Ensure prediction stays reasonable (wider bounds)
                final_pred = max(final_pred, current_price * 0.6)  # Don't go below 60% of current price
                final_pred = min(final_pred, current_price * 1.8)  # Don't go above 180% of current price
                
                predictions.append(final_pred)
                
                # Update features for next iteration - use safer DataFrame operations
                new_row = forecast_input.copy()
                
                # Update basic features
                new_row.iloc[0, new_row.columns.get_loc('Day')] += 1
                new_row.iloc[0, new_row.columns.get_loc('lag3')] = new_row.iloc[0, new_row.columns.get_loc('lag2')]
                new_row.iloc[0, new_row.columns.get_loc('lag2')] = new_row.iloc[0, new_row.columns.get_loc('lag1')]
                new_row.iloc[0, new_row.columns.get_loc('lag1')] = final_pred
                
                # Update EMA with realistic decay
                ema10_idx = new_row.columns.get_loc('ema_10')
                ema20_idx = new_row.columns.get_loc('ema_20')
                new_row.iloc[0, ema10_idx] = (new_row.iloc[0, ema10_idx] * 9 + final_pred) / 10
                new_row.iloc[0, ema20_idx] = (new_row.iloc[0, ema20_idx] * 19 + final_pred) / 20
                
                # Update volatility with realistic calculation
                price_change = final_pred - new_row.iloc[0, new_row.columns.get_loc('lag1')]
                new_volatility = historical_volatility * (0.9 + np.random.normal(0, 0.1))
                new_row.iloc[0, new_row.columns.get_loc('volatility')] = max(new_volatility, 0.001)
                
                # Update RSI with realistic calculation
                if price_change > 0:
                    gain = abs(price_change) * 0.1
                    loss = 0
                else:
                    gain = 0
                    loss = abs(price_change) * 0.1
                
                current_rsi = new_row.iloc[0, new_row.columns.get_loc('rsi_14')]
                new_rsi = current_rsi * 0.9 + (100 - (100 / (1 + (gain + 1e-5) / (loss + 1e-5)))) * 0.1
                new_row.iloc[0, new_row.columns.get_loc('rsi_14')] = max(0, min(100, new_rsi))
                
                # Update MACD
                macd_idx = new_row.columns.get_loc('macd')
                macd_signal_idx = new_row.columns.get_loc('macd_signal')
                new_row.iloc[0, macd_idx] = new_row.iloc[0, ema10_idx] - new_row.iloc[0, ema20_idx]
                new_row.iloc[0, macd_signal_idx] = new_row.iloc[0, macd_idx] * 0.1 + new_row.iloc[0, macd_signal_idx] * 0.9
                
                # Update Bollinger Band position
                new_row.iloc[0, new_row.columns.get_loc('bb_position')] = np.random.uniform(0, 1)
                
                # Update price range percentage
                new_row.iloc[0, new_row.columns.get_loc('price_range_pct')] = np.random.uniform(0.01, 0.05)
                
                forecast_input = new_row
            
            return predictions
        
        # ------------------ Random Forest ------------------
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(x_train, y_train)
        rf_pred_test = rf.predict(x_test)
        rf_forecast_input = df[features].iloc[-1:].copy()
        rf_preds = generate_realistic_forecast(rf, rf_forecast_input, n_days, "Random Forest")
        
        # ------------------ LightGBM ------------------
        lgbm = LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
        lgbm.fit(x_train, y_train)
        lgbm_pred_test = lgbm.predict(x_test)
        lgbm_forecast_input = df[features].iloc[-1:].copy()
        lgbm_preds = generate_realistic_forecast(lgbm, lgbm_forecast_input, n_days, "LightGBM")
        
        # ------------------ XGBoost ------------------
        xgb = XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
        xgb.fit(x_train, y_train)
        xgb_pred_test = xgb.predict(x_test)
        xgb_forecast_input = df[features].iloc[-1:].copy()
        xgb_preds = generate_realistic_forecast(xgb, xgb_forecast_input, n_days, "XGBoost")
        

        
        # ------------------ LSTM ------------------
        scaler = MinMaxScaler()
        scaled_close = scaler.fit_transform(df[['Close']])
        
        seq_len = 30
        X_lstm, y_lstm = [], []
        for i in range(seq_len, len(scaled_close)):
            X_lstm.append(scaled_close[i - seq_len:i, 0])
            y_lstm.append(scaled_close[i, 0])
        X_lstm, y_lstm = np.array(X_lstm), np.array(y_lstm)
        X_lstm = X_lstm.reshape((X_lstm.shape[0], seq_len, 1))
        
        # Split LSTM data
        lstm_split = int(len(X_lstm) * 0.8)
        X_lstm_train, X_lstm_test = X_lstm[:lstm_split], X_lstm[lstm_split:]
        y_lstm_train, y_lstm_test = y_lstm[:lstm_split], y_lstm[lstm_split:]
        
        model = Sequential()
        model.add(LSTM(50, return_sequences=True, input_shape=(seq_len, 1)))
        model.add(Dropout(0.2))
        model.add(LSTM(50, return_sequences=False))
        model.add(Dropout(0.2))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mean_squared_error')
        model.fit(X_lstm_train, y_lstm_train, epochs=20, batch_size=16, verbose=0)
        
        # LSTM test predictions
        lstm_test_pred = model.predict(X_lstm_test, verbose=0).flatten()
        lstm_test_pred = scaler.inverse_transform(lstm_test_pred.reshape(-1, 1)).flatten()
        lstm_y_test = scaler.inverse_transform(y_lstm_test.reshape(-1, 1)).flatten()
        
        # Enhanced LSTM forecasting with volatility
        input_seq = scaled_close[-seq_len:]
        lstm_preds = []
        for day in range(n_days):
            input_reshaped = input_seq.reshape(1, seq_len, 1)
            pred = model.predict(input_reshaped, verbose=0)[0][0]
            
            # Add balanced dynamics to LSTM predictions
            volatility_noise = np.random.normal(0, historical_volatility * 0.05)  # Reduced noise
            trend_factor = 1 + (np.random.normal(0, 0.008))  # Smaller trend variation
            
            pred = pred * trend_factor + volatility_noise
            lstm_preds.append(pred)
            
            input_seq = np.append(input_seq[1:], [[pred]], axis=0)
        
        lstm_pred = scaler.inverse_transform(np.array(lstm_preds).reshape(-1, 1)).flatten()
        
        # Apply balanced constraints to LSTM predictions
        for i in range(len(lstm_pred)):
            if lstm_pred[i] > current_price * 1.2:  # Only adjust very high predictions
                lstm_pred[i] = lstm_pred[i] * 0.98
            elif lstm_pred[i] < current_price * 0.8:  # Only adjust very low predictions
                lstm_pred[i] = lstm_pred[i] * 1.02
        
        # ------------------ Hybrid ------------------
        # Simple average of all models without artificial bias (excluding Gradient Boosting)
        hybrid_pred = (np.array(rf_preds) + np.array(lgbm_preds) + np.array(xgb_preds) + np.array(lstm_pred)) / 4
        hybrid_test_pred = (rf_pred_test + lgbm_pred_test + xgb_pred_test) / 3
        
        # Calculate metrics
        rf_acc = 100 - np.mean(np.abs((y_test - rf_pred_test) / y_test)) * 100
        lgbm_acc = 100 - np.mean(np.abs((y_test - lgbm_pred_test) / y_test)) * 100
        xgb_acc = 100 - np.mean(np.abs((y_test - xgb_pred_test) / y_test)) * 100
        hybrid_acc = 100 - np.mean(np.abs((y_test - hybrid_test_pred) / y_test)) * 100
        
        rf_mse = mean_squared_error(y_test, rf_pred_test)
        lgbm_mse = mean_squared_error(y_test, lgbm_pred_test)
        xgb_mse = mean_squared_error(y_test, xgb_pred_test)
        hybrid_mse = mean_squared_error(y_test, hybrid_test_pred)
        
        rf_mae = mean_absolute_error(y_test, rf_pred_test)
        lgbm_mae = mean_absolute_error(y_test, lgbm_pred_test)
        xgb_mae = mean_absolute_error(y_test, xgb_pred_test)
        hybrid_mae = mean_absolute_error(y_test, hybrid_test_pred)
        
        # LSTM metrics
        if len(lstm_y_test) > 0:
            lstm_acc = 100 - np.mean(np.abs((lstm_y_test - lstm_test_pred) / lstm_y_test)) * 100
            lstm_mse = mean_squared_error(lstm_y_test, lstm_test_pred)
            lstm_mae = mean_absolute_error(lstm_y_test, lstm_test_pred)
        else:
            lstm_acc = 0
            lstm_mse = 0
            lstm_mae = 0
        
        # ------------------ Plot ------------------
        dates = [date.today() + timedelta(days=i) for i in range(1, n_days + 1)]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dates, y=rf_preds, mode='lines+markers', name='Random Forest', line=dict(color='#2E86AB', width=2)))
        fig.add_trace(go.Scatter(x=dates, y=lgbm_preds, mode='lines+markers', name='LightGBM', line=dict(color='#27AE60', width=2)))
        fig.add_trace(go.Scatter(x=dates, y=xgb_preds, mode='lines+markers', name='XGBoost', line=dict(color='#E74C3C', width=2)))
        fig.add_trace(go.Scatter(x=dates, y=lstm_pred, mode='lines+markers', name='LSTM', line=dict(color='#F39C12', width=2)))
        fig.add_trace(go.Scatter(x=dates, y=hybrid_pred, mode='lines+markers', name='Hybrid Fusion', line=dict(width=4, color='#2C3E50')))
        
        fig.update_layout(
            title=f"Advanced Fusion Forecast for {stock.upper()} – Next {n_days} Days",
            xaxis_title="Date",
            yaxis_title="Predicted Price ($)",
            legend_title="Models",
            plot_bgcolor='#FFF8E1',
            paper_bgcolor='#FFF8E1',
            font=dict(color='#2C3E50'),
            xaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
            yaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
            legend=dict(bgcolor='#FFF8E1', bordercolor='#BDC3C7', borderwidth=1),
            height=600,
            showlegend=True
        )
        
        # Metrics
        metrics = {
            "Random Forest": f"MSE: {rf_mse:.4f}, MAE: {rf_mae:.4f}, Accuracy: {rf_acc:.2f}%",
            "LightGBM": f"MSE: {lgbm_mse:.4f}, MAE: {lgbm_mae:.4f}, Accuracy: {lgbm_acc:.2f}%",
            "XGBoost": f"MSE: {xgb_mse:.4f}, MAE: {xgb_mae:.4f}, Accuracy: {xgb_acc:.2f}%",
            "LSTM": f"MSE: {lstm_mse:.4f}, MAE: {lstm_mae:.4f}, Accuracy: {lstm_acc:.2f}%",
            "Hybrid Fusion": f"MSE: {hybrid_mse:.4f}, MAE: {hybrid_mae:.4f}, Accuracy: {hybrid_acc:.2f}%"
        }
        
        return fig, metrics
        
    except Exception as e:
        print(f"Error in hybrid_prediction for {stock}: {str(e)}")
        error_fig = go.Figure()
        error_fig.add_annotation(
            text=f"Error: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="#E74C3C")
        )
        error_fig.update_layout(
            title=f"Error processing {stock}",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            plot_bgcolor='#FFF8E1',
            paper_bgcolor='#FFF8E1',
            font=dict(color='#2C3E50'),
            xaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
            yaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7')
        )
        error_metrics = {"Error": f"Failed to process {stock}: {str(e)}"}
        return error_fig, error_metrics
