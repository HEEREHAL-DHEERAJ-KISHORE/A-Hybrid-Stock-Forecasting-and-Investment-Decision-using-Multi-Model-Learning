# ────────────────────────────────────────────────────────────────────────────────
# app_merged.py  –  Stock Vision (Fusion)  –  rate‑limit‑safe version
# ────────────────────────────────────────────────────────────────────────────────
import time
from datetime import datetime as dt, timedelta
import functools

import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State, MATCH, ALL
from dash.exceptions import PreventUpdate
from dash import callback_context

import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objs as go

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from urllib.parse import urlencode, parse_qs
import requests
from model import hybrid_prediction

# ------------------------------------------------------------------------------
app = dash.Dash(__name__)
app.title = "Stock Vision – Fusion Forecast"
# Dash automatically loads all .css files in the 'assets' folder, including 'assets/style.css'.
app.config.suppress_callback_exceptions = True

# Simple cache for stock data
_stock_cache = {}
_cache_timeout = 300  # 5 minutes

def get_cached_stock_data(ticker, start=None, end=None, period="6mo", interval="1d"):
    """Get stock data with caching"""
    cache_key = f"{ticker}_{start}_{end}_{period}_{interval}"
    current_time = time.time()
    
    if cache_key in _stock_cache:
        cached_data, cache_time = _stock_cache[cache_key]
        if current_time - cache_time < _cache_timeout:
            return cached_data
    
    # If not in cache or expired, fetch new data
    data = safe_download(ticker, start=start, end=end, period=period, interval=interval)
    _stock_cache[cache_key] = (data, current_time)
    
    # Clean old cache entries
    expired_keys = [k for k, (_, t) in _stock_cache.items() if current_time - t > _cache_timeout]
    for k in expired_keys:
        del _stock_cache[k]
    
    return data

# Add this utility function after imports

def get_flat_ticker(params):
    ticker = params.get('ticker', None)
    if isinstance(ticker, list):
        return ticker[0] if ticker else ''
    return ticker or ''

def create_error_figure(message):
    """Create a standardized error figure"""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper", yref="paper",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=16, color="#E74C3C")
    )
    fig.update_layout(
        title="Error",
        xaxis_title="Date",
        yaxis_title="Price ($)",
        height=400,
        plot_bgcolor='#FFF8E1',
        paper_bgcolor='#FFF8E1',
        font=dict(color='#2C3E50'),
        xaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
        yaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7')
    )
    return fig

def create_empty_figure(message="Enter a stock ticker to get started"):
    """Create a standardized empty figure with message"""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper", yref="paper",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=16, color="#7F8C8D")
    )
    fig.update_layout(
        title="No Data",
        xaxis_title="Date",
        yaxis_title="Price ($)",
        height=400,
        plot_bgcolor='#FFF8E1',
        paper_bgcolor='#FFF8E1',
        font=dict(color='#2C3E50'),
        xaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
        yaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7')
    )
    return fig

# Add notification component
def create_notification(message, type="info"):
    """Create a notification component"""
    colors = {
        "info": "#4a90e2",
        "success": "#28a745", 
        "warning": "#ffc107",
        "error": "#dc3545"
    }
    return html.Div([
        html.Div([
            html.Span("×", style={"float": "right", "cursor": "pointer", "fontSize": "1.2rem"}),
            message
        ], style={
            "padding": "1rem",
            "backgroundColor": colors.get(type, "#4a90e2"),
            "color": "white",
            "borderRadius": "8px",
            "marginBottom": "1rem",
            "boxShadow": "0 2px 8px rgba(0,0,0,0.1)"
        })
    ], id="notification-container")

# Update app layout to include notifications
app.layout = html.Div([
    dcc.Location(id='url-main', refresh=False),
    dcc.Store(id='input-store', storage_type='session'),
    html.Div(id='notification-container'),
    html.Div(id='page-content')
])

# ─────────────────────────── Helper: safe_download ────────────────────────────
def safe_download(ticker_str, start=None, end=None,
                  period="6mo", interval="1d",
                  retries=5, pause=2):
    """
    Fetch historical data via yf.Ticker(...).history() with retries/back‑off.
    Returns a DataFrame with Date index; raises if still empty after retries.
    """
    for attempt in range(retries):
        try:
            ticker = yf.Ticker(ticker_str.strip())
            if start and end:
                df = ticker.history(start=start, end=end, interval=interval)
            else:
                df = ticker.history(period=period, interval=interval)
            if not df.empty:
                return df
            raise ValueError("Empty DataFrame")
        except Exception as err:
            wait = pause * (attempt + 1)
            print(f"[Retry {attempt+1}] Could not fetch {ticker_str}: {err}. "
                  f"Waiting {wait}s …")
            time.sleep(wait)
    raise Exception(f"Failed to fetch {ticker_str} after {retries} retries.")

# ─────────────────────────── Plot Helpers ─────────────────────────────────────
def get_stock_price_fig(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['Close'],
                             mode='lines', name='Closing Price', line=dict(color='#2E86AB', width=2)))
    fig.add_trace(go.Scatter(x=df.index, y=df['Open'],
                             mode='lines', name='Opening Price', line=dict(color='#A23B72', width=2)))
    fig.update_layout(
        title="Stock Price (Close & Open)",
        xaxis_title="Date", 
        yaxis_title="Price (USD)",
        plot_bgcolor='#E8F4FD',
        paper_bgcolor='#E8F4FD',
        font=dict(color='#2C3E50'),
        xaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
        yaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
        legend=dict(bgcolor='#E8F4FD', bordercolor='#BDC3C7', borderwidth=1)
    )
    return fig


def get_ema_fig(df):
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['EMA_20'],
                             mode='lines', name='EMA 20', line=dict(color='#27AE60', width=3)))
    fig.update_layout(
        title="Exponential Moving Average (EMA‑20)",
        xaxis_title="Date", 
        yaxis_title="Price (USD)",
        plot_bgcolor='#E8F5E8',
        paper_bgcolor='#E8F5E8',
        font=dict(color='#2C3E50'),
        xaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
        yaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
        legend=dict(bgcolor='#E8F5E8', bordercolor='#BDC3C7', borderwidth=1)
    )
    return fig


def prediction_fig(ticker, days):
    df = safe_download(ticker)         # 6‑month default period
    df['Prediction'] = df[['Close']].shift(-days)

    X = np.array(df[['Close']])[:-days]
    y = np.array(df['Prediction'])[:-days]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    rf = RandomForestRegressor()
    rf.fit(X_train, y_train)

    forecast_vals = rf.predict(np.array(df[['Close']])[-days:])

    mse = mean_squared_error(y_test, rf.predict(X_test))
    mape = np.mean(np.abs((y_test - rf.predict(X_test)) / y_test)) * 100
    print(f"[RF] MSE={mse:.2f}  Accuracy={100-mape:.2f}%")

    future_dates = pd.bdate_range(start=df.index[-1] + timedelta(days=1),
                                  periods=days)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=future_dates, y=forecast_vals,
                             mode='lines', name='Forecast', line=dict(color='#8E44AD', width=3)))
    fig.update_layout(
        title=f"{ticker.upper()} – Forecast for Next {days-1} Days",
        xaxis_title="Date", 
        yaxis_title="Predicted Price (USD)",
        plot_bgcolor='#F4E6FF',
        paper_bgcolor='#F4E6FF',
        font=dict(color='#2C3E50'),
        xaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
        yaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
        legend=dict(bgcolor='#F4E6FF', bordercolor='#BDC3C7', borderwidth=1)
    )
    return fig


def calculate_stop_loss(df, pct=5):
    """Calculate stop loss price based on percentage"""
    if df is None or df.empty:
        return None
    try:
        current_price = df['Close'].iloc[-1]
        if current_price <= 0:
            return None
        return current_price * (1 - pct / 100)
    except Exception as e:
        print(f"Error calculating stop loss: {e}")
        return None


def detect_false_breakouts(df):
    # simple: close higher than previous but then falls next day
    return df[(df['Close'] > df['Close'].shift(1)) &
              (df['Close'].shift(-1) < df['Close'])]

# --- NAVIGATION BAR COMPONENT ---
def nav_bar(current=None, params=None):
    # params: dict of query params to preserve state
    def qp(obj):
        if not obj: return ''
        return '?' + '&'.join(f"{k}={v}" for k, v in obj.items() if v)
    nav_links = [
        ("Home", "/"),
        ("Stock Price", "/price" + qp(params)),
        ("Indicators", "/indicators" + qp(params)),
        ("Forecast", "/forecast" + qp(params)),
        ("Stop Loss", "/stoploss" + qp(params)),
        ("False Breakout", "/breakout" + qp(params)),
    ]
    return html.Nav([
        html.Ul([
            html.Li([
                html.A(label, href=href, className=("nav-link-selected" if current==label else "nav-link"), style={"pointerEvents": "none"} if current==label else {})
            ]) for label, href in nav_links
        ], className="nav-bar-list")
    ], className="nav-bar")

def stock_date_panel(params, page, n_days_enabled=False, hide_dates=False, hide_n_days=False):
    children = [
        dcc.Input(
            id=f"ticker_input_{page}",
            value=params.get('ticker', [""])[0] if isinstance(params.get('ticker', None), list) else params.get('ticker', ""),
            placeholder="Type any US stock ticker (e.g., TSLA, AMZN, NFLX, ...)",
            debounce=True,
            style={"width": "220px", "marginRight": "1.5rem", "fontSize": "1.1rem"},
            autoComplete="off"
        ),
        html.Ul(id=f"ticker_suggestions_{page}", style={"position": "absolute", "zIndex": 1000, "background": "#fff", "listStyle": "none", "padding": 0, "margin": 0, "width": "220px", "boxShadow": "0 2px 8px rgba(44,62,80,0.12)", "borderRadius": "8px", "display": "none"}),
    ]
    if not hide_dates:
        children.append(
            dcc.DatePickerRange(
                id=f"date_range_{page}",
                min_date_allowed=dt(1995, 1, 1),
                max_date_allowed=dt.now(),
                initial_visible_month=dt.now(),
                start_date=params.get('start', [None])[0],
                end_date=params.get('end', [None])[0],
                style={"marginRight": "1.5rem"}
            )
        )
    if n_days_enabled and not hide_n_days:
        children.append(
            dcc.Input(
                id=f"n_days_{page}",
                type="number",
                placeholder="Days",
                min=1,
                max=30,
                value=params.get('n_days', [None])[0] if n_days_enabled else None,
                style={"width": "90px", "display": "inline-block"}
            )
        )
    children.append(html.Button("Update", id=f"update_btn_{page}", n_clicks=0, className="button", style={"marginLeft": "1.5rem"}))
    return html.Div([
        html.Div(children, style={"display": "flex", "alignItems": "center", "justifyContent": "center", "padding": "1.5rem 0", "position": "relative"}),
    ], style={"background": "#fff", "borderRadius": "12px", "boxShadow": "0 2px 12px rgba(44,62,80,0.08)", "marginBottom": "2rem", "marginTop": "1rem"})

# --- Autocomplete callback for ticker suggestions ---
@app.callback(
    Output({'type': 'ticker_suggestions', 'page': MATCH}, 'children'),
    Output({'type': 'ticker_suggestions', 'page': MATCH}, 'style'),
    Input({'type': 'ticker_input', 'page': MATCH}, 'value'),
    prevent_initial_call=True
)
def update_ticker_suggestions(input_value):
    if not input_value or len(input_value) < 1:
        return [], {"display": "none"}
    url = f"https://query2.finance.yahoo.com/v1/finance/search?q={input_value}&quotesCount=6&newsCount=0&lang=en"
    try:
        r = requests.get(url, timeout=2)
        results = r.json().get('quotes', [])
        suggestions = [
            html.Li(f"{item['symbol']} - {item.get('shortname', '')}", style={"padding": "0.5rem 1rem", "cursor": "pointer"}, n_clicks=0, id={"type": "ticker_suggestion_item", "symbol": item['symbol']})
            for item in results if item.get('exchange') in ['NYQ', 'NMS', 'ASE', 'PCX', 'BTS', 'NGM']
        ]
        if not suggestions:
            return [html.Li("No results found", style={"padding": "0.5rem 1rem", "color": "#aaa"})], {"display": "block"}
        return suggestions, {"display": "block"}
    except Exception:
        return [html.Li("Error fetching suggestions", style={"padding": "0.5rem 1rem", "color": "#aaa"})], {"display": "block"}

# --- Callback for ticker suggestion clicks ---
@app.callback(
    Output({'type': 'ticker_input', 'page': MATCH}, 'value'),
    Input({'type': 'ticker_suggestion_item', 'symbol': ALL}, 'n_clicks'),
    State({'type': 'ticker_suggestion_item', 'symbol': ALL}, 'id'),
    prevent_initial_call=True
)
def update_ticker_from_suggestion(n_clicks, ids):
    if not any(n_clicks):
        raise PreventUpdate
    
    # Find which suggestion was clicked
    clicked_idx = [i for i, clicks in enumerate(n_clicks) if clicks]
    if clicked_idx:
        symbol = ids[clicked_idx[0]]['symbol']
        return symbol
    raise PreventUpdate

# --- CALLBACKS: ONE PER GRAPH, HANDLE BOTH UPDATE BUTTON AND PAGE LOAD ---
@app.callback(
    Output('price-graph', 'figure'),
    [Input('update_btn_price', 'n_clicks'), Input('url-main', 'search')],
    [State('ticker_input_price', 'value'),  # <-- new, correct
     State('date_range_price', 'start_date'),
     State('date_range_price', 'end_date')]
)
def update_price_graph(n_clicks, search, ticker, start, end):
    ctx = callback_context
    params = parse_qs(search[1:]) if search else {}
    if ctx.triggered and ctx.triggered[0]['prop_id'].startswith('update_btn_price'):
        # Use input fields
        if not ticker:
            return create_empty_figure()
        df = safe_download_with_error(ticker, start=start, end=end)
        if df is None:
            return create_error_figure(f"No data found for ticker '{ticker}'. Please check the symbol.")
        return get_stock_price_fig(df)
    else:
        # Use URL params
        ticker = params.get('ticker', [None])[0]
        start = params.get('start', [None])[0]
        end = params.get('end', [None])[0]
        if not ticker:
            return create_empty_figure()
        df = safe_download_with_error(ticker, start=start, end=end)
        if df is None:
            return create_error_figure(f"No data found for ticker '{ticker}'. Please check the symbol.")
        return get_stock_price_fig(df)

@app.callback(
    Output('indicators-graph', 'figure'),
    [Input('update_btn_indicators', 'n_clicks'), Input('url-main', 'search')],
    [State('ticker_input_indicators', 'value'),
     State('date_range_indicators', 'start_date'),
     State('date_range_indicators', 'end_date')]
)
def update_indicators_graph(n_clicks, search, ticker, start, end):
    ctx = callback_context
    params = parse_qs(search[1:]) if search else {}
    if ctx.triggered and ctx.triggered[0]['prop_id'].startswith('update_btn_indicators'):
        if not ticker:
            return create_empty_figure()
        df = safe_download_with_error(ticker, start=start, end=end)
        if df is None:
            return create_error_figure(f"No data found for ticker '{ticker}'. Please check the symbol.")
        return get_ema_fig(df)
    else:
        ticker = params.get('ticker', [None])[0]
        start = params.get('start', [None])[0]
        end = params.get('end', [None])[0]
        if not ticker:
            return create_empty_figure()
        df = safe_download_with_error(ticker, start=start, end=end)
        if df is None:
            return create_error_figure(f"No data found for ticker '{ticker}'. Please check the symbol.")
        return get_ema_fig(df)

@app.callback(
    [Output('forecast-graph', 'figure'), Output('forecast-metrics', 'children')],
    [Input('update_btn_forecast', 'n_clicks'), Input('url-main', 'search')],
    [State('ticker_input_forecast', 'value'), State('n_days_forecast', 'value')]
)
def update_forecast_graph(n_clicks, search, ticker, n_days):
    ctx = callback_context
    params = parse_qs(search[1:]) if search else {}
    if ctx.triggered and ctx.triggered[0]['prop_id'].startswith('update_btn_forecast'):
        # Use input fields
        if not ticker or not n_days:
            return create_empty_figure("Enter a stock ticker and number of days"), None
        try:
            print(f"DEBUG: Calling hybrid_prediction with ticker={ticker}, n_days={n_days}")
            result = hybrid_prediction(ticker, int(n_days))
            print(f"DEBUG: Result type: {type(result)}, length: {len(result)}")
            fig, metrics = result
            metrics_card = html.Div([
                html.H4("Advanced Model Metrics", style={"color": "#357ab8", "marginBottom": "1rem", "textAlign": "center"}),
                html.Div([
                    html.Div([
                        html.H5(model_name, style={"color": "#2d3a4b", "marginBottom": "0.5rem", "fontWeight": "bold"}),
                        html.Div([
                            html.Span(metric_part.strip(), style={"display": "block", "marginBottom": "0.3rem", "fontSize": "0.9rem"})
                            for metric_part in metrics_str.split(", ")
                        ], style={"fontSize": "0.85rem", "color": "#4a5568"})
                    ], style={
                        "background": "linear-gradient(135deg, #f7fafc 0%, #edf2f7 100%)",
                        "borderRadius": "8px",
                        "padding": "0.8rem",
                        "margin": "0.3rem",
                        "border": "1px solid #e2e8f0"
                    })
                    for model_name, metrics_str in metrics.items()
                ], style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(280px, 1fr))", "gap": "0.8rem"})
            ], style={"background": "linear-gradient(135deg, #e3eafc 0%, #fbeaff 100%)", "borderRadius": "12px", "padding": "1.5rem", "marginTop": "1.5rem", "boxShadow": "0 4px 16px rgba(44,62,80,0.12)"})
            return fig, metrics_card
        except Exception as e:
            return create_error_figure(str(e)), None
    else:
        ticker = params.get('ticker', [None])[0]
        n_days = params.get('n_days', [None])[0]
        if not ticker or not n_days:
            return create_empty_figure("Enter a stock ticker and number of days"), None
        try:
            print(f"DEBUG: Calling hybrid_prediction with ticker={ticker}, n_days={n_days}")
            result = hybrid_prediction(ticker, int(n_days))
            print(f"DEBUG: Result type: {type(result)}, length: {len(result)}")
            fig, metrics = result
            metrics_card = html.Div([
                html.H4("Advanced Model Metrics", style={"color": "#357ab8", "marginBottom": "1rem", "textAlign": "center"}),
                html.Div([
                    html.Div([
                        html.H5(model_name, style={"color": "#2d3a4b", "marginBottom": "0.5rem", "fontWeight": "bold"}),
                        html.Div([
                            html.Span(metric_part.strip(), style={"display": "block", "marginBottom": "0.3rem", "fontSize": "0.9rem"})
                            for metric_part in metrics_str.split(", ")
                        ], style={"fontSize": "0.85rem", "color": "#4a5568"})
                    ], style={
                        "background": "linear-gradient(135deg, #f7fafc 0%, #edf2f7 100%)",
                        "borderRadius": "8px",
                        "padding": "0.8rem",
                        "margin": "0.3rem",
                        "border": "1px solid #e2e8f0"
                    })
                    for model_name, metrics_str in metrics.items()
                ], style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(280px, 1fr))", "gap": "0.8rem"})
            ], style={"background": "linear-gradient(135deg, #e3eafc 0%, #fbeaff 100%)", "borderRadius": "12px", "padding": "1.5rem", "marginTop": "1.5rem", "boxShadow": "0 4px 16px rgba(44,62,80,0.12)"})
            return fig, metrics_card
        except Exception as e:
            return create_error_figure(str(e)), None

@app.callback(
    Output('stoploss-graph', 'figure'),
    [Input('update_btn_stoploss', 'n_clicks'), Input('url-main', 'search')],
    [State('ticker_input_stoploss', 'value'),
     State('date_range_stoploss', 'start_date'),
     State('date_range_stoploss', 'end_date')]
)
def update_stoploss_graph(n_clicks, search, ticker, start, end):
    ctx = callback_context
    params = parse_qs(search[1:]) if search else {}
    if ctx.triggered and ctx.triggered[0]['prop_id'].startswith('update_btn_stoploss'):
        if not ticker:
            return create_empty_figure()
        df = safe_download_with_error(ticker, start=start, end=end)
        if df is None:
            return create_error_figure(f"No data found for ticker '{ticker}'. Please check the symbol.")
        stop_price = calculate_stop_loss(df)
        if stop_price is None:
            return create_error_figure(f"Unable to calculate stop loss for '{ticker}'.")
        fig = get_stock_price_fig(df)
        fig.add_hline(y=stop_price, line_dash="dash", line_color="#E74C3C")
        fig.add_annotation(x=df.index[-1], y=stop_price, text=f"Stop Loss ${stop_price:.2f}", showarrow=True, arrowhead=2, ax=0, ay=-40, bgcolor="#E8F4FD", bordercolor="#BDC3C7", borderwidth=1, font=dict(color="#2C3E50"))
        return fig
    else:
        ticker = params.get('ticker', [None])[0]
        start = params.get('start', [None])[0]
        end = params.get('end', [None])[0]
        if not ticker:
            return create_empty_figure()
        df = safe_download_with_error(ticker, start=start, end=end)
        if df is None:
            return create_error_figure(f"No data found for ticker '{ticker}'. Please check the symbol.")
        stop_price = calculate_stop_loss(df)
        if stop_price is None:
            return create_error_figure(f"Unable to calculate stop loss for '{ticker}'.")
        fig = get_stock_price_fig(df)
        fig.add_hline(y=stop_price, line_dash="dash", line_color="#E74C3C")
        fig.add_annotation(x=df.index[-1], y=stop_price, text=f"Stop Loss ${stop_price:.2f}", showarrow=True, arrowhead=2, ax=0, ay=-40, bgcolor="#E8F4FD", bordercolor="#BDC3C7", borderwidth=1, font=dict(color="#2C3E50"))
        return fig

@app.callback(
    Output('breakout-graph', 'figure'),
    [Input('update_btn_breakout', 'n_clicks'), Input('url-main', 'search')],
    [State('ticker_input_breakout', 'value'),
     State('date_range_breakout', 'start_date'),
     State('date_range_breakout', 'end_date')]
)
def update_breakout_graph(n_clicks, search, ticker, start, end):
    ctx = callback_context
    params = parse_qs(search[1:]) if search else {}
    if ctx.triggered and ctx.triggered[0]['prop_id'].startswith('update_btn_breakout'):
        if not ticker:
            return create_empty_figure()
        df = safe_download_with_error(ticker, start=start, end=end)
        if df is None:
            return create_error_figure(f"No data found for ticker '{ticker}'. Please check the symbol.")
        breakout_df = detect_false_breakouts(df)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines', name='Close', line=dict(color='#2E86AB', width=2)))
        fig.add_trace(go.Scatter(x=breakout_df.index, y=breakout_df['Close'], mode='markers', name='Breakouts', marker=dict(color='#E74C3C', size=8)))
        fig.update_layout(
            title="Breakout Analysis",
            plot_bgcolor='#FFE6F2',
            paper_bgcolor='#FFE6F2',
            font=dict(color='#2C3E50'),
            xaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
            yaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
            legend=dict(bgcolor='#FFE6F2', bordercolor='#BDC3C7', borderwidth=1)
        )
        return fig
    else:
        ticker = params.get('ticker', [None])[0]
        start = params.get('start', [None])[0]
        end = params.get('end', [None])[0]
        if not ticker:
            return create_empty_figure()
        df = safe_download_with_error(ticker, start=start, end=end)
        if df is None:
            return create_error_figure(f"No data found for ticker '{ticker}'. Please check the symbol.")
        breakout_df = detect_false_breakouts(df)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines', name='Close', line=dict(color='#2E86AB', width=2)))
        fig.add_trace(go.Scatter(x=breakout_df.index, y=breakout_df['Close'], mode='markers', name='Breakouts', marker=dict(color='#E74C3C', size=8)))
        fig.update_layout(
            title="Breakout Analysis",
            plot_bgcolor='#FFE6F2',
            paper_bgcolor='#FFE6F2',
            font=dict(color='#2C3E50'),
            xaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
            yaxis=dict(gridcolor='#BDC3C7', zerolinecolor='#BDC3C7'),
            legend=dict(bgcolor='#FFE6F2', bordercolor='#BDC3C7', borderwidth=1)
        )
        return fig

# --- CALLBACKS TO UPDATE URL WHEN USER CHANGES STOCK/DATE/N_DAYS ---
# --- Update URL on Update button click for each page ---
for page, n_days_enabled in zip(["price", "indicators", "forecast", "stoploss", "breakout", "recommendation"], [False, False, True, False, False, True]):
    if page == 'forecast':
        state_list = [
            State('ticker_input_forecast', 'value'),
            State('n_days_forecast', 'value')
        ]
    elif page == 'recommendation':
        state_list = [
            State('ticker_input_recommendation', 'value'),
            State('n_days_recommendation', 'value')
        ]
    else:
        state_list = [
            State(f'ticker_input_{page}', 'value'),
            State(f'date_range_{page}', 'start_date'),
            State(f'date_range_{page}', 'end_date')
        ]
        if n_days_enabled:
            state_list.append(State(f'n_days_{page}', 'value'))

    @app.callback(
        Output('url-main', 'href', allow_duplicate=True),
        Output('input-store', 'data', allow_duplicate=True),
        [Input(f'update_btn_{page}', 'n_clicks')],
        state_list,
        prevent_initial_call=True
    )
    def update_url_and_store(n_clicks, *args, page=page, n_days_enabled=n_days_enabled):
        if page == 'recommendation':
            ticker, n_days = args if len(args) == 2 else (args[0], None)
            start = end = None
        elif page == 'forecast':
            ticker, n_days = args if len(args) == 2 else (args[0], None)
            start = end = None
        else:
            ticker = args[0]
            start = args[1] if len(args) > 1 else None
            end = args[2] if len(args) > 2 else None
            n_days = args[3] if n_days_enabled and len(args) > 3 else None
        if isinstance(ticker, list):
            ticker = ticker[0] if ticker else ''
        params = {"ticker": ticker}
        if page not in ['forecast', 'recommendation']:
            params["start"] = start
            params["end"] = end
        if n_days_enabled and n_days:
            params["n_days"] = n_days
        qp = '?' + urlencode({k: v for k, v in params.items() if v})
        return f'/{page}{qp}', params

# --- Always use current input values for tab links ---
def analysis_tabs(current, params, store_data=None):
    # Use store_data if available, else fallback to params
    use_params = store_data if store_data else params
    tab_ids = [
        ("Home", ""),
        ("Price Overview", "price"),
        ("Technical Indicators", "indicators"),
        ("Stock Forecaster", "forecast"),
        ("StopLoss Visualizer", "stoploss"),
        ("Breakout Detection", "breakout"),
        ("Smart Recommendation", "recommendation"),
    ]
    tab_links = []
    for label, page in tab_ids:
        href = f'/{page}' if page else '/'
        qp = '?' + urlencode({k: v for k, v in use_params.items() if v}) if use_params and page else ''
        tab_links.append(dcc.Link(label, href=f'{href}{qp}', className=("tab-selected" if current==label else "tab")))
    return html.Div([
        html.Div(tab_links, className="tab-bar")
    ], style={"marginBottom": "2rem", "marginTop": "1rem"})

# --- HOME PAGE ---
def home_layout():
    features = [
        {"icon": "📊", "title": "Price Overview", "desc": "Explore historical Open and Close stock prices in an interactive chart."},
        {"icon": "📈", "title": "Technical Indicators", "desc": "Track market trends using dynamic Exponential Moving Averages (EMA)."},
        {"icon": "🤖", "title": "Stock Forecaster", "desc": "Leverage hybrid models to forecast future stock prices."},
        {"icon": "🚨", "title": "Stop Loss Visualizer", "desc": "Automatically calculate optimal stop loss levels to manage trading risk."},
        {"icon": "🔍", "title": "Breakout Detection", "desc": "Identify false breakouts by comparing consecutive price actions."},
        {"icon": "💡", "title": "Smart Recommendation", "desc": "Get guidance based on predicted trends: Buy, Hold, or Avoid."},
    ]
    return html.Div([
        # Hero Section
        html.Div([
            html.Div([
                html.Img(src="/assets/bull.jpg", style={
                    "width": "170px", "marginBottom": "1.5rem", "borderRadius": "20px",
                    "boxShadow": "0 0 32px 8px #e3eafc, 0 2px 12px rgba(44,62,80,0.10)"
                }),
                html.H1([
                    html.Span("Stock ", style={"color": "#2d3a4b", "fontWeight": "bold"}),
                    html.Span("Vision", style={"color": "#4a90e2", "fontWeight": "bold"}),
                ], style={
                    "fontSize": "3.3rem", "marginBottom": "0.2rem", "letterSpacing": "2px", "textAlign": "center"
                }),
                html.P("Unlock tomorrow's trends, today.",
                       style={"fontSize": "1.25rem", "color": "#357ab8", "marginBottom": "1.2rem", "fontWeight": "500", "textAlign": "center"}),
                html.P("Your all-in-one companion for stock forecasting, technical insight, and smarter trading.",
                       style={"fontSize": "1.1rem", "color": "#2d3a4b", "marginBottom": "2.2rem", "fontWeight": "400", "textAlign": "center"}),
                html.A([
                    "Get Started ",
                    html.Span("→", style={"fontSize": "1.3em", "marginLeft": "0.3em"})
                ], href="/price", className="button", style={
                    "fontSize": "1.25rem", "padding": "1.1rem 2.7rem",
                    "boxShadow": "0 2px 12px rgba(44,62,80,0.12)", "marginBottom": "2.5rem",
                    "background": "linear-gradient(90deg, #4a90e2 60%, #8fbcff 100%)", "color": "#fff", "border": "none"
                }),
            ], style={
                "display": "flex", "flexDirection": "column", "alignItems": "center", "justifyContent": "center", "zIndex": 2
            }),
        ], style={
            "background": "linear-gradient(120deg, #e3eafc 60%, #fbeaff 100%)",
            "padding": "4.5rem 0 2.5rem 0", "borderRadius": "0 0 36px 36px",
            "boxShadow": "0 4px 24px rgba(44,62,80,0.10)", "marginBottom": "-2rem",
            "position": "relative"
        }),
        # Divider
        html.Div(style={
            "height": "32px", "width": "100%", "background": "linear-gradient(90deg, #e3eafc 60%, #fbeaff 100%)",
            "margin": "0 0 2.5rem 0", "borderRadius": "0 0 32px 32px"
        }),
        # Features Section
        html.Div([
            html.H2("Why Stock Vision?", style={
                "textAlign": "center", "color": "#2d3a4b", "fontWeight": "bold",
                "fontSize": "2.1rem", "margin": "2.5rem 0 2.2rem 0"
            }),
            html.Div([
                *[
                    html.Div([
                        html.Div(f["icon"], style={
                            "fontSize": "2.2rem", "marginBottom": "0.7rem", "background": "#e3eafc", "borderRadius": "50%", "width": "3.2rem", "height": "3.2rem", "display": "flex", "alignItems": "center", "justifyContent": "center", "margin": "0 auto 0.7rem auto", "boxShadow": "0 2px 8px rgba(44,62,80,0.08)"
                        }),
                        html.H4(f["title"], style={"fontWeight": "bold", "color": "#357ab8", "marginBottom": "0.5rem", "fontSize": "1.15rem"}),
                        html.P(f["desc"], style={"color": "#2d3a4b", "fontSize": "1.05rem", "marginBottom": "0.7rem"}),
                    ], className="feature-card", style={
                        "background": "#fff", "borderRadius": "18px",
                        "boxShadow": "0 4px 24px rgba(44,62,80,0.10)",
                        "padding": "2.2rem 1.3rem 1.7rem 1.3rem", "margin": "0.7rem",
                        "minWidth": "220px", "maxWidth": "260px", "flex": "1 1 220px",
                        "textAlign": "center", "transition": "transform 0.2s, box-shadow 0.2s"
                    }) for f in features
                ]
            ], style={
                "display": "flex", "flexWrap": "wrap", "justifyContent": "center",
                "gap": "2rem", "marginBottom": "3.5rem"
            })
        ], style={"maxWidth": "1200px", "margin": "0 auto"}),
    ], style={"background": "#f4f6fb", "minHeight": "100vh"})

# --- PAGE LAYOUTS WITH TABS AND DIRECT UPDATE ---
def get_stock_info_card(ticker):
    import yfinance as yf
    try:
        info = yf.Ticker(ticker).info
        name = info.get("shortName", ticker)
        desc = info.get("longBusinessSummary", "No description available.")
        return html.Div([
            html.H4(name, style={"marginBottom": "0.5rem", "color": "#357ab8"}),
            html.P(desc, style={"fontSize": "1.05rem", "color": "#2d3a4b"})
        ], style={
            "background": "#e3eafc", "borderRadius": "10px", "padding": "1.2rem 1.5rem",
            "marginBottom": "1.5rem", "boxShadow": "0 2px 8px rgba(44,62,80,0.08)"
        })
    except Exception:
        return html.Div([
            html.H4(ticker, style={"marginBottom": "0.5rem", "color": "#357ab8"}),
            html.P("No description available.", style={"fontSize": "1.05rem", "color": "#2d3a4b"})
        ], style={
            "background": "#e3eafc", "borderRadius": "10px", "padding": "1.2rem 1.5rem",
            "marginBottom": "1.5rem", "boxShadow": "0 2px 8px rgba(44,62,80,0.08)"
        })

# --- Insert stock info card in each analysis page layout ---
def price_layout(search=None, store_data=None):
    params = parse_qs(search[1:]) if search else {}
    use_params = store_data if store_data else params
    ticker = get_flat_ticker(use_params)
    return html.Div([
        analysis_tabs("Price Overview", params, store_data=store_data),
        html.Div([
            stock_date_panel(use_params, page="price"),
            get_stock_info_card(ticker) if ticker else None,
            html.H3("Price Overview Chart", className="section-header"),
            dcc.Loading(dcc.Graph(id="price-graph"), type="circle"),
        ], className="card"),
    ], className="content")

def indicators_layout(search=None, store_data=None):
    params = parse_qs(search[1:]) if search else {}
    use_params = store_data if store_data else params
    ticker = get_flat_ticker(use_params)
    return html.Div([
        analysis_tabs("Technical Indicators", params, store_data=store_data),
        html.Div([
            stock_date_panel(use_params, page="indicators"),
            html.H3("Technical Indicator (EMA)", className="section-header"),
            dcc.Loading(dcc.Graph(id="indicators-graph"), type="circle"),
        ], className="card"),
    ], className="content")

def forecast_layout(search=None, store_data=None):
    params = parse_qs(search[1:]) if search else {}
    use_params = store_data if store_data else params
    ticker = get_flat_ticker(use_params)
    return html.Div([
        analysis_tabs("Stock Forecaster", params, store_data=store_data),
        html.Div([
            stock_date_panel(use_params, page="forecast", n_days_enabled=True, hide_dates=True, hide_n_days=False),
            html.H3("Predicted Stock Price", className="section-header"),
            dcc.Loading(dcc.Graph(id="forecast-graph"), type="circle"),
            html.Div(id="forecast-metrics", style={"marginTop": "2rem"}),
        ], className="card"),
    ], className="content")

def stoploss_layout(search=None, store_data=None):
    params = parse_qs(search[1:]) if search else {}
    use_params = store_data if store_data else params
    ticker = get_flat_ticker(use_params)
    return html.Div([
        analysis_tabs("StopLoss Visualizer", params, store_data=store_data),
        html.Div([
            stock_date_panel(use_params, page="stoploss"),
            html.H3("Stop Loss Visualisation", className="section-header"),
            dcc.Loading(dcc.Graph(id="stoploss-graph"), type="circle"),
        ], className="card"),
    ], className="content")

def breakout_layout(search=None, store_data=None):
    params = parse_qs(search[1:]) if search else {}
    use_params = store_data if store_data else params
    ticker = get_flat_ticker(use_params)
    return html.Div([
        analysis_tabs("Breakout Detection", params, store_data=store_data),
        html.Div([
            stock_date_panel(use_params, page="breakout"),
            html.H3("False Breakout Visualisation", className="section-header"),
            dcc.Loading(dcc.Graph(id="breakout-graph"), type="circle"),
        ], className="card"),
    ], className="content")

# --- Recommendation Page Layout ---
def recommendation_layout(search=None, store_data=None):
    params = parse_qs(search[1:]) if search else {}
    use_params = store_data if store_data else params
    return html.Div([
        analysis_tabs("Smart Recommendation", params, store_data=store_data),
        html.Div([
            stock_date_panel(use_params, page="recommendation", n_days_enabled=True, hide_dates=True, hide_n_days=False),
            html.H3("Smart Recommendation", className="section-header"),
            dcc.Loading(
                html.Div([
                    html.Div(id="recommendation-output")
                ]),
                type="circle"
            ),
        ], className="card"),
    ], className="content")

# --- Recommendation Tab Callback ---
@app.callback(
    Output("recommendation-output", "children"),
    [Input("update_btn_recommendation", "n_clicks")],
    [State("ticker_input_recommendation", "value"), State("n_days_recommendation", "value")],
    prevent_initial_call=True
)
def update_recommendation_tab(n_clicks, ticker, n_days):
    if not ticker or not n_days:
        return "Enter a stock and number of days, then click Update to get a recommendation."
    try:
        fig, metrics = hybrid_prediction(ticker, int(n_days))
        hybrid_y = None
        for trace in fig['data']:
            if trace['name'] == 'Hybrid Fusion':
                hybrid_y = trace['y']
                break
        if hybrid_y is not None and len(hybrid_y) > 1:
            # Simplified trend calculation
            try:
                # Calculate overall trend
                start_price = hybrid_y[0]
                end_price = hybrid_y[-1]
                total_change = end_price - start_price
                percent_change = (total_change / abs(start_price)) * 100 if abs(start_price) > 1e-8 else 0
                
                # Simple prediction trend string
                prediction_trend_str = f"Prediction Trend: {percent_change:+.1f}%"
                
            except Exception as e:
                print(f"Error calculating prediction trend: {e}")
                percent_change = 0
                prediction_trend_str = f"Prediction Trend: {percent_change:+.1f}%"
            
            # Updated recommendation logic with simplified display
            if percent_change > 1:  # Price is increasing significantly (>1%)
                recommendation = html.Div([
                    html.Div("BUY", style={"color": "green", "fontWeight": "bold", "fontSize": "3rem", "textAlign": "center", "marginBottom": "1rem"}),
                    html.Div("The model predicts a positive trend for the selected period.", style={"textAlign": "center", "fontSize": "1.1rem", "color": "#357ab8", "marginBottom": "0.7rem"}),
                    html.P(prediction_trend_str, style={"fontWeight": "bold", "color": "#357ab8", "textAlign": "center", "fontSize": "1.1rem"})
                ], style={"marginTop": "2.5rem", "display": "flex", "flexDirection": "column", "alignItems": "center", "justifyContent": "center"})
            elif percent_change < -1:  # Price is decreasing significantly (<-1%)
                recommendation = html.Div([
                    html.Div("DON'T BUY", style={"color": "#b80000", "fontWeight": "bold", "fontSize": "2.5rem", "textAlign": "center", "marginBottom": "1rem"}),
                    html.Div("The model predicts a negative trend for the selected period.", style={"textAlign": "center", "fontSize": "1.1rem", "color": "#b80000", "marginBottom": "0.7rem"}),
                    html.P(prediction_trend_str, style={"fontWeight": "bold", "color": "#b80000", "textAlign": "center", "fontSize": "1.1rem"})
                ], style={"marginTop": "2.5rem", "display": "flex", "flexDirection": "column", "alignItems": "center", "justifyContent": "center"})
            else:  # Price is stable (between -1% and +1%)
                recommendation = html.Div([
                    html.Div("HOLD", style={"color": "#e6b800", "fontWeight": "bold", "fontSize": "3rem", "textAlign": "center", "marginBottom": "1rem"}),
                    html.Div("The model predicts a stable trend for the selected period.", style={"textAlign": "center", "fontSize": "1.1rem", "color": "#e6b800", "marginBottom": "0.7rem"}),
                    html.P(prediction_trend_str, style={"fontWeight": "bold", "color": "#e6b800", "textAlign": "center", "fontSize": "1.1rem"})
                ], style={"marginTop": "2.5rem", "display": "flex", "flexDirection": "column", "alignItems": "center", "justifyContent": "center"})
        else:
            recommendation = html.Div("Not enough forecast data for recommendation.")
        return recommendation
    except Exception as e:
        import traceback
        print(f"Error in recommendation callback: {str(e)}")
        return html.Div([
            html.Div("Unable to generate recommendation."),
            html.Pre(str(e)),
            html.Pre(traceback.format_exc(), style={"fontSize": "0.8em", "color": "#a00"})
        ])

# --- Error handling for all graph callbacks ---
def safe_download_with_error(ticker, start=None, end=None, **kwargs):
    try:
        df = safe_download(ticker, start=start, end=end, **kwargs)
        if df is None or df.empty:
            return None
        return df
    except Exception as e:
        print(f"Error downloading {ticker}: {e}")
        return None

# --- PAGE ROUTING ---
@app.callback(Output('page-content', 'children'),
              [Input('url-main', 'pathname'), Input('url-main', 'search')])
def display_page(pathname, search):
    if pathname == '/price':
        return price_layout(search)
    elif pathname == '/indicators':
        return indicators_layout(search)
    elif pathname == '/forecast':
        return forecast_layout(search)
    elif pathname == '/stoploss':
        return stoploss_layout(search)
    elif pathname == '/breakout':
        return breakout_layout(search)
    elif pathname == '/recommendation':
        return recommendation_layout(search)
    else:
        return home_layout()

# ─────────────────────────── main ─────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=8051)
