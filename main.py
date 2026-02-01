import streamlit as st
import numpy as np
import pandas as pd 
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score # To get accuracy

# Cache the data generation so it stays consistent
@st.cache_data
def get_data(n_samples=100):
    np.random.seed(50)
    size = np.random.normal(1500, 300, n_samples) # Increased variance for better visualization
    price = size * 50 + np.random.normal(0, 5000, n_samples)
    return pd.DataFrame({'size': size, 'price': price})

# Cache the model so it doesn't retrain on every click
@st.cache_resource
def train_model(df):
    X = df[['size']]
    y = df['price']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    score = r2_score(y_test, predictions)
    print(f"My actual R2 score is: {score:.2f}")
    
    return model

def main():
    st.set_page_config(page_title="House Predictor", layout="wide")
    st.title("🏠 House Price Prediction App")
    
    # Load data and model
    df = get_data()
    model = train_model(df)

    # 1. Inputs directly on the main page
    st.write("### Enter House Details")
    
    # Using columns to keep the input area neat
    input_col, info_col = st.columns(2)
    
    with input_col:
        input_size = st.number_input('House Size (sq ft)', 500, 2500, 1500)
        predict_button = st.button('Calculate Price', type="primary")

    # 2. Prediction Result
    if predict_button:
        input_df = pd.DataFrame({'size': [input_size]})
        prediction = model.predict(input_df)[0]
        
        st.metric("Estimated Market Price", f"${prediction:,.2f}")
    
    st.divider() # Visual break

    # 3. Visualization
    st.write("### Market Analysis")
    
    fig = px.scatter(df, x="size", y="price", opacity=0.5, template="plotly_white")
    
    # Add regression line
    x_range = np.linspace(df['size'].min(), df['size'].max(), 100)
    y_range = model.predict(pd.DataFrame({'size': x_range}))
    fig.add_scatter(x=x_range, y=y_range, mode='lines', name='Market Trend')
    
    # Add user's prediction point
    input_df = pd.DataFrame({'size': [input_size]})
    current_pred = model.predict(input_df)[0]
    fig.add_scatter(x=[input_size], y=[current_pred], 
                    marker=dict(size=15, color='red', symbol='star'), 
                    name='Your Selection')

    st.plotly_chart(fig, theme="streamlit")

if __name__ == '__main__':
    main()