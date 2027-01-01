
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os

from pandas.tseries.offsets import BDay


# --------------------------------------------------
# 1. Streamlit Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Apple Stock Price Prediction",
    page_icon="🍎",
    layout="wide"
)


# --------------------------------------------------
# 2. File Paths
# --------------------------------------------------

APP_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    APP_DIR,
    "sarima_model.pkl"
)

DATA_PATH = os.path.join(
    APP_DIR,
    "..",
    "P734 Datasets.csv"
)


# --------------------------------------------------
# 3. Load SARIMA Model
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# --------------------------------------------------
# 4. Load Historical Dataset
# --------------------------------------------------

@st.cache_data
def load_data():

    data = pd.read_csv(DATA_PATH)

    data["Date"] = pd.to_datetime(data["Date"])

    data = data.sort_values(
        "Date"
    ).reset_index(drop=True)

    return data


# --------------------------------------------------
# 5. Load Model and Dataset
# --------------------------------------------------

try:

    model = load_model()

    df = load_data()

except Exception as e:

    st.error(
        f"Error loading model or dataset: {e}"
    )

    st.stop()


# --------------------------------------------------
# 6. Application Heading
# --------------------------------------------------

st.title("🍎 Apple Stock Price Prediction")

st.write(
    "An interactive application for exploring historical "
    "Apple stock data and viewing forecasts using the "
    "trained SARIMA model."
)

st.info(
    "This application uses historical data from 2012 to 2019. "
    "The forecast is a historical model demonstration, "
    "not a current stock price prediction."
)


# --------------------------------------------------
# 7. Sidebar Navigation
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Section",
    [
        "Home",
        "Historical Stock Data",
        "Historical Price Visualization",
        "Forecasting"
    ]
)


# --------------------------------------------------
# 8. Home Page
# --------------------------------------------------

if page == "Home":

    st.header(
        "Welcome to the Apple Stock Prediction App"
    )

    st.write(
        "This application allows users to explore Apple's "
        "historical stock market performance and generate "
        "forecasts using a trained SARIMA model."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Start Date",
        df["Date"].min().strftime("%Y-%m-%d")
    )

    col3.metric(
        "End Date",
        df["Date"].max().strftime("%Y-%m-%d")
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


# --------------------------------------------------
# 9. Historical Stock Data
# --------------------------------------------------

elif page == "Historical Stock Data":

    st.header("Historical Apple Stock Data")

    st.write(
        "Explore Apple's historical stock market records."
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Rows",
        len(df)
    )

    col2.metric(
        "Total Columns",
        len(df.columns)
    )


# --------------------------------------------------
# 10. Historical Price Visualization
# --------------------------------------------------

elif page == "Historical Price Visualization":

    st.header(
        "Historical Stock Price Visualization"
    )

    st.write(
        "Explore Apple's historical adjusted closing prices."
    )

    start_date = st.date_input(
        "Select Start Date",
        value=df["Date"].min().date(),
        min_value=df["Date"].min().date(),
        max_value=df["Date"].max().date()
    )

    end_date = st.date_input(
        "Select End Date",
        value=df["Date"].max().date(),
        min_value=df["Date"].min().date(),
        max_value=df["Date"].max().date()
    )

    if start_date > end_date:

        st.warning(
            "Start date must be before end date."
        )

    else:

        filtered_df = df[
            (df["Date"] >= pd.Timestamp(start_date)) &
            (df["Date"] <= pd.Timestamp(end_date))
        ]

        if filtered_df.empty:

            st.warning(
                "No records found for the selected dates."
            )

        else:

            fig = px.line(
                filtered_df,
                x="Date",
                y="Adj Close",
                title="Apple Historical Adjusted Closing Price",
                labels={
                    "Date": "Date",
                    "Adj Close":
                        "Adjusted Closing Price (USD)"
                }
            )

            fig.update_layout(
                hovermode="x unified",
                xaxis_title="Date",
                yaxis_title="Adjusted Closing Price (USD)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Historical Data")

            st.dataframe(
                filtered_df,
                use_container_width=True,
                hide_index=True
            )


# --------------------------------------------------
# 11. Interactive Forecasting
# --------------------------------------------------

elif page == "Forecasting":

    st.header(
        "📈 Apple Stock Price Forecasting"
    )

    st.write(
        "Choose the number of trading days for which "
        "you want to generate adjusted closing price forecasts."
    )

    st.divider()

    # User selects any number of forecast days

    st.subheader("Select Forecasting Period")

    forecast_days = st.number_input(
        "Enter the number of trading days",
        min_value=1,
        max_value=365,
        value=30,
        step=1
    )

    st.caption(
        "You can enter 2, 7, 14, 30, 45, 60, 90 days "
        "or any number between 1 and 365."
    )

    # Generate Forecast Button

    if st.button(
        "Generate Forecast",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                f"Generating {forecast_days}-day forecast..."
            ):

                # Generate forecast using SARIMA model

                forecast = model.forecast(
                    steps=int(forecast_days)
                )

                # Generate future business-day dates

                forecast_dates = pd.bdate_range(
                    start=df["Date"].max() + BDay(1),
                    periods=int(forecast_days)
                )

                # Create forecast DataFrame

                forecast_df = pd.DataFrame({

                    "Date": forecast_dates,

                    "Forecasted Adj Close":
                        list(forecast)

                })

                # Save results in session state

                st.session_state["forecast_df"] = forecast_df

                st.session_state["forecast_days"] = int(
                    forecast_days
                )

                st.success(
                    f"{forecast_days}-trading-day forecast "
                    "generated successfully!"
                )

        except Exception as e:

            st.error(
                f"Unable to generate forecast: {e}"
            )

    # Display Forecast Results

    if "forecast_df" in st.session_state:

        forecast_df = st.session_state["forecast_df"]

        saved_days = st.session_state["forecast_days"]

        st.divider()

        st.subheader(
            f"{saved_days}-Trading-Day Forecast Results"
        )

        # Forecast Table

        st.dataframe(
            forecast_df,
            use_container_width=True,
            hide_index=True
        )

        # Forecast Visualization

        st.subheader(
            "Forecast Visualization"
        )

        fig = px.line(
            forecast_df,
            x="Date",
            y="Forecasted Adj Close",
            markers=True,
            title=(
                f"Apple {saved_days}-Trading-Day "
                "SARIMA Forecast"
            ),
            labels={

                "Date": "Forecast Date",

                "Forecasted Adj Close":
                    "Forecasted Adjusted Closing Price (USD)"

            }
        )

        fig.update_layout(
            hovermode="x unified",
            xaxis_title="Forecast Date",
            yaxis_title="Forecasted Adjusted Closing Price (USD)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Forecast Summary

        st.subheader(
            "Forecast Summary"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "First Forecast",
            f"${forecast_df['Forecasted Adj Close'].iloc[0]:.2f}"
        )

        col2.metric(
            "Last Forecast",
            f"${forecast_df['Forecasted Adj Close'].iloc[-1]:.2f}"
        )

        col3.metric(
            "Forecast Steps",
            len(forecast_df)
        )

        # Download Forecast CSV

        csv_data = forecast_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Forecast CSV",
            data=csv_data,
            file_name=(
                f"apple_{saved_days}_day_forecast.csv"
            ),
            mime="text/csv"
        )

    else:

        st.info(
            "Enter your required number of trading days "
            "and click Generate Forecast."
        )


# --------------------------------------------------
# 12. Footer
# --------------------------------------------------

st.sidebar.markdown("---")

st.sidebar.caption(
    "Apple Stock Price Prediction | SARIMA Model"
)

st.sidebar.caption(
    "Historical educational project"
)
