
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parents[1]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer 360 Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #F5F7FB;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    color: #172033;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E5E7EB;
    box-shadow: 0 2px 5px rgba(0,0,0,0.04);
}

[data-testid="stMetricLabel"] {
    color: #475569 !important;
}

[data-testid="stMetricValue"] {
    color: #172033 !important;
}

h1, h2, h3 {
    color: #172033;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD CUSTOMER DATA
# ==========================================

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "customer_segments.csv"
)

CHURN_PATH = (
    BASE_DIR
    / "outputs"
    / "final_churn_predictions.csv"
)


@st.cache_data
def load_data():

    data = pd.read_csv(DATA_PATH)

    required_columns = [
        "customer_unique_id",
        "Recency",
        "Frequency",
        "Monetary",
        "Segment_Name"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing customer columns: {missing_columns}"
        )

    data["customer_unique_id"] = (
        data["customer_unique_id"].astype(str)
    )

    return data


@st.cache_data
def load_churn_data():

    data = pd.read_csv(CHURN_PATH)

    required_columns = [
        "customer_unique_id",
        "Snapshot_Date",
        "Repeat_Purchase",
        "Churn",
        "Predicted_Repeat_Purchase",
        "Repeat_Purchase_Probability",
        "Churn_Probability"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing churn columns: {missing_columns}"
        )

    data["customer_unique_id"] = (
        data["customer_unique_id"].astype(str)
    )

    data["Snapshot_Date"] = pd.to_datetime(
        data["Snapshot_Date"],
        errors="coerce"
    )

    probability_columns = [
        "Repeat_Purchase_Probability",
        "Churn_Probability"
    ]

    for column in probability_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna(
        subset=[
            "Snapshot_Date",
            "Churn_Probability",
            "Repeat_Purchase_Probability"
        ]
    )

    return data


try:

    df = load_data()
    churn_df = load_churn_data()

except FileNotFoundError:

    st.error(
        "A required dataset was not found. "
        "Check customer_segments.csv and "
        "final_churn_predictions.csv."
    )

    st.stop()

except Exception as error:

    st.error(f"Unable to load project data: {error}")
    st.stop()


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("📊 Customer 360")

st.sidebar.caption("Business Intelligence Platform")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Customer Segmentation",
        "Customer Explorer",
        "Business Insights",
        "Churn Prediction",
        "AI Assistant"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Customer Filters")

available_segments = sorted(
    df["Segment_Name"].dropna().unique().tolist()
)

selected_segments = st.sidebar.multiselect(
    "Select Customer Segment",
    options=available_segments,
    default=available_segments
)

filtered_df = df[
    df["Segment_Name"].isin(selected_segments)
].copy()

st.sidebar.divider()

st.sidebar.caption("Customer Analytics System")
st.sidebar.caption("Powered by Python and Machine Learning")


# ==========================================
# 5. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.title("Customer 360 Dashboard")

    st.caption(
        "Customer behaviour and business performance overview"
    )

    st.divider()

    st.subheader("Business Performance")

    if filtered_df.empty:

        st.warning("Please select at least one customer segment.")

    else:

        col1, col2, col3, col4 = st.columns(4)

        total_customers = len(filtered_df)
        total_spending = filtered_df["Monetary"].sum()
        average_frequency = filtered_df["Frequency"].mean()
        average_spending = filtered_df["Monetary"].mean()

        col1.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

        col2.metric(
            "Total Spending",
            f"R$ {total_spending:,.2f}"
        )

        col3.metric(
            "Average Frequency",
            f"{average_frequency:.2f}"
        )

        col4.metric(
            "Average Spending",
            f"R$ {average_spending:,.2f}"
        )

        st.divider()

        st.subheader("Customer Distribution")

        segment_counts = (
            filtered_df["Segment_Name"]
            .value_counts()
            .reset_index()
        )

        segment_counts.columns = [
            "Segment",
            "Customers"
        ]

        fig1 = px.pie(
            segment_counts,
            names="Segment",
            values="Customers",
            hole=0.55,
            title="Customer Segment Distribution"
        )

        fig1.update_layout(height=450)

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

        st.subheader("RFM Performance")

        summary = filtered_df.groupby(
            "Segment_Name"
        ).agg(
            Recency=("Recency", "mean"),
            Frequency=("Frequency", "mean"),
            Monetary=("Monetary", "mean")
        ).reset_index()

        col1, col2 = st.columns(2)

        with col1:

            fig2 = px.bar(
                summary,
                x="Segment_Name",
                y="Monetary",
                color="Segment_Name",
                title="Average Customer Spending",
                labels={
                    "Monetary": "Average Spending (BRL)",
                    "Segment_Name": "Customer Segment"
                }
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

        with col2:

            fig3 = px.bar(
                summary,
                x="Segment_Name",
                y="Frequency",
                color="Segment_Name",
                title="Average Purchase Frequency",
                labels={
                    "Frequency": "Average Frequency",
                    "Segment_Name": "Customer Segment"
                }
            )

            st.plotly_chart(
                fig3,
                use_container_width=True
            )

        fig4 = px.bar(
            summary,
            x="Segment_Name",
            y="Recency",
            color="Segment_Name",
            title="Average Recency",
            labels={
                "Recency": "Days Since Last Purchase",
                "Segment_Name": "Customer Segment"
            }
        )

        st.plotly_chart(
            fig4,
            use_container_width=True
        )


# ==========================================
# 6. CUSTOMER SEGMENTATION PAGE
# ==========================================

elif page == "Customer Segmentation":

    st.title("Customer Segmentation")

    st.caption(
        "Explore customer groups created using RFM analysis "
        "and K-Means clustering"
    )

    if filtered_df.empty:

        st.warning("Please select at least one customer segment.")

    else:

        st.subheader("Segment Summary")

        summary = filtered_df.groupby(
            "Segment_Name"
        ).agg(
            Customers=("customer_unique_id", "count"),
            Average_Recency=("Recency", "mean"),
            Average_Frequency=("Frequency", "mean"),
            Average_Spending=("Monetary", "mean")
        ).reset_index()

        summary = summary.round(2)

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("Customer Frequency vs Spending")

        sample_size = min(3000, len(filtered_df))

        scatter_data = filtered_df.sample(
            n=sample_size,
            random_state=42
        )

        fig5 = px.scatter(
            scatter_data,
            x="Frequency",
            y="Monetary",
            color="Segment_Name",
            hover_data=[
                "customer_unique_id",
                "Recency"
            ],
            title="Customer Purchase Behaviour",
            labels={
                "Frequency": "Purchase Frequency",
                "Monetary": "Customer Spending (BRL)",
                "Segment_Name": "Customer Segment"
            }
        )

        fig5.update_layout(height=500)

        st.plotly_chart(
            fig5,
            use_container_width=True
        )

        st.divider()

        st.subheader("Spending Distribution by Segment")

        upper_limit = filtered_df["Monetary"].quantile(0.95)

        fig6 = px.box(
            filtered_df,
            x="Segment_Name",
            y="Monetary",
            color="Segment_Name",
            title="Spending Distribution (95th Percentile View)",
            labels={
                "Monetary": "Spending (BRL)",
                "Segment_Name": "Customer Segment"
            }
        )

        if upper_limit > 0:

            fig6.update_yaxes(
                range=[0, upper_limit]
            )

        fig6.update_layout(
            height=500,
            showlegend=False
        )

        st.plotly_chart(
            fig6,
            use_container_width=True
        )

        st.caption(
            "The chart view is limited to the 95th percentile "
            "for easier comparison. Original records are unchanged."
        )


# ==========================================
# 7. CUSTOMER EXPLORER PAGE
# ==========================================

elif page == "Customer Explorer":

    st.title("Customer Explorer")

    st.caption(
        "Search, analyse and download individual customer records"
    )

    search = st.text_input(
        "Search Customer ID",
        placeholder="Enter customer unique ID"
    )

    customer_data = filtered_df.copy()

    if search:

        customer_data = customer_data[
            customer_data["customer_unique_id"]
            .astype(str)
            .str.contains(
                search,
                case=False,
                na=False
            )
        ]

    st.subheader(
        f"Customers Found: {len(customer_data):,}"
    )

    display_columns = [
        "customer_unique_id",
        "Recency",
        "Frequency",
        "Monetary",
        "Segment_Name"
    ]

    st.dataframe(
        customer_data[display_columns],
        use_container_width=True,
        hide_index=True
    )

    csv_data = customer_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Customer Data",
        data=csv_data,
        file_name="customer_360_customers.csv",
        mime="text/csv"
    )


# ==========================================
# 8. BUSINESS INSIGHTS PAGE
# ==========================================

elif page == "Business Insights":

    st.title("Business Insights")

    st.caption(
        "Customer behaviour findings and business recommendations"
    )

    if filtered_df.empty:

        st.warning("Please select at least one customer segment.")

    else:

        st.subheader("Key Findings")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Customers Analysed",
            f"{len(filtered_df):,}"
        )

        col2.metric(
            "Average Spending",
            f"R$ {filtered_df['Monetary'].mean():,.2f}"
        )

        col3.metric(
            "Average Frequency",
            f"{filtered_df['Frequency'].mean():.2f}"
        )

        st.divider()

        st.subheader("Segment Performance")

        business_summary = filtered_df.groupby(
            "Segment_Name"
        ).agg(
            Customers=("customer_unique_id", "count"),
            Average_Spending=("Monetary", "mean"),
            Average_Frequency=("Frequency", "mean"),
            Average_Recency=("Recency", "mean")
        ).reset_index()

        business_summary = business_summary.round(2)

        st.dataframe(
            business_summary,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("Business Recommendations")

        st.markdown("""
        **1. Encourage Repeat Purchases**

        Offer personalised promotions and follow-up campaigns
        to encourage one-time customers to purchase again.

        **2. Reward Higher-Spending Customers**

        Introduce loyalty benefits, exclusive offers and
        personalised shopping experiences.

        **3. Improve Customer Engagement**

        Use customer purchase history to create relevant
        marketing campaigns.

        **4. Monitor Customer Recency**

        Identify customers who have not purchased recently
        and develop suitable re-engagement campaigns.

        **5. Improve Customer Retention**

        Monitor purchase frequency and customer spending
        to identify opportunities for long-term relationships.
        """)


# ==========================================
# 9. CHURN PREDICTION PAGE
# ==========================================

elif page == "Churn Prediction":

    st.title("🎯 Customer Churn Prediction")

    st.caption(
        "Identify customers with a higher predicted probability "
        "of not making another purchase within 180 days."
    )

    st.info(
        "This is a historical model evaluation dataset with "
        "January–March 2018 snapshots. These are not live "
        "predictions of current customers."
    )

    st.divider()

    # --------------------------------------
    # 1. SNAPSHOT DATE FILTER
    # --------------------------------------

    st.subheader("Select Analysis Snapshot")

    available_dates = sorted(
        churn_df["Snapshot_Date"].dropna().unique()
    )

    if not available_dates:

        st.warning("No valid snapshot dates are available.")

    else:

        selected_date = st.selectbox(
            "Snapshot Date",
            options=available_dates,
            format_func=lambda date: pd.Timestamp(date).strftime(
                "%B %Y"
            )
        )

        snapshot_df = churn_df[
            churn_df["Snapshot_Date"] == selected_date
        ].copy()

        # Join customer segmentation information

        customer_info = df[
            [
                "customer_unique_id",
                "Recency",
                "Frequency",
                "Monetary",
                "Segment_Name"
            ]
        ].drop_duplicates(
            subset=["customer_unique_id"]
        )

        snapshot_df = snapshot_df.merge(
            customer_info,
            on="customer_unique_id",
            how="left"
        )

        # Apply sidebar segment filters

        snapshot_df = snapshot_df[
            snapshot_df["Segment_Name"].isin(selected_segments)
        ].copy()

        if snapshot_df.empty:

            st.warning(
                "No churn records match the selected customer segments."
            )

        else:

            # ----------------------------------
            # 2. CUSTOMER RISK CLASSIFICATION
            # ----------------------------------

            snapshot_df["Risk_Level"] = pd.cut(
                snapshot_df["Churn_Probability"],
                bins=[-0.001, 0.40, 0.70, 1.001],
                labels=[
                    "Low Risk",
                    "Medium Risk",
                    "High Risk"
                ]
            )

            high_risk = snapshot_df[
                snapshot_df["Risk_Level"] == "High Risk"
            ]

            medium_risk = snapshot_df[
                snapshot_df["Risk_Level"] == "Medium Risk"
            ]

            low_risk = snapshot_df[
                snapshot_df["Risk_Level"] == "Low Risk"
            ]

            predicted_churn = snapshot_df[
                snapshot_df["Predicted_Repeat_Purchase"] == 0
            ]

            # ----------------------------------
            # 3. KEY CHURN METRICS
            # ----------------------------------

            st.subheader("Churn Risk Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Customers Analysed",
                f"{len(snapshot_df):,}"
            )

            col2.metric(
                "High-Risk Customers",
                f"{len(high_risk):,}",
                delta=f"{len(high_risk) / len(snapshot_df) * 100:.1f}% of customers",
                delta_color="inverse"
            )

            col3.metric(
                "Predicted Churn",
                f"{len(predicted_churn):,}"
            )

            col4.metric(
                "Average Churn Probability",
                f"{snapshot_df['Churn_Probability'].mean() * 100:.2f}%"
            )

            st.divider()

            # ----------------------------------
            # 4. RISK CATEGORY METRICS
            # ----------------------------------

            st.subheader("Customer Risk Categories")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "🔴 High Risk",
                f"{len(high_risk):,}"
            )

            col2.metric(
                "🟠 Medium Risk",
                f"{len(medium_risk):,}"
            )

            col3.metric(
                "🟢 Low Risk",
                f"{len(low_risk):,}"
            )

            st.caption(
                "Risk bands are dashboard-defined probability ranges: "
                "High ≥70%, Medium 40–69.9%, Low below 40%. "
                "They are not independently calibrated risk categories."
            )

            st.divider()

            # ----------------------------------
            # 5. RISK DISTRIBUTION CHART
            # ----------------------------------

            st.subheader("Churn Risk Distribution")

            risk_summary = pd.DataFrame({
                "Risk Level": [
                    "High Risk",
                    "Medium Risk",
                    "Low Risk"
                ],
                "Customers": [
                    len(high_risk),
                    len(medium_risk),
                    len(low_risk)
                ]
            })

            fig_risk = px.pie(
                risk_summary,
                names="Risk Level",
                values="Customers",
                hole=0.55,
                title="Customer Distribution by Churn Risk"
            )

            fig_risk.update_layout(height=420)

            st.plotly_chart(
                fig_risk,
                use_container_width=True
            )

            # ----------------------------------
            # 6. CHURN PROBABILITY DISTRIBUTION
            # ----------------------------------

            st.subheader("Churn Probability Distribution")

            fig_probability = px.histogram(
                snapshot_df,
                x="Churn_Probability",
                nbins=30,
                title="Distribution of Predicted Churn Probabilities",
                labels={
                    "Churn_Probability": "Churn Probability",
                    "count": "Number of Customers"
                }
            )

            fig_probability.update_layout(height=400)

            st.plotly_chart(
                fig_probability,
                use_container_width=True
            )

            st.divider()

            # ----------------------------------
            # 7. HIGH-RISK CUSTOMER EXPLORER
            # ----------------------------------

            st.subheader("High-Risk Customer Explorer")

            risk_filter = st.selectbox(
                "Filter by Risk Category",
                [
                    "All Customers",
                    "High Risk",
                    "Medium Risk",
                    "Low Risk",
                    "Predicted Churn"
                ]
            )

            if risk_filter == "High Risk":

                risk_data = high_risk.copy()

            elif risk_filter == "Medium Risk":

                risk_data = medium_risk.copy()

            elif risk_filter == "Low Risk":

                risk_data = low_risk.copy()

            elif risk_filter == "Predicted Churn":

                risk_data = predicted_churn.copy()

            else:

                risk_data = snapshot_df.copy()

            customer_search = st.text_input(
                "Search Customer ID",
                placeholder="Enter customer unique ID"
            )

            if customer_search:

                risk_data = risk_data[
                    risk_data["customer_unique_id"]
                    .astype(str)
                    .str.contains(
                        customer_search,
                        case=False,
                        na=False
                    )
                ]

            risk_data = risk_data.sort_values(
                "Churn_Probability",
                ascending=False
            )

            st.write(
                f"Customers found: **{len(risk_data):,}**"
            )

            display_columns = [
                "customer_unique_id",
                "Segment_Name",
                "Recency",
                "Frequency",
                "Monetary",
                "Churn_Probability",
                "Repeat_Purchase_Probability",
                "Risk_Level",
                "Predicted_Repeat_Purchase"
            ]

            st.dataframe(
                risk_data[display_columns].style.format({
                    "Recency": "{:.0f}",
                    "Frequency": "{:.2f}",
                    "Monetary": "R$ {:.2f}",
                    "Churn_Probability": "{:.2%}",
                    "Repeat_Purchase_Probability": "{:.2%}"
                }),
                use_container_width=True,
                hide_index=True
            )

            # ----------------------------------
            # 8. DOWNLOAD CHURN REPORT
            # ----------------------------------

            st.divider()

            st.subheader("📥 Download Churn Report")

            download_columns = [
                "customer_unique_id",
                "Snapshot_Date",
                "Churn_Probability",
                "Repeat_Purchase_Probability",
                "Predicted_Repeat_Purchase",
                "Risk_Level",
                "Recency",
                "Frequency",
                "Monetary",
                "Segment_Name"
            ]

            download_data = risk_data[
                download_columns
            ].copy()

            csv_data = download_data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Churn Predictions (CSV)",
                data=csv_data,
                file_name="customer_churn_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

            # ----------------------------------
            # 9. BUSINESS RECOMMENDATIONS
            # ----------------------------------

            st.divider()

            st.subheader("Business Recommendations")

            st.markdown("""
            **1. High-Risk Customers**

            Prioritise these customers for personalised retention
            campaigns, relevant offers and customer engagement.

            **2. Medium-Risk Customers**

            Monitor their purchasing behaviour and provide
            targeted recommendations to encourage repeat purchases.

            **3. Low-Risk Customers**

            Maintain engagement through loyalty programmes,
            useful product recommendations and good service.

            **4. Customer Segmentation**

            Combine churn risk with customer spending and
            purchase frequency to prioritise retention efforts.

            **5. Monitor Model Performance**

            Evaluate predictions against actual future purchasing
            behaviour before using the model for business decisions.
            """)

            st.caption(
                "Churn Prediction | 180-Day Random Forest Baseline | "
                "Historical test predictions"
            )


# ==========================================
# 10. AI ASSISTANT PAGE
# ==========================================

elif page == "AI Assistant":

    from src.ai_assistant import ask_ai

    st.title("🤖 Customer 360 Smart Assistant")

    st.caption(
        "Your free customer analytics assistant. "
        "Ask questions and discover useful business insights."
    )

    st.divider()

    if filtered_df.empty:

        st.warning("Please select at least one customer segment.")

    else:

        # Chat session initialization

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        if "pending_ai_question" not in st.session_state:
            st.session_state.pending_ai_question = None

        # Customer insight metrics

        st.subheader("📊 Customer Insights")

        total_customers = len(filtered_df)
        total_revenue = filtered_df["Monetary"].sum()
        average_spending = filtered_df["Monetary"].mean()
        average_frequency = filtered_df["Frequency"].mean()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Customers", f"{total_customers:,}")
        col2.metric("Total Revenue", f"R$ {total_revenue:,.2f}")
        col3.metric("Average Spending", f"R$ {average_spending:,.2f}")
        col4.metric("Purchase Frequency", f"{average_frequency:.2f}")

        st.divider()

        # Download business insights

        st.subheader("📥 Download Business Insights")

        business_report = filtered_df.groupby(
            "Segment_Name"
        ).agg(
            Total_Customers=("customer_unique_id", "count"),
            Average_Recency=("Recency", "mean"),
            Average_Frequency=("Frequency", "mean"),
            Average_Spending=("Monetary", "mean"),
            Total_Revenue=("Monetary", "sum")
        ).reset_index()

        business_report = business_report.round(2)

        report_csv = business_report.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Business Insights (CSV)",
            data=report_csv,
            file_name="customer_360_business_insights.csv",
            mime="text/csv",
            key="download_ai_business_insights"
        )

        st.caption(
            "Download customer segment performance and business metrics."
        )

        st.divider()

        # Suggested questions

        st.subheader("💡 Suggested Questions")

        st.caption(
            "Click a question below to analyse your customer data."
        )

        suggestions = [
            "How many customers are in each segment?",
            "Which segment generates the highest revenue?",
            "What is the average customer spending?",
            "Who are the high-value customers?",
            "Which customers have not purchased recently?",
            "Which customers are at risk of becoming inactive?",
            "What is the repeat customer percentage?",
            "Compare customer segments.",
            "Which segment should we target first?",
            "What strategies can improve customer retention?",
            "Give me a summary of the customer data."
        ]

        for i in range(0, len(suggestions), 2):

            col1, col2 = st.columns(2)

            with col1:

                if st.button(
                    suggestions[i],
                    key=f"ai_suggestion_{i}",
                    use_container_width=True
                ):

                    st.session_state.pending_ai_question = suggestions[i]
                    st.rerun()

            if i + 1 < len(suggestions):

                with col2:

                    if st.button(
                        suggestions[i + 1],
                        key=f"ai_suggestion_{i + 1}",
                        use_container_width=True
                    ):

                        st.session_state.pending_ai_question = suggestions[i + 1]
                        st.rerun()

        st.divider()

        # Chat history

        col_title, col_clear = st.columns([4, 1])

        with col_title:
            st.subheader("💬 Conversation")

        with col_clear:

            if st.button(
                "🗑️ Clear Chat",
                key="clear_ai_chat_button",
                use_container_width=True
            ):

                st.session_state.chat_history = []
                st.session_state.pending_ai_question = None
                st.rerun()

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # User question input

        typed_question = st.chat_input(
            "Ask something about your customer data...",
            key="customer_360_ai_chat_input"
        )

        suggested_question = st.session_state.pending_ai_question
        st.session_state.pending_ai_question = None

        question = suggested_question or typed_question

        # Generate business insight

        if question:

            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner("🔍 Analysing your customer data..."):

                    try:

                        answer = ask_ai(
                            question=question,
                            customer_data=filtered_df,
                            churn_data=churn_df
                        )

                        st.markdown(answer)

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer
                        })

                    except Exception as error:

                        error_message = (
                            f"Unable to analyse customer data: {error}"
                        )

                        st.error(error_message)

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": error_message
                        })

        st.divider()

        st.caption(
            "Customer 360 Smart Assistant | "
            "Powered by Python, Pandas and Streamlit"
        )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "Customer 360 Analytics Platform | "
    "Python | Pandas | Scikit-learn | Streamlit | Plotly"
)
