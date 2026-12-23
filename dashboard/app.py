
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
            f"Missing required columns: {missing_columns}"
        )

    return data

try:
    df = load_data()

except FileNotFoundError:
    st.error(
        "Customer dataset not found. "
        "Please check data/processed/customer_segments.csv"
    )
    st.stop()

except Exception as error:
    st.error(f"Unable to load customer data: {error}")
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

        # Customer distribution chart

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

        # RFM performance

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

        # Segment summary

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

        # Scatter plot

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

        # Spending distribution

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
            "for easier comparison. Original customer records "
            "and spending values are not deleted or changed."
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

        # Key metrics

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

        # Segment distribution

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

        # Business recommendations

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
# 9. AI ASSISTANT PAGE
# ==========================================

elif page == "AI Assistant":

    from src.ai_assistant import ask_ai

    st.title("🤖 Customer 360 Smart Assistant")

    st.caption(
        "Ask questions and receive free, data-driven business insights "
        "using Python and Pandas."
    )

    st.divider()

    if filtered_df.empty:
        st.warning("Please select at least one customer segment.")

    else:
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        if st.button("Clear Chat", key="clear_ai_chat_button"):
            st.session_state.chat_history = []
            st.rerun()

        st.markdown("**You can ask questions like:**")
        st.markdown(
            "- How many customers are in each segment?\n"
            "- Which segment generates the highest revenue?\n"
            "- What is the average customer spending?\n"
            "- Who are the high-value customers?\n"
            "- What strategies can improve customer retention?\n"
            "- Give me an overall business summary."
        )

        st.divider()

        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input(
            "Ask about your customer data...",
            key="customer_360_ai_chat_input"
        )

        if question:
            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Analysing your customer data..."):
                    try:
                        answer = ask_ai(question, filtered_df)
                        st.markdown(answer)

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer
                        })

                    except Exception as error:
                        st.error(f"Unable to analyse customer data: {error}")

# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "Customer 360 Analytics Platform | "
    "Python | Pandas | Scikit-learn | Streamlit | Plotly"
)
