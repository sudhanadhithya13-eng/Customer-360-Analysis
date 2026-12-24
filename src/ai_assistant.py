
import pandas as pd


def ask_ai(question, customer_data, api_key=None, chat_history=None, churn_data=None):
    """
    Free Customer 360 Smart Assistant.

    Provides:
    - Customer segmentation analysis
    - Revenue and spending insights
    - High-value customer identification
    - Inactivity and retention analysis
    - Machine-learning churn prediction insights

    Uses Python and Pandas. No paid API required.
    """

    # --------------------------------------------------
    # 1. VALIDATE CUSTOMER DATA
    # --------------------------------------------------

    if customer_data is None or customer_data.empty:
        return "No customer data available. Please select a customer segment."

    question = str(question).lower().strip()

    total_customers = len(customer_data)
    total_revenue = customer_data["Monetary"].sum()
    average_spending = customer_data["Monetary"].mean()
    average_frequency = customer_data["Frequency"].mean()

    # --------------------------------------------------
    # 2. PREPARE CHURN PREDICTION DATA
    # --------------------------------------------------

    churn_analysis_data = pd.DataFrame()

    if (
        churn_data is not None
        and not churn_data.empty
        and "customer_unique_id" in churn_data.columns
        and "Churn_Probability" in churn_data.columns
    ):

        churn_analysis_data = churn_data.copy()

        # Convert snapshot date
        if "Snapshot_Date" in churn_analysis_data.columns:

            churn_analysis_data["Snapshot_Date"] = pd.to_datetime(
                churn_analysis_data["Snapshot_Date"],
                errors="coerce"
            )

            churn_analysis_data = churn_analysis_data.dropna(
                subset=["Snapshot_Date"]
            )

            if not churn_analysis_data.empty:

                latest_date = churn_analysis_data[
                    "Snapshot_Date"
                ].max()

                churn_analysis_data = churn_analysis_data[
                    churn_analysis_data["Snapshot_Date"] == latest_date
                ].copy()

        # Keep customers in the selected dataset
        churn_analysis_data = churn_analysis_data[
            churn_analysis_data["customer_unique_id"].isin(
                customer_data["customer_unique_id"]
            )
        ].copy()

        # Convert churn probability
        churn_analysis_data["Churn_Probability"] = pd.to_numeric(
            churn_analysis_data["Churn_Probability"],
            errors="coerce"
        )

        churn_analysis_data = churn_analysis_data.dropna(
            subset=["Churn_Probability"]
        )

        churn_analysis_data = churn_analysis_data[
            churn_analysis_data["Churn_Probability"].between(0, 1)
        ]

        # Assign risk categories
        churn_analysis_data["Risk_Category"] = pd.cut(
            churn_analysis_data["Churn_Probability"],
            bins=[-0.001, 0.40, 0.70, 1.001],
            labels=["Low", "Medium", "High"]
        )

        # Merge customer segment and spending information
        customer_details = customer_data[
            ["customer_unique_id", "Segment_Name", "Monetary"]
        ].drop_duplicates("customer_unique_id")

        churn_analysis_data = churn_analysis_data.merge(
            customer_details,
            on="customer_unique_id",
            how="inner"
        )

    # --------------------------------------------------
    # 3. HIGH-VALUE CUSTOMERS AT HIGH CHURN RISK
    # --------------------------------------------------

    if any(phrase in question for phrase in [
        "high-value at risk",
        "high value at risk",
        "high-value customers at risk",
        "high value customers at risk",
        "valuable customers at risk",
        "high value customers with churn",
        "high spending customers at risk"
    ]):

        if churn_analysis_data.empty:
            return "Churn prediction data is not available."

        high_value_threshold = customer_data["Monetary"].quantile(0.90)

        high_value_risk = churn_analysis_data[
            (churn_analysis_data["Monetary"] >= high_value_threshold) &
            (churn_analysis_data["Risk_Category"] == "High")
        ].sort_values(
            "Churn_Probability",
            ascending=False
        )

        answer = (
            "**High-Value Customers at High Churn Risk**\n\n"
            f"- Customers identified: **{len(high_value_risk):,}**\n"
            f"- High-value spending threshold: "
            f"**R${high_value_threshold:,.2f}**\n\n"
        )

        if not high_value_risk.empty:

            answer += "**Top 10 Customers:**\n\n"

            for _, customer in high_value_risk.head(10).iterrows():

                answer += (
                    f"- `{customer['customer_unique_id']}` — "
                    f"R${customer['Monetary']:,.2f}, "
                    f"churn risk **{customer['Churn_Probability']:.2%}**\n"
                )

        else:

            answer += "No high-value customers with high predicted risk were found.\n"

        answer += (
            "\n**Recommended action:** Prioritise personal calls, "
            "exclusive offers and loyalty rewards.\n\n"
            "*These are historical model predictions, not live predictions.*"
        )

        return answer

    # --------------------------------------------------
    # 4. TOP 20 CUSTOMERS BY CHURN PROBABILITY
    # --------------------------------------------------

    elif any(phrase in question for phrase in [
        "top 20",
        "highest churn probability",
        "most likely to churn",
        "top risky customers",
        "top high risk customers",
        "customers most likely to leave"
    ]):

        if churn_analysis_data.empty:
            return "Churn prediction data is not available."

        top_customers = churn_analysis_data.sort_values(
            "Churn_Probability",
            ascending=False
        ).head(20)

        answer = "**Top 20 Customers by Churn Probability**\n\n"

        for _, customer in top_customers.iterrows():

            answer += (
                f"- `{customer['customer_unique_id']}` — "
                f"**{customer['Churn_Probability']:.2%}** risk\n"
            )

        answer += (
            "\n*Historical model predictions. "
            "These scores are not live predictions.*"
        )

        return answer

    # --------------------------------------------------
    # 5. CHURN RISK BY CUSTOMER SEGMENT
    # --------------------------------------------------

    elif any(phrase in question for phrase in [
        "churn risk by segment",
        "segment churn risk",
        "which segment has highest churn risk",
        "which segment has the highest churn risk",
        "which segment has the highest risk",
        "highest churn risk segment",
        "highest risk segment",
        "risk in each segment",
        "compare segment churn risk"
    ]):

        if churn_analysis_data.empty:
            return "Churn prediction data is not available."

        comparison = churn_analysis_data.groupby(
            "Segment_Name",
            observed=False
        ).agg(
            Customers=("customer_unique_id", "count"),
            Average_Churn_Risk=("Churn_Probability", "mean")
        ).sort_values(
            "Average_Churn_Risk",
            ascending=False
        )

        answer = "**Churn Risk by Customer Segment**\n\n"

        for segment, row in comparison.iterrows():

            answer += (
                f"- **{segment}:** "
                f"{int(row['Customers']):,} customers, "
                f"average risk **{row['Average_Churn_Risk']:.2%}**\n"
            )

        if not comparison.empty:

            highest_segment = comparison.index[0]
            highest_risk = comparison.iloc[0]["Average_Churn_Risk"]

            answer += (
                f"\n**Highest average churn risk:** "
                f"{highest_segment} ({highest_risk:.2%})"
            )

        answer += (
            "\n\n*Based on the latest available historical prediction snapshot.*"
        )

        return answer

    # --------------------------------------------------
    # 6. MACHINE LEARNING CHURN RISK DISTRIBUTION
    # --------------------------------------------------

    elif any(phrase in question for phrase in [
        "churn distribution",
        "churn risk distribution",
        "how many high risk",
        "how many high-risk",
        "high risk customers",
        "high-risk customers",
        "medium risk customers",
        "low risk customers",
        "churn prediction summary",
        "machine learning churn",
        "predicted churn"
    ]):

        if churn_analysis_data.empty:
            return "Churn prediction data is not available."

        counts = churn_analysis_data["Risk_Category"].value_counts()

        total = len(churn_analysis_data)

        answer = (
            "**Machine Learning Churn Risk Analysis**\n\n"
            f"- Customers analysed: **{total:,}**\n\n"
        )

        for category in ["High", "Medium", "Low"]:

            count = int(counts.get(category, 0))
            percentage = count / total * 100

            answer += (
                f"- **{category} Risk:** {count:,} customers "
                f"({percentage:.2f}%)\n"
            )

        answer += (
            "\n**Risk categories:**\n"
            "- High: 70% or above\n"
            "- Medium: 40% to below 70%\n"
            "- Low: below 40%\n\n"
            "*These are historical model predictions, not live predictions.*"
        )

        return answer

    # --------------------------------------------------
    # 7. CUSTOMERS AT RISK OF BECOMING INACTIVE
    # --------------------------------------------------

    elif any(phrase in question for phrase in [
        "at risk of becoming inactive",
        "risk of becoming inactive",
        "become inactive",
        "potentially inactive",
        "likely to become inactive",
        "at risk"
    ]):

        at_risk = customer_data[
            (customer_data["Recency"] >= 90) &
            (customer_data["Recency"] < 180)
        ]

        percentage = len(at_risk) / total_customers * 100

        return (
            "**Customer Inactivity Risk Analysis**\n\n"
            "Business rule: last purchase was 90–179 days ago.\n\n"
            f"- Customers at risk: **{len(at_risk):,}**\n"
            f"- Percentage: **{percentage:.2f}%**\n\n"
            "**Suggested action:** Contact these customers with "
            "personalised offers before they become inactive.\n\n"
            "*This is a rule-based indicator, not a machine-learning "
            "churn prediction.*"
        )

    # --------------------------------------------------
    # 8. INACTIVE CUSTOMERS
    # --------------------------------------------------

    elif any(phrase in question for phrase in [
        "not purchased recently",
        "inactive customers",
        "inactive customer",
        "inactive",
        "long time",
        "not buying",
        "not purchased",
        "stopped purchasing"
    ]):

        inactive = customer_data[
            customer_data["Recency"] >= 180
        ].sort_values(
            "Recency",
            ascending=False
        )

        percentage = len(inactive) / total_customers * 100

        return (
            "**Inactive Customer Analysis**\n\n"
            "Business rule: no purchase in the last 180 days.\n\n"
            f"- Inactive customers: **{len(inactive):,}**\n"
            f"- Percentage: **{percentage:.2f}%**\n\n"
            "**Suggested action:** Send re-engagement emails, "
            "personalised offers and product recommendations."
        )

    # --------------------------------------------------
    # 9. CUSTOMER COUNT BY SEGMENT
    # --------------------------------------------------

    elif any(word in question for word in [
        "how many",
        "count",
        "number",
        "customers in each segment"
    ]):

        counts = customer_data.groupby("Segment_Name").size()

        answer = "**Customer Count in Each Segment**\n\n"

        for segment, count in counts.items():

            percentage = count / total_customers * 100

            answer += (
                f"- **{segment}:** {count:,} customers "
                f"({percentage:.2f}%)\n"
            )

        answer += f"\n**Total customers:** {total_customers:,}"

        return answer

    # --------------------------------------------------
    # 10. REVENUE BY SEGMENT
    # --------------------------------------------------

    elif any(word in question for word in [
        "highest revenue",
        "most revenue",
        "revenue by segment",
        "revenue generated",
        "revenue"
    ]):

        revenue = customer_data.groupby(
            "Segment_Name"
        )["Monetary"].sum().sort_values(
            ascending=False
        )

        answer = "**Revenue Generated by Each Segment**\n\n"

        for segment, amount in revenue.items():

            answer += f"- **{segment}:** R${amount:,.2f}\n"

        answer += (
            f"\n**Highest revenue segment:** {revenue.index[0]} "
            f"(R${revenue.iloc[0]:,.2f})"
        )

        return answer

    # --------------------------------------------------
    # 11. AVERAGE CUSTOMER SPENDING
    # --------------------------------------------------

    elif any(word in question for word in [
        "average spending",
        "average spend",
        "average purchase",
        "average customer value",
        "average"
    ]):

        return (
            "**Average Customer Spending**\n\n"
            f"- Average spending: **R${average_spending:,.2f}**\n"
            f"- Total revenue: **R${total_revenue:,.2f}**\n"
            f"- Customers analysed: **{total_customers:,}**\n"
            f"- Average purchase frequency: **{average_frequency:.2f}**"
        )

    # --------------------------------------------------
    # 12. HIGH-VALUE CUSTOMERS
    # --------------------------------------------------

    elif any(word in question for word in [
        "high-value",
        "high value",
        "valuable customers",
        "top customers",
        "best customers",
        "top spending",
        "highest spending"
    ]):

        threshold = customer_data["Monetary"].quantile(0.90)

        high_value = customer_data[
            customer_data["Monetary"] >= threshold
        ].sort_values(
            "Monetary",
            ascending=False
        )

        answer = (
            "**High-Value Customer Analysis**\n\n"
            f"- Top 10% spending threshold: **R${threshold:,.2f}**\n"
            f"- High-value customers found: **{len(high_value):,}**\n\n"
            "**Top 10 Customers:**\n\n"
        )

        for _, customer in high_value.head(10).iterrows():

            answer += (
                f"- Customer `{customer['customer_unique_id']}`: "
                f"R${customer['Monetary']:,.2f}\n"
            )

        return answer

    # --------------------------------------------------
    # 13. REPEAT CUSTOMER PERCENTAGE
    # --------------------------------------------------

    elif any(word in question for word in [
        "repeat customer",
        "repeat buyer",
        "repeat purchase percentage",
        "repeat customer percentage"
    ]):

        repeat = customer_data[
            customer_data["Frequency"] > 1
        ]

        percentage = len(repeat) / total_customers * 100

        return (
            "**Repeat Customer Analysis**\n\n"
            f"- Repeat customers: **{len(repeat):,}**\n"
            f"- One-time customers: "
            f"**{total_customers - len(repeat):,}**\n"
            f"- Repeat customer percentage: **{percentage:.2f}%**"
        )

    # --------------------------------------------------
    # 14. CUSTOMER SEGMENT COMPARISON
    # --------------------------------------------------

    elif any(word in question for word in [
        "compare segments",
        "segment comparison",
        "compare customer segments"
    ]):

        comparison = customer_data.groupby("Segment_Name").agg(
            Customers=("customer_unique_id", "count"),
            Average_Spending=("Monetary", "mean"),
            Average_Frequency=("Frequency", "mean"),
            Average_Recency=("Recency", "mean")
        )

        return (
            "**Customer Segment Comparison**\n\n"
            + comparison.round(2).to_string()
        )

    # --------------------------------------------------
    # 15. RECOMMENDED CUSTOMER SEGMENT TO TARGET
    # --------------------------------------------------

    elif any(word in question for word in [
        "which segment to target",
        "target first",
        "best segment to target",
        "target segment"
    ]):

        comparison = customer_data.groupby("Segment_Name").agg(
            Customers=("customer_unique_id", "count"),
            Average_Spending=("Monetary", "mean"),
            Average_Frequency=("Frequency", "mean")
        )

        comparison = comparison.sort_values(
            "Average_Spending",
            ascending=False
        )

        segment = comparison.index[0]
        target = comparison.iloc[0]

        return (
            "**Recommended Customer Segment**\n\n"
            f"Suggested segment: **{segment}**\n\n"
            f"- Customers: **{int(target['Customers']):,}**\n"
            f"- Average spending: "
            f"**R${target['Average_Spending']:,.2f}**\n"
            f"- Average frequency: "
            f"**{target['Average_Frequency']:.2f}**\n\n"
            "**Strategy:** Focus on loyalty rewards and personalised "
            "offers to encourage further purchases.\n\n"
            "*This recommendation prioritises average spending. "
            "Campaign costs and business goals should also be considered.*"
        )

    # --------------------------------------------------
    # 16. CUSTOMER RETENTION STRATEGIES
    # --------------------------------------------------

    elif any(word in question for word in [
        "retention",
        "retain",
        "strategy",
        "strategies",
        "improve customers",
        "business strategy",
        "recommendation"
    ]):

        segment_counts = customer_data.groupby("Segment_Name").size()

        largest_segment = segment_counts.idxmax()

        largest_percentage = (
            segment_counts.max() / total_customers * 100
        )

        return (
            "**Customer Retention Strategies**\n\n"
            f"Your largest segment is **{largest_segment}**, "
            f"representing **{largest_percentage:.2f}%** of customers.\n\n"
            "1. **Repeat Purchase Campaigns:** Offer targeted discounts.\n\n"
            "2. **Loyalty Programmes:** Reward regular customers.\n\n"
            "3. **Personalised Recommendations:** Suggest relevant products.\n\n"
            "4. **Re-engagement Campaigns:** Contact inactive customers.\n\n"
            "5. **High-Value Customer Care:** Provide exclusive offers.\n\n"
            "**Business goal:** Convert one-time customers into repeat "
            "customers and increase customer lifetime value."
        )

    # --------------------------------------------------
    # 17. GENERAL BUSINESS SUMMARY
    # --------------------------------------------------

    elif any(word in question for word in [
        "summary",
        "overview",
        "overall",
        "business insights"
    ]):

        return (
            "**Customer 360 Business Summary**\n\n"
            f"- Total customers: **{total_customers:,}**\n"
            f"- Total revenue: **R${total_revenue:,.2f}**\n"
            f"- Average spending: **R${average_spending:,.2f}**\n"
            f"- Average purchase frequency: **{average_frequency:.2f}**"
        )

    # --------------------------------------------------
    # 18. DEFAULT HELP MESSAGE
    # --------------------------------------------------

    else:

        return (
            "I can analyse your Customer 360 dataset!\n\n"

            "**Customer Analysis Questions:**\n\n"
            "- How many customers are in each segment?\n"
            "- Which segment generates the highest revenue?\n"
            "- What is the average customer spending?\n"
            "- Who are the high-value customers?\n"
            "- Which customers have not purchased recently?\n"
            "- Which customers are at risk of becoming inactive?\n"
            "- What is the repeat customer percentage?\n"
            "- Compare customer segments.\n"
            "- Which segment should we target first?\n"
            "- What strategies can improve customer retention?\n"
            "- Give me an overall business summary.\n\n"

            "**Machine Learning Churn Questions:**\n\n"
            "- Show churn risk distribution.\n"
            "- How many high-risk customers are there?\n"
            "- Show the top 20 customers by churn probability.\n"
            "- Which segment has the highest churn risk?\n"
            "- Show high-value customers at risk.\n"
        )
