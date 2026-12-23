import pandas as pd
import pymupdf
import streamlit as st
import pandas as pd

from agent_graph import run_finance_agent
from ai_finance_agent import ask_finance_agent
from finance_qa import answer_finance_question
from expense_analyzer import (get_category_expenses, get_last_month_expenses, get_monthly_expenses)
from pii_masking import mask_sensitive_data
st.set_page_config(
    page_title="Personal Finance AI Agent",
    page_icon="💰",
    layout="wide",
)

st.title("💰 Personal Finance AI Agent")
st.write(
    "Your personal AI assistant for analyzing "
    "expenses, credit card bills, and insurance documents."
)

st.divider()

# Sidebar
with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Select Page",
        ["Dashboard", "Upload Documents", "AI Assistant"],
    )

# Dashboard
if page == "Dashboard":
    st.header("Financial Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Monthly Expenses", "₹0")

    with col2:
        st.metric("Credit Card Outstanding", "₹0")

    with col3:
        st.metric("Insurance Premium", "₹0")

    st.info("Upload your financial documents to begin analysis.")
    # Expense Analytics
    st.divider()
    st.subheader("Expense Analytics")

    if "expense_df" in st.session_state:
        df = st.session_state["expense_df"]

        try:
            last_month_total = get_last_month_expenses(df)
            st.metric("Last Month Expenses", f"₹{last_month_total:,.2f}")

            monthly_expenses = get_monthly_expenses(df)
            st.subheader("Monthly Expense Trend")
            st.line_chart(monthly_expenses.set_index("Month")["Amount"])

            category_expenses = get_category_expenses(df)
            st.subheader("Category-wise Expenses")
            st.bar_chart(category_expenses.set_index("Category")["Amount"])

        except ValueError as error:
            st.error(str(error))
    else:
        st.info("Upload an expense file to view analytics.")


# Document Upload
elif page == "Upload Documents":
    st.header("Upload Financial Documents")

    document_type = st.selectbox(
        "Select Document Type",
        [
            "Expense Sheet",
            "Credit Card Statement",
            "Insurance Document",
            "Bank Statement",
        ],
    )

    uploaded_file = st.file_uploader(
        "Upload PDF, Excel, or CSV",
        type=["pdf", "xlsx", "csv"],
    )

    if uploaded_file is not None:
        st.success(f"{uploaded_file.name} uploaded successfully!")
        st.write("Document Type:", document_type)

        try:
            file_name = uploaded_file.name.lower()

            if file_name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
                st.session_state["expense_df"] = df
                st.subheader("Document Preview")
                masked_df = df.astype(str).map(mask_sensitive_data)
                st.dataframe(masked_df.head(10))

            elif file_name.endswith(".xlsx"):
                df = pd.read_excel(uploaded_file)
                st.write("excel columns", df.columns.tolist())
                st.session_state["expense_df"] = df
                st.subheader("Document Preview")
                masked_df = df.astype(str).map(mask_sensitive_data)
                st.dataframe(masked_df.head(10))

            elif file_name.endswith(".pdf"):
                pdf_bytes = uploaded_file.getvalue()
                document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
                text = "\n".join(page.get_text() for page in document)
                document.close()

                st.subheader("Extracted PDF Text")
                st.text_area("Document Content", mask_sensitive_data(text)[:5000], height=300)

        except Exception as e:
            st.error(f"Unable to process this document. Please check its format. ({e})")

# AI Assistant
elif page == "AI Assistant":
    st.header("Personal Finance Assistant")

    st.write("Ask questions about your uploaded expense data.")

    question = st.text_input(
        "Ask your question",
        placeholder="What were my expenses last month?",
    )

    if st.button("Ask"):
        if not question.strip():
            st.warning("Please enter a question.")
        elif "expense_df" not in st.session_state:
            st.warning("Please upload an expense Excel file first.")
        else:
            try:
                answer = run_finance_agent(
                    question,
                    st.session_state["expense_df"],
                )
                st.success(answer)
            except ValueError as error:
                st.error(str(error))
