import pandas as pd
import pymupdf
import streamlit as st

from agent_graph import run_finance_agent
from expense_analyzer import (
    get_category_expenses,
    get_last_month_expenses,
    get_monthly_expenses,
)
from insurance_rag import (
    ask_insurance_question,
    collection,
    index_insurance_document,
)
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
        if "expense_df" in st.session_state:
            try:
                last_month_val = get_last_month_expenses(st.session_state["expense_df"])
                st.metric("Last Month Expenses", f"₹{last_month_val:,.2f}")
            except ValueError:
                st.metric("Last Month Expenses", "₹0")
        else:
            st.metric("Last Month Expenses", "₹0")

    with col2:
        st.metric("Credit Card Outstanding", "₹0")

    with col3:
        st.metric("Indexed Insurance Chunks", f"{collection.count()}")

    st.divider()
    st.subheader("Expense Analytics")

    if "expense_df" in st.session_state:
        df = st.session_state["expense_df"]

        try:
            monthly_expenses = get_monthly_expenses(df)
            st.subheader("Monthly Expense Trend")
            st.line_chart(monthly_expenses.set_index("Month")["Amount"])

            category_expenses = get_category_expenses(df)
            st.subheader("Category-wise Expenses")
            st.bar_chart(category_expenses.set_index("Category")["Amount"])

        except ValueError as error:
            st.error(str(error))
    else:
        st.info("Upload an expense file in 'Upload Documents' to view analytics.")


# Document Upload
elif page == "Upload Documents":
    st.header("Upload Financial Documents")

    document_type = st.selectbox(
        "Select Document Type",
        [
            "Expense Sheet",
            "Insurance Document",
            "Credit Card Statement",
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
                st.session_state["expense_df"] = df
                st.subheader("Document Preview")
                masked_df = df.astype(str).map(mask_sensitive_data)
                st.dataframe(masked_df.head(10))

            elif file_name.endswith(".pdf"):
                pdf_bytes = uploaded_file.getvalue()

                if document_type == "Insurance Document":
                    if st.button("Process & Index Insurance Document"):
                        with st.spinner("Extracting tables and indexing policy into ChromaDB..."):
                            chunks = index_insurance_document(pdf_bytes)
                        st.success(f"Document processed and indexed {chunks} chunks into ChromaDB.")
                else:
                    document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
                    text = "\n".join(page.get_text() for page in document)
                    document.close()

                    st.subheader("Extracted PDF Text")
                    st.text_area(
                        "Document Content",
                        mask_sensitive_data(text)[:5000],
                        height=300,
                    )

        except Exception as e:
            st.error(f"Unable to process this document. Please check its format. ({e})")


# Unified AI Assistant (Expenses + Insurance via LangGraph)
elif page == "AI Assistant":
    st.header("Unified Personal Finance & Insurance Assistant")
    st.write(
        "Ask questions about your **expenses** (Pandas) or your **insurance policy** "
        "(ChromaDB + Ollama) from one interface."
    )

    # Status indicators for loaded sources
    col1, col2 = st.columns(2)
    with col1:
        if "expense_df" in st.session_state:
            st.info(f"Expense Sheet Ready ({len(st.session_state['expense_df'])} rows)")
        else:
            st.warning("No Expense Sheet uploaded yet")
    with col2:
        indexed_chunks = collection.count()
        if indexed_chunks > 0:
            st.info(f"Insurance Policy Ready ({indexed_chunks} chunks indexed)")
        else:
            st.warning("No Insurance PDF indexed yet")

    question = st.text_input(
        "Ask your question",
        placeholder="e.g., What were my expenses last month? OR What is the total family floater sum insured?",
    )

    if st.button("Ask"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                with st.spinner("Classifying intent and routing via LangGraph..."):
                    df = st.session_state.get("expense_df")
                    result = run_finance_agent(question, df=df)

                st.caption(
                    f"Detected Intent: `{result['intent']}` | "
                    f"Routed Tool: **{result['route_used']}**"
                )
                st.success(result["answer"])
            except Exception as error:
                st.error(f"Error processing question: {error}")
