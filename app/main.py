import streamlit as st
from langchain_community.document_loaders import WebBaseLoader

from chains import Chain
from portfolio import Portfolio
from utils import clean_text


def create_streamlit_app(llm, portfolio):
    st.title("📧 Cold Mail Generator")

    url_input = st.text_input(
        "Enter a Job URL:",
        value="https://jobs.nike.com/job/R-33460"
    )

    submit_button = st.button("Generate Email")

    if submit_button:
        try:
            # 1. Load web page
            loader = WebBaseLoader(url_input)
            page_data = loader.load().pop().page_content

            # 2. Clean text
            cleaned_data = clean_text(page_data)

            # 3. Extract jobs
            jobs = llm.extract_jobs(cleaned_data)

            # 4. Generate emails
            for job in jobs:
                raw_skills = job.get("skills", [])

                # normalize skills to string
                if isinstance(raw_skills, list):
                    skills_text = " ".join(raw_skills)
                else:
                    skills_text = str(raw_skills)

                links = portfolio.query_links(skills_text)
                email = llm.write_mail(job, links)

                st.subheader("Generated Cold Email")
                st.code(email, language="markdown")

        except Exception as e:
            st.error(f"❌ Error while generating email: {e}")


if __name__ == "__main__":
    st.set_page_config(
        layout="wide",
        page_title="Cold Email Generator",
        page_icon="📧"
    )

    chain = Chain()
    portfolio = Portfolio()

    # load portfolio ONCE
    portfolio.load_portfolio()

    create_streamlit_app(chain, portfolio)
