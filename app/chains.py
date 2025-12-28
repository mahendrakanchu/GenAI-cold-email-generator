import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException
from dotenv import load_dotenv

load_dotenv()


class Chain:
    def __init__(self):
        self.llm = ChatGroq(
            temperature=0,
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="llama3-70b-8192",
            max_tokens=1024
        )

    def extract_jobs(self, cleaned_text):
        prompt_extract = PromptTemplate.from_template(
            """
            ### SCRAPED TEXT FROM WEBSITE:
            {page_data}

            ### INSTRUCTION:
            The scraped text is from a careers page.
            Extract all job postings and return them as a JSON ARRAY.
            Each object MUST contain exactly these keys:
            - role
            - experience
            - skills (array of strings)
            - description

            Return ONLY valid JSON. No preamble.
            """
        )

        chain_extract = prompt_extract | self.llm
        res = chain_extract.invoke({"page_data": cleaned_text})

        try:
            json_parser = JsonOutputParser()
            res = json_parser.parse(res.content)
        except OutputParserException:
            raise OutputParserException(
                "LLM output could not be parsed as JSON. Reduce input size."
            )

        return res if isinstance(res, list) else [res]

    def write_mail(self, job, links):
        # normalize links
        if isinstance(links, list):
            links = "\n".join(
                link.get("url", "") for link in links if isinstance(link, dict)
            )

        prompt_email = PromptTemplate.from_template(
            """
            ### JOB DESCRIPTION:
            {job_description}

            ### INSTRUCTION:
            You are Mohan, a Business Development Executive at AtliQ.
            AtliQ is an AI & Software Consulting company that helps enterprises
            automate workflows, optimize processes, and scale efficiently.

            Write a professional cold email explaining how AtliQ can fulfill
            the requirements mentioned above.

            Include the most relevant portfolio links:
            {link_list}

            Do not include a preamble.

            ### EMAIL:
            """
        )

        chain_email = prompt_email | self.llm
        res = chain_email.invoke(
            {"job_description": str(job), "link_list": links}
        )

        return res.content
