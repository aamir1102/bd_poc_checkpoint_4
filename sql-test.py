# pip install langchain-groq langchain-community pymysql

import os
from langchain_community.utilities import SQLDatabase
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
# --------------------------------------------------------------
# 1. Configuration & Initializations
# --------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

import urllib.parse

# Initialize Llama 3.3 70B on Groq
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.0,  # Lower temperature to ensure SQL accuracy
    groq_api_key=GROQ_API_KEY
)

# password="invoker@0786"
# encoded_password = urllib.parse.quote_plus(password)
# Connect to MySQL Database
# Format: mysql+pymysql://<user>:<password>@<host>:<port>/<database_name>
db_uri = "mysql+pymysql://root:invoker%400786@localhost:3306/bd_poc"
db = SQLDatabase.from_uri(db_uri)

def get_schema(_):
    """Retrieves schema information for tables in the database."""
    return db.get_table_info()

def run_query(query: str):
    """Executes SQL query against the database and returns raw results."""
    # Clean output in case model outputs markdown fence block inside string
    clean_query = query.strip().replace("```sql", "").replace("```", "").strip()
    return db.run(clean_query)

# --------------------------------------------------------------
# 2. SQL Generation Chain
# --------------------------------------------------------------
sql_prompt_template = """You are an expert MySQL database administrator and SQL developer.
Given an input question, create a syntactically correct MySQL query to run.

Database Schema:
{schema}

Instructions:
1. Return ONLY the raw SQL query. Do not wrap it in markdown code blocks like ```sql ... ```.
2. Do not include any explanations or intro text.
3. Pay attention to column types and use SQL aggregate functions (SUM, AVG, COUNT, MIN, MAX) when needed.

Question: {question}
SQL Query:"""

sql_prompt = ChatPromptTemplate.from_template(sql_prompt_template)

sql_chain = (
    RunnablePassthrough.assign(schema=get_schema)
    | sql_prompt
    | llm
    | StrOutputParser()
)

# --------------------------------------------------------------
# 3. Final Answer Synthesis Chain
# --------------------------------------------------------------
response_prompt_template = """You are a data analyst assistant. 
Given the user's original question, the generated SQL query, and the database response, write a natural language answer.

User Question: {question}
SQL Query Executed: {query}
SQL Result: {result}

Answer:"""

response_prompt = ChatPromptTemplate.from_template(response_prompt_template)

# Full End-to-End Pipeline
full_agent_chain = (
    RunnablePassthrough.assign(query=sql_chain)
    .assign(result=lambda x: run_query(x["query"]))
    | response_prompt
    | llm
    | StrOutputParser()
)

# --------------------------------------------------------------
# 4. Agent Execution Routine
# --------------------------------------------------------------
def ask_agent(user_question: str):
    print(f"\n--- Question: {user_question} ---")
    
    # 1. Generate SQL
    sql_query = sql_chain.invoke({"question": user_question}).strip()
    print(f"Generated SQL: {sql_query}")
    
    # 2. Get Final Response
    final_response = full_agent_chain.invoke({"question": user_question})
    print(f"\nFinal Response:\n{final_response}")
    return final_response


# --------------------------------------------------------------
# 5. Example Run
# --------------------------------------------------------------
if __name__ == "__main__":
    # Test Question 1: Aggregations & Group By
    ask_agent("What is the total revenue and average salary for each department?")
    
    # Test Question 2: Filtering + Max
    ask_agent("Which top 3 employees in the Enterprise department closed the most deals?")