"""
sql_core.py
Text-to-SQL data source. Turns a natural-language question into a MySQL
query, executes it, and hands back (sql, result) - agent_graph.py wraps
that as a Document and folds it into the same retrieved_docs list used by
vector retrieval, so synthesis/verification treat it like any other
source instead of needing a separate answer-writing path.

DB connection is read from env vars - never hardcode credentials in code
that might get committed or pasted somewhere:
  DB_URI                          - full SQLAlchemy URI, overrides the rest
  DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME - built into a
  mysql+pymysql:// URI if DB_URI isn't set

If neither is configured, `db` stays None and sql-route questions fail
with a clear RuntimeError instead of crashing at import time - so the app
still starts up fine for users who only want document/RAG chat.
"""
import os
import urllib.parse
from langchain_community.utilities import SQLDatabase
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv

from rag_core import GROQ_API_KEY, GROQ_CHAT_MODEL

load_dotenv()

DB_URI = os.getenv("DB_URI", "")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "3306")
DB_USER = os.getenv("DB_USER", "")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_NAME = os.getenv("DB_NAME", "")

# How many rows of a SELECT's result to hand to the LLM - keeps a "select * from
# huge_table" from blowing the prompt up; the DB itself still ran the full query.
MAX_RESULT_ROWS = int(os.getenv("SQL_MAX_RESULT_ROWS", "50"))


def _build_uri():
    if DB_URI:
        return DB_URI
    if not (DB_USER and DB_NAME):
        return ""
    pwd = urllib.parse.quote_plus(DB_PASSWORD)
    return f"mysql+pymysql://{DB_USER}:{pwd}@{DB_HOST}:{DB_PORT}/{DB_NAME}"


_uri = _build_uri()
db = None
_DB_INIT_ERROR = ""
if _uri:
    try:
        db = SQLDatabase.from_uri(_uri, sample_rows_in_table_info=2)
    except Exception as e:
        _DB_INIT_ERROR = f"Could not connect to database: {e}"
else:
    _DB_INIT_ERROR = (
        "No database configured - set DB_URI, or DB_HOST/DB_USER/DB_PASSWORD/DB_NAME, in your .env."
    )

# Reuses the same Groq chat model as the rest of the app; temperature 0 since SQL
# generation should be deterministic, not creative.
sql_llm = ChatGroq(model=GROQ_CHAT_MODEL, groq_api_key=GROQ_API_KEY, temperature=0.0)

SQL_PROMPT = ChatPromptTemplate.from_template(
    "You are an expert MySQL database administrator and SQL developer.\n"
    "Given an input question, write a syntactically correct MySQL query that answers it.\n\n"
    "Database Schema:\n{schema}\n\n"
    "Instructions:\n"
    "1. Return ONLY the raw SQL query - no markdown fences, no explanation, no trailing semicolon commentary.\n"
    "2. Use aggregate functions (SUM, AVG, COUNT, MIN, MAX, GROUP BY) where the question calls for them.\n"
    "3. Only ever write a SELECT (or SELECT-only CTE) - never INSERT/UPDATE/DELETE/DROP/ALTER.\n"
    f"4. Unless the question asks for everything, add a LIMIT {MAX_RESULT_ROWS} to avoid huge result sets.\n\n"
    "Question: {question}\nSQL Query:"
)

_sql_chain = SQL_PROMPT | sql_llm


def _clean_sql(text):
    return text.strip().replace("```sql", "").replace("```", "").strip().rstrip(";")


def generate_sql(question: str) -> str:
    """LLM-generate a SQL query for a natural-language question, grounded in the
    live schema (SQLDatabase.get_table_info() also samples a couple of rows per
    table, which helps the model get column names/values right)."""
    if db is None:
        raise RuntimeError(_DB_INIT_ERROR)
    schema = db.get_table_info()
    raw = _sql_chain.invoke({"schema": schema, "question": question}).content
    return _clean_sql(raw)


def run_sql(query: str) -> str:
    """Execute a query. Read-only guardrail: this path is reachable from chat, so
    only SELECT/WITH is allowed regardless of what the LLM produced."""
    if db is None:
        raise RuntimeError(_DB_INIT_ERROR)
    if not query.strip().lower().startswith(("select", "with")):
        raise ValueError("Refusing to run a non-SELECT query from the chat agent.")
    return db.run(query)


def query_database(question: str):
    """Generate + execute SQL for a natural-language question.
    Returns (sql, result). Raises on failure - the caller (agent_graph.sql_node)
    turns that into a graceful note for the user instead of crashing the turn."""
    sql = generate_sql(question)
    result = run_sql(sql)
    return sql, result


if __name__ == "__main__":
    for q in [
        "What is the total revenue and average salary for each department?",
        "Which top 3 employees in the Enterprise department closed the most deals?",
    ]:
        print(f"\n--- {q} ---")
        try:
            sql, result = query_database(q)
            print("SQL:", sql)
            print("Result:", result)
        except Exception as e:
            print("Error:", e)