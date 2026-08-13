"""
agent_graph.py
Multi-agent retrieval pipeline built with LangGraph, running on Groq.
Supports query decomposition and multi-node routing for compound questions.
"""
import os
import logging
from typing import Optional, List, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

from rag_core import search, ocr_image, describe_image, GROQ_CHAT_MODEL, GROQ_API_KEY
from sql_core import query_database

logger = logging.getLogger("AgentGraph")


# ================================================================
# Centralized LLM Configuration
# ----------------------------------------------------------------
# This is the ONLY place in the whole pipeline that should reference
# a specific provider/model (ChatGroq / ChatGoogleGenerativeAI / etc).
# Every LLM instance used anywhere in the graph - the router, the
# standalone-query rewriter, OCR captioning, synthesis, and citation
# verification - is created via _make_llm() below.
#
# To switch models or providers app-wide, change ONLY the body of
# this function. Nothing else in the file needs to change.
# ================================================================
def _make_llm(temperature: float = 0.0):
    # return ChatGroq(model=GROQ_CHAT_MODEL, groq_api_key=GROQ_API_KEY, temperature=temperature)
    # To switch providers/models later, just swap the return line above, e.g.:
    return ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", temperature=temperature)


# General-purpose helper LLM: used for standalone-query rewriting
# (_standalone_query), OCR fallback captioning, and image-chunk
# interpretation inside ocr_node.
llm = _make_llm(temperature=0.2)

# Dedicated zero-temperature LLM for final answer synthesis - keeping this
# separate (and cold) minimizes the chance of the model drifting from the
# provided context when producing the answer the user actually sees.
synthesis_llm = _make_llm(temperature=0.0)

I_DONT_KNOW = (
    "I don't have enough grounded information in the provided context to answer that. "
    "I won't guess - please rephrase the question, or upload/ingest documents that cover this topic."
)


# ---------------------------------------------------------------- State ---
class AgentState(MessagesState, total=False):
    routes: List[str]                  # E.g. ["sql", "retrieval"]
    sql_query: str                     # Extracted SQL-specific sub-query
    retrieval_query: str               # Extracted Document retrieval sub-query
    ocr_query: str                     # Extracted Image/OCR sub-query
    standalone_query: str              # Complete rewritten original query
    retrieved_docs: list               # Accumulated context documents from all tools
    ocr_notes: str
    answer: str
    sources: list
    image_paths: Optional[List[str]]   # Live chat image attachments (0, 1, or many)
    user_id: Optional[str]


# --------------------------------------------------- Router Structured Schema ---
class RouteDecision(BaseModel):
    routes: List[Literal["retrieval", "sql", "ocr", "chitchat"]] = Field(
        description="List of one or more tools required. E.g., ['sql', 'retrieval'] for multi-part questions."
    )
    sql_query: Optional[str] = Field(
        default="", 
        description="The specific sub-question meant ONLY for the SQL database, if 'sql' route is selected."
    )
    retrieval_query: Optional[str] = Field(
        default="", 
        description="The specific sub-question meant ONLY for document search, if 'retrieval' route is selected."
    )
    ocr_query: Optional[str] = Field(
        default="", 
        description="The specific sub-question meant ONLY for visual/image interpretation, if 'ocr' route is selected."
    )
    reasoning: str = Field(
        description="Brief rationale explaining why these specific routes were chosen."
    )


# Structured routing model (temperature=0.0 for max precision)
router_llm = _make_llm(temperature=0.0).with_structured_output(RouteDecision)


# ----------------------------------------------- Standalone Query Rewriter ---
def _standalone_query(state: AgentState) -> str:
    """Rewrites the latest message into a standalone question by resolving references from prior turns."""
    history = state.get("messages", [])[:-1]
    question = state["messages"][-1].content
    if not history:
        return question

    convo = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in history[-6:]
    )
    prompt = (
        "Rewrite the follow-up question below as a standalone question that makes sense on "
        "its own, resolving pronouns and implicit references (e.g. 'it', 'its', 'that one') "
        "using the conversation. If it's already standalone, return it unchanged.\n"
        "IMPORTANT: if the follow-up is asking about the conversation itself rather than "
        "about document or database content (e.g. 'what was my previous question', 'what did you just say'), "
        "return it EXACTLY unchanged.\n"
        "Return ONLY the (possibly unchanged) question, nothing else.\n\n"
        f"Conversation so far:\n{convo}\n\nFollow-up question: {question}\n\nStandalone question:"
    )
    try:
        rewritten = llm.invoke([HumanMessage(content=prompt)]).content.strip()
        logger.info(f"Standalone Query Rewritten: '{question}' -> '{rewritten}'")
        return rewritten
    except Exception as e:
        logger.error(f"Error resolving standalone query: {e}")
        return question


# ---------------------------------------------------------------- Router ---
def router_node(state: AgentState):
    logger.info("Executing Router Node with Multi-Route & Query Decomposition...")
    standalone_query = _standalone_query(state)
    has_image = bool(state.get("image_paths"))

    db_schema_context = (
        "Structured SQL Database Tables:\n"
        "- employee_sales (employee_id, employee_name, department, region, hire_date, salary, deals_closed, total_revenue)\n"
    )

    prompt = (
        "You are an expert query router and query decomposer. Break down user requests into tool tasks.\n\n"
        f"Available SQL Tables Context:\n{db_schema_context}\n"
        "Tool Selection Guidelines:\n"
        "- 'sql': For metrics, salary, revenue, deal counts, structured data calculation.\n"
        "- 'retrieval': For concepts, terminology (e.g., HNSW, vector search), documentation, unstructured text.\n"
        "- 'ocr': For interpreting charts, uploaded images, or screenshot files.\n"
        "- 'chitchat': Greetings, small talk, or meta questions about conversation history.\n\n"
        "CRITICAL INSTRUCTIONS FOR COMPLEX/COMPOUND QUESTIONS:\n"
        "If the user asks multiple things in one prompt (e.g., 'Which employee has highest salary AND explain HNSW?'), "
        "you MUST select MULTIPLE routes in the `routes` list (e.g., ['sql', 'retrieval']) and split the standalone query "
        "into distinct target sub-queries for `sql_query` and `retrieval_query`.\n\n"
        f"Image(s) attached this turn: {has_image}\n"
        f"User Message: {standalone_query}\n"
    )

    try:
        decision = router_llm.invoke([HumanMessage(content=prompt)])
        routes = decision.routes or ["retrieval"]

        # GUARANTEE: If temporary file path(s) are attached to this turn, force the 'ocr' route!
        if has_image and "ocr" not in routes:
            logger.info("Image attachment(s) detected in state. Guaranteeing 'ocr' route...")
            routes.append("ocr")

        logger.info(f"Router Decision Routes: {routes} | Reasoning: {decision.reasoning}")
        logger.info(f"  -> SQL Sub-query: '{decision.sql_query}'")
        logger.info(f"  -> Retrieval Sub-query: '{decision.retrieval_query}'")
        logger.info(f"  -> OCR Sub-query: '{decision.ocr_query}'")
    except Exception as e:
        logger.error(f"[Router Error] Defaulting to retrieval. Error: {e}")
        routes = ["ocr"] if has_image else ["retrieval"]
        decision = RouteDecision(
            routes=routes,
            retrieval_query=standalone_query,
            reasoning=f"Fallback due to router failure: {e}"
        )

    return {
        "routes": routes, 
        "standalone_query": standalone_query,
        "sql_query": decision.sql_query or standalone_query,
        "retrieval_query": decision.retrieval_query or standalone_query,
        "ocr_query": decision.ocr_query or standalone_query,
        "retrieved_docs": [], 
        "ocr_notes": ""
    }


# Conditional Edge Router Logic
def route_next_step(state: AgentState):
    """Determines the next node to execute from the active routes list."""
    routes = state.get("routes", [])
    
    if "sql" in routes:
        return "sql"
    if "retrieval" in routes:
        return "retrieval"
    if "ocr" in routes:
        return "ocr"
    
    return "synthesis"


# ------------------------------------------------------------------- SQL ---
def sql_node(state: AgentState):
    logger.info("Executing SQL Node...")
    query = state.get("sql_query") or state.get("standalone_query")
    docs = list(state.get("retrieved_docs", []))
    
    try:
        sql, result = query_database(query)
        logger.info(f"SQL Query Executed: {sql}")
        content = f"Database Query Used: {sql}\nSQL Result:\n{result}"
        docs.append(Document(page_content=content, metadata={"source": "database", "type": "sql"}))
    except Exception as e:
        logger.error(f"SQL Execution error: {e}")
        docs.append(Document(page_content=f"Error executing database query: {e}", metadata={"source": "database", "type": "sql"}))

    remaining_routes = [r for r in state.get("routes", []) if r != "sql"]
    return {"retrieved_docs": docs, "routes": remaining_routes}


# ------------------------------------------------------------- Retrieval ---
def retrieval_node(state: AgentState):
    logger.info("Executing Retrieval Node...")
    query = state.get("retrieval_query") or state.get("standalone_query")
    docs = list(state.get("retrieved_docs", []))
    
    retrieved = search(query, user_id=state.get("user_id"), k=3, fetch_k=5)
    docs.extend(retrieved)
    
    logger.info(f"Retrieval Node completed. Added {len(retrieved)} documents.")
    remaining_routes = [r for r in state.get("routes", []) if r != "retrieval"]
    return {"retrieved_docs": docs, "routes": remaining_routes}


# ------------------------------------------------------------------- OCR ---
def ocr_node(state: AgentState):
    """Handles live chat image attachments. This is the ONLY place the vision
    (captioning) model is used - it runs OCR + vision together so the user
    can ask direct questions about the image(s) they just uploaded. Document
    ingestion/chunking never calls the vision model (OCR only, see rag_core.py)."""
    logger.info("Executing OCR Node...")
    notes = ""
    image_paths = state.get("image_paths") or []

    if image_paths:
        per_image_notes = []
        multiple = len(image_paths) > 1
        for idx, img_path in enumerate(image_paths, start=1):
            try:
                ocr_text = ocr_image(img_path)
            except Exception:
                ocr_text = ""

            description = describe_image(img_path, ocr_text=ocr_text)
            if not description:
                if ocr_text:
                    try:
                        description = llm.invoke([HumanMessage(
                            content="Briefly describe what this image/chart likely shows, based on "
                                    f"the text/numbers OCR extracted from it:\n{ocr_text}"
                        )]).content
                    except Exception as e:
                        description = f"(Could not read attached image {idx}: {e})"
                else:
                    description = f"(Could not read attached image {idx}.)"

            label = f"Image {idx} of {len(image_paths)}" if multiple else "Attached Image"
            per_image_notes.append(f"{label}:\n{description}")

        notes = "\n\n".join(per_image_notes)
        logger.info(f"OCR Node processed {len(image_paths)} attached image(s).")
    else:
        image_chunks = [d for d in state.get("retrieved_docs", []) if d.metadata.get("type") == "image"]
        if image_chunks:
            joined = "\n".join(d.page_content for d in image_chunks)
            notes = llm.invoke([HumanMessage(
                content=f"Briefly interpret these OCR'd image/chart excerpts:\n{joined}"
            )]).content

    logger.info(f"OCR Node completed. Notes length: {len(notes)} chars.")
    remaining_routes = [r for r in state.get("routes", []) if r != "ocr"]
    return {"ocr_notes": notes, "routes": remaining_routes}


# ------------------------------------------------------- Source Formatting ---
def _format_source(d: Document) -> str:
    """Turns a retrieved chunk's metadata into a human-readable citation that
    includes page/slide/row context, not just the bare file path (previously
    the sources list only ever showed metadata['source'] or ['type'])."""
    meta = d.metadata
    raw_src = meta.get("source") or meta.get("type") or "unknown"
    if isinstance(raw_src, str) and (os.sep in raw_src or "/" in raw_src):
        label = os.path.basename(raw_src)
    else:
        label = str(raw_src)

    if meta.get("type") == "slide" and meta.get("slide") is not None:
        label += f" (slide {meta['slide']})"
    elif meta.get("page") is not None:
        label += f" (page {meta['page']})"
    elif meta.get("row") is not None:
        label += f" (row {meta['row']})"
    elif meta.get("section"):
        label += f" ({meta['section']})"
    return label


# -------------------------------------------------------------- Synthesis ---
def synthesis_node(state: AgentState):
    logger.info("Executing Synthesis Node...")
    question = state.get("standalone_query") or state["messages"][-1].content
    docs = state.get("retrieved_docs", [])
    ocr_notes = state.get("ocr_notes", "")

    context_blocks = []

    for i, d in enumerate(docs, start=1):
        loc = d.metadata.get("slide") or d.metadata.get("page") or d.metadata.get("row")
        preview = d.page_content[:200].replace("\n", " ")
        logger.info(f"Context doc {i}: source={_format_source(d)} loc={loc} preview='{preview}'")
        context_blocks.append(d.page_content)

    if ocr_notes:
        logger.info(f"Image Interpretation notes included ({len(ocr_notes)} chars): {ocr_notes[:200].replace(chr(10), ' ')}")
        context_blocks.append(f"Image Interpretation:\n{ocr_notes}")

    # STRICT GROUNDING: if nothing was actually retrieved/interpreted, don't even
    # call the LLM for an answer - go straight to the fixed "I don't know" response
    # so there is zero chance of a fabricated answer slipping through.
    if not context_blocks:
        logger.info("No context retrieved. Returning strict fallback without calling the LLM.")
        return {"answer": I_DONT_KNOW}

    context = "\n\n---\n\n".join(context_blocks)

    prompt = (
        "You are a strict, grounded question-answering assistant.\n"
        "Answer the question using ONLY information explicitly present in the Context below.\n\n"
        "Hard rules - follow ALL of them:\n"
        "1. First check whether the Context relates to the question. Only treat it as irrelevant if "
        "it is clearly about a different subject altogether - if it plausibly addresses what's being "
        "asked, including informal, shorthand, or reworded phrasings of the same request, use it.\n"
        "2. Do NOT use outside/general knowledge that isn't in the Context, even if you happen to know the answer.\n"
        "3. Do NOT guess, extrapolate, or fabricate any fact, number, name, or detail that isn't explicitly stated.\n"
        "4. Do NOT offer a 'likely' or 'probable' answer when the Context doesn't clearly contain it.\n"
        "5. If multiple things were asked, answer each part strictly from the Context that supports it.\n"
        f"6. If the Context does not contain the information needed for part (or all) of the question, OR the "
        f"Context is clearly about something else entirely, respond for that part with exactly this sentence, "
        f"unchanged: \"{I_DONT_KNOW}\"\n"
        "7. Never pad a missing or irrelevant-context answer with a partial guess dressed up as fact, and do "
        "not recommend where else to look beyond what is stated above.\n"
        "8. If an 'Image Interpretation' block appears in the Context, treat it as directly relevant to any "
        "question that refers to 'the image(s)', 'this/these picture(s)', 'the chart', 'the screenshot', "
        "'what's attached', or similar - even informally phrased (e.g. 'explain me these images') - and "
        "answer from it rather than calling it irrelevant.\n\n"
        f"Context:\n{context}\n\n"
        f"User Question: {question}\n\n"
        "Answer:"
    )

    try:
        ans = synthesis_llm.invoke([HumanMessage(content=prompt)]).content
    except Exception as e:
        logger.error(f"Synthesis error: {e}")
        ans = I_DONT_KNOW

    logger.info("Synthesis Node completed successfully.")
    return {"answer": ans}


# ---------------------------------------------------- Citation/Verification ---
class VerificationResult(BaseModel):
    verified: bool = Field(description="True only if every factual claim in the draft answer is explicitly supported by the context.")
    corrected_answer: Optional[str] = Field(
        default=None,
        description="Required when verified=False: an answer using only claims the context supports, "
                     "or the exact fallback sentence if nothing in the draft is supported."
    )
    notes: str = Field(description="Brief note on what, if anything, was unsupported.")


# Dedicated zero-temperature verifier - deliberately separate from
# synthesis_llm so a hallucination check isn't run by the same call that
# produced the claim in the first place.
citation_llm = _make_llm(temperature=0.0).with_structured_output(VerificationResult)


def citation_node(state: AgentState):
    """Citation / Verification Agent.

    Runs after synthesis and does two things:
    1. Builds the page/slide/row-aware source list for the answer (using
       _format_source), including labels for any live-attached images.
    2. Re-checks the draft answer against the actual retrieved context/OCR
       notes with a separate LLM call, and swaps in a corrected (or the
       strict fallback) answer if it finds unsupported claims.

    This is also the node that appends the final AIMessage to the
    conversation, so there is exactly one assistant message per turn.
    """
    logger.info("Executing Citation/Verification Node...")
    docs = state.get("retrieved_docs", [])
    ocr_notes = state.get("ocr_notes", "")
    image_paths = state.get("image_paths") or []
    draft_answer = state.get("answer") or I_DONT_KNOW

    sources = []
    for d in docs:
        label = _format_source(d)
        if label not in sources:
            sources.append(label)
    if image_paths:
        for idx, p in enumerate(image_paths, start=1):
            label = os.path.basename(p) if isinstance(p, str) and p else f"Attached image {idx}"
            if label not in sources:
                sources.append(label)

    # Nothing was retrieved/interpreted, or synthesis already gave the strict
    # fallback - nothing to verify, just pass it through with the message.
    if draft_answer == I_DONT_KNOW or (not docs and not ocr_notes):
        return {"answer": draft_answer, "sources": sources, "messages": [AIMessage(content=draft_answer)]}

    context_blocks = [d.page_content for d in docs]
    if ocr_notes:
        context_blocks.append(f"Image Interpretation:\n{ocr_notes}")
    context = "\n\n---\n\n".join(context_blocks)

    verify_prompt = (
        "You are a verification agent for a grounded QA system. Check whether EVERY factual claim "
        "in the Draft Answer below is explicitly supported by the Context. Paraphrasing is fine; new "
        "facts, numbers, names, or details that don't appear in the Context are NOT fine.\n\n"
        f"Context:\n{context}\n\nDraft Answer:\n{draft_answer}\n\n"
        "Set verified=True only if every claim is supported. Otherwise set verified=False and provide "
        "a corrected_answer that keeps only what the Context actually supports "
        f"(or is exactly \"{I_DONT_KNOW}\" if nothing in the Draft Answer is supported)."
    )

    final_answer = draft_answer
    try:
        result = citation_llm.invoke([HumanMessage(content=verify_prompt)])
        if not result.verified and result.corrected_answer:
            logger.warning(f"Citation agent flagged unsupported content: {result.notes}")
            final_answer = result.corrected_answer
    except Exception as e:
        logger.error(f"Citation/verification error: {e}")

    logger.info("Citation/Verification Node completed.")
    return {"answer": final_answer, "sources": sources, "messages": [AIMessage(content=final_answer)]}


# ------------------------------------------------------------- Graph Setup ---
def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("router", router_node)
    builder.add_node("sql", sql_node)
    builder.add_node("retrieval", retrieval_node)
    builder.add_node("ocr", ocr_node)
    builder.add_node("synthesis", synthesis_node)
    builder.add_node("citation", citation_node)

    builder.set_entry_point("router")

    builder.add_conditional_edges(
        "router",
        route_next_step,
        {"sql": "sql", "retrieval": "retrieval", "ocr": "ocr", "synthesis": "synthesis"}
    )
    builder.add_conditional_edges(
        "sql",
        route_next_step,
        {"sql": "sql", "retrieval": "retrieval", "ocr": "ocr", "synthesis": "synthesis"}
    )
    builder.add_conditional_edges(
        "retrieval",
        route_next_step,
        {"sql": "sql", "retrieval": "retrieval", "ocr": "ocr", "synthesis": "synthesis"}
    )
    builder.add_conditional_edges(
        "ocr",
        route_next_step,
        {"sql": "sql", "retrieval": "retrieval", "ocr": "ocr", "synthesis": "synthesis"}
    )

    builder.add_edge("synthesis", "citation")
    builder.add_edge("citation", END)

    return builder.compile(checkpointer=MemorySaver())


graph = build_graph()


# ------------------------------------------------------------- Entry Point ---
def ask(
    question: str, 
    thread_id: str, 
    user_id: Optional[str] = None, 
    image_paths: Optional[List[str]] = None
) -> dict:
    """Convenience wrapper for invoking the agent state graph from Streamlit.

    image_paths: 0, 1, or many temp file paths for images attached to this
    chat turn (bypasses the vector DB and goes straight through the OCR node).
    """
    config = {"configurable": {"thread_id": thread_id}}
    
    initial_state = {
        "messages": [HumanMessage(content=question)],
        "user_id": user_id,
        "image_paths": image_paths or [],
        "retrieved_docs": [],
        "ocr_notes": "",
    }
    
    output_state = graph.invoke(initial_state, config=config)
    
    return {
        "answer": output_state.get("answer", I_DONT_KNOW),
        "sources": output_state.get("sources", []),
    }