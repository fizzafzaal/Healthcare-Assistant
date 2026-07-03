"""
==================================================================
 RAG-Based Healthcare Clinic Assistant
==================================================================
This single file does everything:
 1. Loads clinic documents from the docs/ folder
 2. Splits them into small chunks
 3. Turns those chunks into embeddings (numbers that represent meaning)
 4. Stores the embeddings in a Chroma vector database
 5. Creates a "retriever tool" called clinic_policy_search
 6. Creates an agent (create_react_agent) that can use that tool
 7. Wraps everything in a LangGraph workflow with these nodes:
       START -> receive_question -> agent_executor -> save_memory -> final_answer -> END
 8. Remembers the conversation (memory) between turns
 9. Applies safety fallback messages for missing info / medical diagnosis questions

Every important line has a comment explaining WHAT it does and WHY.
==================================================================
"""

# ---- STEP 0: Import all the tools (libraries) we need ----------

import os                                   # lets us read environment variables (like our API key)
from typing import TypedDict, List          # lets us describe the "shape" of our data (our State)

from dotenv import load_dotenv              # loads secret values from the .env file

from langchain_community.document_loaders import DirectoryLoader, TextLoader   # reads .txt files from a folder
from langchain.text_splitter import RecursiveCharacterTextSplitter             # cuts long text into small chunks
from langchain_community.embeddings import HuggingFaceEmbeddings               # turns text into number vectors (FREE, runs on your computer)
from langchain_community.vectorstores import Chroma                            # our local, free vector database
from langchain.tools.retriever import create_retriever_tool                    # turns our retriever into a "tool" the agent can call

from langchain_google_genai import ChatGoogleGenerativeAI                      # the FREE Google Gemini chat model
from langgraph.prebuilt import create_react_agent                              # builds a ready-made "agent" (modern replacement for AgentExecutor)
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage     # the "chat message" building blocks

from langgraph.graph import StateGraph, START, END                             # the tools to build our custom workflow graph


# ---- STEP 1: Load our secret API key from the .env file --------

load_dotenv()  # this reads the .env file in this folder and loads GOOGLE_API_KEY into memory
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    # If the key is missing, stop immediately with a clear message instead of a confusing crash later.
    raise ValueError(
        "GOOGLE_API_KEY not found. Please create a .env file with GOOGLE_API_KEY=your_key_here"
    )


# ---- STEP 2: Fallback safety messages (required by the assignment) ---

FALLBACK_NOT_FOUND = (
    "I could not find this information in the provided clinic documents. "
    "Please contact the clinic staff for confirmation."
)

FALLBACK_MEDICAL = (
    "I am not a doctor and cannot provide medical diagnosis or treatment advice. "
    "Please consult a qualified healthcare professional."
)

# Simple keyword list to catch "please diagnose me" style questions.
# This is a basic beginner-friendly safety net, not a medical detection system.
MEDICAL_DIAGNOSIS_KEYWORDS = [
    "diagnose", "diagnosis", "do i have", "what disease", "what illness",
    "am i sick with", "what medicine should i take", "prescribe", "treatment for my",
    "what's wrong with me", "is this cancer", "is this serious"
]


# ---- STEP 3: Build the RAG pipeline (load -> split -> embed -> store) ----

def build_vectorstore():
    """
    Loads all .txt files from docs/, splits them into chunks,
    turns them into embeddings, and stores them in a local Chroma database.
    Returns a retriever object we can search with.
    """

    # 3a. LOAD: read every .txt file inside the docs/ folder
    loader = DirectoryLoader(
        "docs",                 # folder to read from
        glob="*.txt",           # only read .txt files
        loader_cls=TextLoader,  # use the plain-text loader
        loader_kwargs={"encoding": "utf-8"},
    )
    raw_documents = loader.load()
    print(f"[LOAD] Loaded {len(raw_documents)} documents from docs/ folder.")

    # 3b. SPLIT: cut long documents into small overlapping chunks
    # Why? Because the AI can only "look at" small pieces at a time,
    # and smaller chunks give more accurate search results.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,     # roughly 500 characters per chunk
        chunk_overlap=80,   # overlap chunks a bit so we don't cut off a sentence's meaning
    )
    chunks = splitter.split_documents(raw_documents)
    print(f"[SPLIT] Split into {len(chunks)} chunks.")

    # 3c. EMBED: turn each text chunk into a list of numbers (a "vector")
    # that represents its meaning. This runs FREE and locally on your computer,
    # no API key needed, using a small HuggingFace model.
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    print("[EMBED] Embedding model loaded (this may take a moment the first time).")

    # 3d. STORE: save all chunk vectors into a local Chroma vector database folder
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db",   # this folder will be created automatically
    )
    print("[STORE] Vector database created/updated in ./chroma_db")

    # 3e. RETRIEVER: this object can search the vector database for
    # the most relevant chunks to any question.
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})  # return top 3 matching chunks
    return retriever


# ---- STEP 4: Wrap the retriever as a named TOOL the agent can call ----

def build_retriever_tool(retriever):
    """
    Turns the retriever into a 'tool'. The agent will decide on its own
    when to call this tool, based on its name and description.
    """
    tool = create_retriever_tool(
        retriever,
        name="clinic_policy_search",  # REQUIRED exact tool name from the assignment
        description=(
            "Use this tool to search healthcare clinic policies about appointments, "
            "doctor schedules, lab tests, fees, medicine refills, emergencies, and "
            "report collection."
        ),
    )
    return tool


# ---- STEP 5: Build the Agent (modern replacement for AgentExecutor) ----

def build_agent(tool):
    """
    Creates a ReAct-style agent using Google Gemini as the "brain" and
    our clinic_policy_search tool as its only tool.
    create_react_agent is the current, recommended LangGraph way of building
    what used to be called AgentExecutor.
    """
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",   # fast, FREE-tier Gemini model
        google_api_key=GOOGLE_API_KEY,
        temperature=0,               # 0 = more focused, less "creative"/random answers
    )

    agent = create_react_agent(
        model=llm,
        tools=[tool],
    )
    return agent


SYSTEM_PROMPT = (
    "You are a healthcare clinic assistant. "
    "You must ONLY answer using information found by the clinic_policy_search tool. "
    "Always call the clinic_policy_search tool before answering a policy question. "
    "If the tool does not return relevant information, say you could not find it. "
    "Never invent clinic information that isn't in the documents. "
    "Never give medical diagnosis, treatment, or medication advice."
)


# ---- STEP 6: Define the shape of data that flows through our graph ----

class ClinicState(TypedDict):
    question: str            # the user's current question
    chat_history: List[dict] # remembered past turns: [{"question":..., "answer":...}, ...]
    answer: str               # the answer produced for the current question


# ---- STEP 7: Build the 5 required LangGraph nodes ----

# These get filled in once the agent/tool are built (see build_graph() below),
# using Python "closures" so the nodes can access the agent.

def make_nodes(agent):

    def receive_question(state: ClinicState) -> ClinicState:
        """Node 1: receives and lightly cleans the incoming question."""
        question = state["question"].strip()
        print(f"\n[NODE: receive_question] Got question: {question}")
        state["question"] = question
        return state

    def agent_executor_node(state: ClinicState) -> ClinicState:
        """Node 2: sends the question (with memory/history) to the agent, which
        may call the clinic_policy_search tool, then returns an answer."""
        print("[NODE: agent_executor] Running agent (may call clinic_policy_search tool)...")

        # Rebuild the conversation as a list of LangChain message objects,
        # so the agent can "remember" earlier turns in this session.
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for turn in state["chat_history"]:
            messages.append(HumanMessage(content=turn["question"]))
            messages.append(AIMessage(content=turn["answer"]))
        messages.append(HumanMessage(content=state["question"]))

        result = agent.invoke({"messages": messages})
        # The agent returns a list of messages; the final one is the answer.
        final_message = result["messages"][-1]
        answer_text = final_message.content

        state["answer"] = answer_text
        return state

    def save_memory_node(state: ClinicState) -> ClinicState:
        """Node 3: saves this Q&A turn into chat_history so future
        questions in the same session can refer back to it."""
        print("[NODE: save_memory] Saving this turn to memory.")
        state["chat_history"].append({
            "question": state["question"],
            "answer": state["answer"],
        })
        return state

    def final_answer_node(state: ClinicState) -> ClinicState:
        """Node 4: applies the required safety fallback rules before
        showing the final answer to the user."""
        print("[NODE: final_answer] Applying safety checks.")
        question_lower = state["question"].lower()
        answer = state["answer"]

        # Safety check 1: is this a medical diagnosis / treatment question?
        if any(keyword in question_lower for keyword in MEDICAL_DIAGNOSIS_KEYWORDS):
            answer = FALLBACK_MEDICAL

        # Safety check 2: did the agent basically say it found nothing?
        elif any(phrase in answer.lower() for phrase in [
            "could not find", "don't have information", "do not have information",
            "no information", "not mentioned in", "not found in the document"
        ]):
            answer = FALLBACK_NOT_FOUND

        state["answer"] = answer
        return state

    return receive_question, agent_executor_node, save_memory_node, final_answer_node


# ---- STEP 8: Wire the nodes together into a LangGraph workflow ----

def build_graph(agent):
    receive_question, agent_executor_node, save_memory_node, final_answer_node = make_nodes(agent)

    graph_builder = StateGraph(ClinicState)

    # Register each node with a name
    graph_builder.add_node("receive_question", receive_question)
    graph_builder.add_node("agent_executor", agent_executor_node)
    graph_builder.add_node("save_memory", save_memory_node)
    graph_builder.add_node("final_answer", final_answer_node)

    # Connect them in a straight line: START -> ... -> END
    graph_builder.add_edge(START, "receive_question")
    graph_builder.add_edge("receive_question", "agent_executor")
    graph_builder.add_edge("agent_executor", "save_memory")
    graph_builder.add_edge("save_memory", "final_answer")
    graph_builder.add_edge("final_answer", END)

    graph = graph_builder.compile()
    return graph


# ---- STEP 9: Main program - this runs when you type "python app.py" ----

def main():
    print("=" * 60)
    print(" Healthcare Clinic Assistant - starting up")
    print("=" * 60)

    retriever = build_vectorstore()
    tool = build_retriever_tool(retriever)
    agent = build_agent(tool)
    graph = build_graph(agent)

    print("\nSetup complete! Ask me about appointments, doctor schedules,")
    print("lab tests, fees, medicine refills, or emergencies.")
    print("Type 'exit' to quit.\n")

    # This dictionary is our running memory for the whole chat session.
    state: ClinicState = {"question": "", "chat_history": [], "answer": ""}

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        state["question"] = user_input
        state = graph.invoke(state)

        print(f"\nAssistant: {state['answer']}\n")


if __name__ == "__main__":
    main()
