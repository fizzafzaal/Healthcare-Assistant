# RAG-Based Healthcare Clinic Assistant

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about a
healthcare clinic's policies — appointments, doctor schedules, lab tests,
fees, medicine refills, and emergencies — using only information found in
the clinic's own documents.

## Features

- Loads clinic policy documents from the `docs/` folder
- Splits documents into chunks and creates embeddings (HuggingFace, free, local)
- Stores embeddings in a local Chroma vector database
- Retriever tool: `clinic_policy_search`
- Agent built with `create_react_agent` (LangGraph's modern AgentExecutor)
- LangGraph workflow with memory:
  `START -> receive_question -> agent_executor -> save_memory -> final_answer -> END`
- Safety fallback responses for missing information and medical diagnosis questions

## Tech Stack

| Component        | Tool                                   | Cost |
|-------------------|-----------------------------------------|------|
| LLM               | Google Gemini (`gemini-1.5-flash`)      | Free tier |
| Embeddings        | HuggingFace `all-MiniLM-L6-v2`          | Free, runs locally |
| Vector database   | ChromaDB                                | Free, local |
| Orchestration     | LangChain + LangGraph                   | Free, open-source |

## Project Structure

```
Healthcare-Assistant/
├── app.py
├── requirements.txt
├── README.md
├── .env               (you create this — not included, holds your secret key)
├── docs/
│   ├── appointment_policy.txt
│   ├── doctor_schedule.txt
│   ├── lab_test_instructions.txt
│   ├── medicine_refill_policy.txt
│   └── emergency_policy.txt
```

## Setup

1. Install Python 3.10+ and VS Code.
2. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # Mac/Linux
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Get a free Google Gemini API key from https://aistudio.google.com/app/apikey
5. Create a file named `.env` in the project folder with:
   ```
   GOOGLE_API_KEY=your_key_here
   ```
6. Run the app:
   ```
   python app.py
   ```

## Example Questions

- How can I book an appointment?
- What time should I arrive before my appointment?
- How long should I fast before a fasting blood sugar test?
- Can I drink water while fasting for the test?
- What should I do in case of a medical emergency?

## Safety Fallbacks

- **Missing information:** "I could not find this information in the provided
  clinic documents. Please contact the clinic staff for confirmation."
- **Medical diagnosis questions:** "I am not a doctor and cannot provide
  medical diagnosis or treatment advice. Please consult a qualified
  healthcare professional."

## Notes

This assistant is for administrative/policy questions only and does not
provide medical advice, diagnosis, or treatment recommendations.
