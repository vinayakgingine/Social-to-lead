# AutoStream Agent

A Conversational AI Agent for ServiceHive, built with LangGraph and Google Gemini.

## Features
- **Intent Detection**: Distinguishes between Greetings, Inquiries (RAG), and Lead Capture.
- **RAG**: Answers questions about plans and policies using a local knowledge base (`knowledge_base.md`).
- **Stateful Lead Capture**: Collects Name, Email, and Platform before triggering a tool.
- **Tool Execution**: `mock_lead_capture` run only when all data is present.

## Setup

1. **Prerequisites**: Python 3.9+
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Environment**:
   - Rename `.env.example` (if present) or create `.env`
   - Add your API Key: `GOOGLE_API_KEY=your_key_here`

## Usage

Run the agent:
```bash
python main.py
```

## Architecture

**Framework**: LangGraph
- **Why**: LangGraph provides fine-grained control over state transitions (Greeting vs RAG vs Lead Capture) and is ideal for "agentic" workflows where the path isn't purely linear.
- **State Management**: We use a `TypedDict` state containing the conversation history and a `lead_info` dictionary. This allows the agent to "remember" what it has collected so far across multiple turns.

**Model**: Google Gemini 2.5-flash
- Fast and cost-effective for conversational turns.

## WhatsApp Integration (Deployment Plan)

To deploy this on WhatsApp:
1. **Provider**: Use the Meta WhatsApp Cloud API (or Twilio).
2. **Webhook**: Create a FastAPI/Flask endpoint that receives user messages from WhatsApp.
3. **Integration**:
   - On receive: Extract message body and sender phone number.
   - Load State: Retrieve the LangGraph state for this phone number (using a database like Redis).
   - Invoke Agent: Pass the new message to `app.invoke`.
   - Reply: Send the Agent's response back via the WhatsApp API.
4. **Async/Queue**: For scalability, use a task queue (Celery/redis-queue) so the webhook returns 200 OK immediately and processes the agent logic in the background.
