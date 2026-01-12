import os
import uuid
from langchain_core.messages import HumanMessage
from agent_graph import app

def main():
    print("Initializing AutoStream Agent...")
    print("Type 'exit' or 'quit' to stop.")
    
    # Initialize state
    # We maintain the conversation ID or thread if using checkpointer, 
    # but for this simple script we just hold state in memory variable.
    current_state = {
        "messages": [],
        "lead_info": {},
        "next_step": ""
    }

    # config = {"configurable": {"thread_id": str(uuid.uuid4())}} # If we used persistence

    while True:
        try:
            user_input = input("\nUser: ")
            if user_input.lower() in ["exit", "quit"]:
                print("Exiting...")
                break
            
            # Update state with new user message
            current_state["messages"].append(HumanMessage(content=user_input))
            
            # Run graph
            # We pass the full state object. 
            # Note: In LangGraph, we usually pass the input (updates), not necessarily the whole state if using built-in persistence,
            # but here we manage state manually in the loop since we didn't add a checkpointer.
            # Passing the full dict works for StateGraph(TypedDict).
            
            result = app.invoke(current_state)
            
            # Update local state to the result of the graph
            current_state = result
            
            # Print the last message from agent
            last_msg = current_state["messages"][-1]
            print(f"Agent: {last_msg.content}")
            
        except Exception as e:
            print(f"An error occurred: {e}")
            # print details for debugging
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    if not os.getenv("GOOGLE_API_KEY"):
        print("CRITICAL: GOOGLE_API_KEY not found in environment variables.")
        print("Please add it to .env file.")
    else:
        main()
