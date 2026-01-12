from agent_graph import app
from langchain_core.messages import HumanMessage

def run_test():
    print("Starting Automated Test...")
    
    # helper to print state
    state = {
        "messages": [],
        "lead_info": {},
        "next_step": ""
    }
    
    test_inputs = [
        "Hi there!",
        "How much is the pro plan?",
        "That sounds good. I want to sign up for the pro plan.",
        "My name is Vinay",
        "vinay@example.com",
        "YouTube"
    ]
    
    for user_input in test_inputs:
        print(f"\nUser: {user_input}")
        state["messages"].append(HumanMessage(content=user_input))
        
        try:
            # Invoke graph
            result = app.invoke(state)
            state = result
            
            # Print response
            print(f"Agent: {state['messages'][-1].content}")
            
            # check lead info progress
            if state.get("lead_info"):
                print(f"[DEBUG] Lead Info: {state['lead_info']}")
                
        except Exception as e:
            print(f"Error: {e}")
            break

if __name__ == "__main__":
    run_test()
