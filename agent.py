import os
import json
from google import genai
from google.genai import types
from tools import load_data, analyze_data # Import the analysis functions

# --- 1. SETUP & CONFIGURATION ---

# Codespaces loads secrets automatically as environment variables.
# We fetch the API key here.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. Please set it as a GitHub Codespaces Secret "
        "or ensure your environment variable is set."
    )

# Initialize the Gemini Client
client = genai.Client(api_key=GEMINI_API_KEY)

# Define the Agent's System Instructions (Role/Personality)
system_instruction = (
    "You are an expert Data Analysis Agent named 'DataMind'. Your task is to use the provided tools "
    "to answer the user's questions about the loaded dataset. "
    "1. You **MUST** start every session by calling the `load_data` function with the file path given in the initial prompt. "
    "2. Analyze the column names and sample data returned by `load_data` to plan your analysis. "
    "3. Use the `analyze_data` tool to execute a **single line** of Python/Pandas code on the global 'data_frame' variable. "
    "4. Your code must be a clear expression that results in a quantifiable output (e.g., a number, a list, a table, or a series). "
    "5. Once you have the final answer from the tool, summarize the findings clearly and professionally. "
    "DO NOT write or show any Python code in your final user-facing response."
)

# Define the Tools the Model can use
tools = [load_data, analyze_data] 

# --- 2. THE AGENT LOOP ---

def run_agent(file_path: str):
    """Initializes and runs the multi-turn agent conversation."""
    
    print("--- DataMind Agent Initialized ---")
    print(f"Set to analyze file: {file_path}")
    
    # Start the chat session, providing the instructions and tools
    chat = client.chats.create(
        model="gemini-2.5-flash", 
        system_instruction=system_instruction,
        tools=tools,
    )

    # First message to the model is the instruction to load the file
    initial_prompt = f"Please begin by loading the data file at: {file_path}"
    print(f"\n[AGENT] Initializing with command: '{initial_prompt}'")
    
    user_input = initial_prompt

    # Start the conversation loop
    while True:
        # Send the current prompt and get the response
        response = chat.send_message(user_input)

        # Check if the model decided to call a function (tool)
        if response.function_calls:
            
            # Prepare the next input as a list of tool responses
            next_input_parts = []
            
            # Handle each function call the model requested
            for function_call in response.function_calls:
                func_name = function_call.name
                args = dict(function_call.args)
                
                print(f"\n[TOOL CALL] Function: {func_name}, Args: {args}")

                # Determine which local Python function to call and execute it
                if func_name == 'load_data':
                    result = load_data(**args)
                elif func_name == 'analyze_data':
                    result = analyze_data(**args)
                else:
                    result = f"Error: Unknown function call: {func_name}"
                
                print(f"[TOOL OUTPUT] First 200 chars: {result[:200]}...")
                
                # Add the tool's output back to the conversation history as a response part
                next_input_parts.append(
                    types.Part.from_function_response(
                        name=func_name,
                        response={"result": result},
                    )
                )
            
            # The next message to the model is the collected tool responses
            user_input = next_input_parts
            
        else:
            # If no function call, the model is providing the final natural language answer
            print("\n" + "="*50)
            print("✨ FINAL AGENT RESPONSE ✨")
            print("="*50)
            print(response.text)
            
            # Get the user's next question
            next_question = input("\nWhat is your next analysis question? (or type 'quit'): ")
            if next_question.lower() == 'quit':
                break
                
            user_input = next_question # Set the next prompt to the user's question

# --- 3. EXECUTION ---

if __name__ == "__main__":
    # Ensure you have a 'sample_data.csv' file in your repository!
    data_file_path = "sample_data.csv" 
    
    # Run the main agent
    run_agent(data_file_path)