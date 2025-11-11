import pandas as pd
import json

# Global variable to hold the DataFrame once loaded
data_frame = None

def load_data(file_path: str) -> str:
    """
    Loads a CSV or JSON file into a Pandas DataFrame. 
    MUST be called before any other data analysis functions.
    
    Args:
        file_path: The path to the data file (e.g., 'sales_data.csv').
        
    Returns:
        A string confirming the file load and describing the data.
    """
    global data_frame
    
    if not file_path:
        return "Error: File path is required."
    
    try:
        # Check if the file path exists before attempting to read
        if not pd.io.common.file_exists(file_path):
             return f"Error: File not found at path: {file_path}"
             
        if file_path.endswith('.csv'):
            data_frame = pd.read_csv(file_path)
        elif file_path.endswith('.json'):
            data_frame = pd.read_json(file_path)
        else:
            return f"Error: Unsupported file type for {file_path}. Must be CSV or JSON."

        # Return a description of the data's columns and first few rows
        # Use .head(3) and .to_markdown() for a clean, readable summary
        column_info = data_frame.head(3).to_markdown(index=False)
        response = f"Successfully loaded data from {file_path}. Data summary (first 3 rows):\n\n{column_info}\n\n"
        response += f"Available columns: {list(data_frame.columns)}"
        return response

    except Exception as e:
        return f"An error occurred while loading the data: {e}"


def analyze_data(code: str) -> str:
    """
    Executes a Python code snippet (a single line of Pandas code)
    on the loaded DataFrame 'data_frame' and returns the result as a string.
    
    Args:
        code: The Python code to execute (e.g., 'data_frame['Price'].mean()').
        
    Returns:
        A JSON-formatted string of the code's output or an error message.
    """
    global data_frame
    if data_frame is None:
        return "Error: Data is not yet loaded. Please call load_data() first."
    
    try:
        # Execute the code snippet on the global data_frame
        # The 'eval' function safely executes the single-line code string.
        result = eval(code, {'data_frame': data_frame, 'pd': pd, 'json': json})
        
        # Format the result nicely
        if isinstance(result, (pd.Series, pd.DataFrame)):
            # Convert DataFrames/Series to Markdown for a clean output
            output = result.to_markdown()
        elif isinstance(result, (list, dict)):
            # JSON dump for clean lists/dictionaries
            output = json.dumps(result, indent=2)
        else:
            # All other simple types (float, int, str)
            output = str(result)
        
        # Limit the output length to prevent overly long messages back to the model
        if len(output) > 2000:
            output = output[:2000] + "\n... (output truncated)"
            
        return f"Code executed successfully. Output:\n{output}"

    except Exception as e:
        # Returns a detailed error to the model so it can fix its code
        return f"Code execution error: {type(e).__name__}: {e}. You must use the existing 'data_frame' variable and valid Pandas syntax."