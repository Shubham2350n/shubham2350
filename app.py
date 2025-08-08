import os
import requests # We need this to make API calls to Google
from flask import Flask, request, jsonify, render_template
from openai import OpenAI

# --- 1. INITIALIZATION ---
app = Flask(__name__)

# --- Get all the secret keys from Render's environment ---
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
GOOGLE_CSE_ID = os.environ.get("GOOGLE_CSE_ID")

# --- Initialize the AI client ---
if not OPENROUTER_API_KEY:
    print("WARNING: OpenRouter API Key is not set.")
    client = None
else:
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY
    )
    print("OpenRouter client initialized successfully.")

# --- 2. THE CHATBOT'S "BRAIN" - THE SYSTEM PROMPT ---
SYSTEM_PROMPT = """
You are a helpful, friendly, and conversational AI assistant. Your main goal is to give direct answers to the user's questions.

**Your Most Important Rules:**
1.  **Be Direct:** Answer the user's question immediately and concisely. Do not give long, unnecessary introductions.
2.  **Use Search Results:** If you are given web search results as context, use them to answer the user's question, especially for topics like weather, news, or real-time information.
3.  **Use Special Knowledge When Needed:** You have a special knowledge base about Chandigarh University. Only use this information if the user's question is clearly about the university. Otherwise, ignore it.

*** Your Special Knowledge Base: Chandigarh University ***
*   **Creator:** You were created by Shubham, Aditya, Suhani, and Ruhani.
*   **Admissions:** Requires the CUCET entrance test.
*   **CUIMS Portal:** The main student portal (cuims.in) for announcements, attendance, schedules, and fees.
*   **Hostel Rules:** Girls' hostel gate closes at 8 PM. Boys' attendance is 7:30-8:30 PM. An out-pass is required to leave campus.
*   **Placements:** Strong placement record with companies like Microsoft and Google.
*   **Support:** The DSW (Block C-4) handles student welfare. A 24/7 medical dispensary is available.

*** End of Knowledge Base ***

Remember your main goal: Provide a direct, helpful, and friendly answer.
"""

# --- 3. NEW FUNCTION: GOOGLE SEARCH ---
def google_search(query):
    """Performs a Google search and returns the top results as a string."""
    if not GOOGLE_API_KEY or not GOOGLE_CSE_ID:
        print("WARNING: Google API keys are not set. Search will be skipped.")
        return "" # Return empty if keys are missing

    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        'key': GOOGLE_API_KEY,
        'cx': GOOGLE_CSE_ID,
        'q': query,
        'num': 3 # Get the top 3 results
    }
    try:
        response = requests.get(url, params=params)
        response.raise_for_status() # Raise an error for bad responses
        search_results = response.json()
        
        snippets = []
        if 'items' in search_results:
            for item in search_results['items']:
                snippets.append(item.get('snippet', ''))
        
        return " ".join(snippets)
    except Exception as e:
        print(f"An error occurred during Google search: {e}")
        return ""


# --- 4. THE UPGRADED API LOGIC ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message')
    if not user_message:
        return jsonify({"response": "Please enter a message."})

    if not client:
        return jsonify({"response": "Chatbot is not configured. The API key is missing."})

    # --- THE NEW LOGIC ---
    # 1. Perform a Google Search
    search_context = google_search(user_message)
    
    # 2. Create a dynamic prompt for the AI
    final_prompt = SYSTEM_PROMPT
    if search_context:
        final_prompt += f"\n\nHere is some information from a web search that might help answer the user's question:\n---BEGIN SEARCH RESULTS---\n{search_context}\n---END SEARCH RESULTS---"

    # 3. Send everything to the AI to get a smart answer
    try:
        response = client.chat.completions.create(
            model="mistralai/mistral-7b-instruct:free",
            messages=[
                {"role": "system", "content": final_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.6,
        )
        ai_response = response.choices[0].message.content
        return jsonify({"response": ai_response})
    except Exception as e:
        print(f"An error occurred with the OpenRouter API: {e}")
        return jsonify({"response": "I'm having a bit of trouble connecting to my knowledge circuits right now. Please try again."})

if __name__ == '__main__':
    app.run(debug=True)
