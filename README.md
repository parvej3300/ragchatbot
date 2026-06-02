# PDF Chatbot (Groq + Free Embeddings)

A Streamlit app that uploads a PDF, extracts text, creates embeddings with a Hugging Face model, and answers questions using Groq.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create a `.env` file in the project root with:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```

## Deployment

### Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open https://streamlit.io/cloud and connect your GitHub account.
3. Create a new app and set the app file to `app.py`.
4. Add a secret:
   - Key: `GROQ_API_KEY`
   - Value: your Groq API key

### Other platforms

Use a startup command like:
```bash
streamlit run app.py
```
and configure `GROQ_API_KEY` as an environment variable in the host dashboard.

## Notes

- Do not commit `.env` or your secret key.
- Use `.env.example` as a template for required environment variables.
