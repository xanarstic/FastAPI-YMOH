# You're My Only Heart — FastAPI + Groq Backend

## Deploy on Render
1. Push these files to a GitHub repository.
2. On Render, click **New + -> Web Service** and connect the repo.
3. Settings:
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/health`
4. Add Environment Variable:
   - `GROQ_API_KEY` = your Groq API key (`gsk_...`)
