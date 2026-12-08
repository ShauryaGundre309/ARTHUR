# Optional cloud reasoning

ARTHUR remains local-first. Ollama performs planning and structured source extraction.
The OpenAI provider is used only for research-result verification and final mission
synthesis when explicitly enabled.

## Enable it

1. Create an OpenAI API key in your API account. ChatGPT subscription access and
   API billing are separate.
2. Put the key only in `backend/.env`; never paste it into chat or commit it.
3. Set:

```dotenv
ARTHUR_CLOUD_AI_ENABLED=true
OPENAI_API_KEY=your_key_here
ARTHUR_CLOUD_AI_MODEL=gpt-6.2-sol
ARTHUR_CLOUD_AI_MONTHLY_BUDGET_USD=5.00
ARTHUR_CLOUD_AI_MAX_CALL_USD=0.07
```

4. Restart the backend.

When `ARTHUR_CLOUD_AI_ENABLED=false` or omitted, all reasoning remains on local
Ollama. If cloud mode is enabled but the API request fails or the budget guard
blocks it, ARTHUR fails the affected research step rather than silently
pretending the local model performed the cloud verification.

## Cost and privacy safeguards

- The application reserves estimated cost before sending a request and records
  provider-reported token usage in `arthur_memory.db`.
- Default application guard: USD $5.00 per UTC calendar month and USD $0.07
  reserved maximum per request.
- Input is limited to 24,000 characters and output to 1,800 tokens per request.
- A timeout or ambiguous API outcome keeps its reservation rather than assuming
  the request was free.
- Only the evidence and task instructions needed for the research verification
  or synthesis call are sent. General conversations and unrelated memories are
  not sent through this provider.
- This application-level guard is not a billing guarantee for the whole API
  account. Set a separate project spending/usage limit in the OpenAI platform
  and use a dedicated API project/key for ARTHUR.
- Keep `backend/.env` out of Git. The committed `.env.example` contains no key.
