# ClaimsSense — AI Document Understanding for Insurance Claims

Upload a claim document (PDF, Word, image, or text) and ask questions about it in plain English. ClaimsSense extracts the text (OCR where needed), indexes it for retrieval, and answers with evidence from the document — not from the model's general knowledge.

## What it does

- Extracts text from PDFs (including scanned pages via OCR), Word documents, images, and text files
- Answers questions grounded in the uploaded document, with retrieval over an indexed store
- Runs as a Flask service with `/upload`, `/chat`, `/reset`, and `/health` endpoints

## Stack

Python · Flask · Anthropic · Google GenAI + Vision (OCR) · Pinecone · pdf2image · PyPDF2

## Run locally

```bash
pip install -r requirements.txt
```

Set the required API keys as environment variables (`ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, and the Pinecone credentials), then start the Flask app. Keys are read from the environment only — none are committed to this repo.

## Limitations

Demo project. No automated tests yet, and it has not been evaluated for accuracy.

## Status

Demo project. The hosted deployment is configured via `render.yaml`.
