# 🎓 AskPSM (PSM Smart Hub)

**A knowledge-driven, bilingual AI chatbot for faculty information retrieval**
Centre for Mathematical Sciences (PSM), UMPSA · BSD3513 Introduction to Artificial Intelligence

**Live app:** https://ask-psm-chatbot.streamlit.app/

AskPSM helps new students find information about programmes, course structure, fees,
the academic calendar, lecturers, campus facilities and transport, in **English or Bahasa Melayu**.

## Screenshots

![Home page](screenshots/home.png)
![Answer in Bahasa Melayu](screenshots/chat_bm.png)
![Poster reader](screenshots/poster.png)

## Features

The app has five pages:

| Page | What it does |
|---|---|
| Home | Faculty introduction, programmes, leadership, lecturer expertise chart, map and official documents |
| AI Assistant | Answers questions from prepared replies or from official PDFs with page citations |
| Ask about a poster | Extracts event details from an image or PDF, creates a calendar file and answers follow-up questions |
| Quick Links | Links to university portals and faculty social media |
| How the AI works | Model comparison, test results and a live demonstration |

## How it works

1. The system detects whether the question is in English or Malay.
2. A Linear SVM classifies it into one of 21 topics using TF-IDF (word and character n-grams).
3. For document topics, or when confidence is below 0.45, TF-IDF and cosine similarity find relevant PDF pages.
4. Google Gemini answers from those pages and cites them.
5. If no document answer is available, the app gives a prepared reply or a fallback message.

## Results

| Measure | Result |
|---|---|
| Training data | 332 phrases, 21 intents |
| Cross-validation (249 development phrases) | 74.3% accuracy, 0.714 macro F1 |
| Held-out test (83 phrases) | 77.1% accuracy, 0.77 macro F1 |
| Document retrieval (17 answerable questions) | Hit@1 88%, Hit@2 100% |
| Out-of-scope rejection (12 questions) | 83.3% |

**Limitations:** the dataset and document collection are small, some phrases are duplicated,
the quality of generated answers was not formally evaluated, and the poster reader was
checked on one poster only.

## Project structure

```
app.py               Streamlit application
chatbot.py           Intent classifier and lecturer search
language.py          Language detection, interface text and glossary
doc_rag.py           PDF indexing, retrieval and answering
poster_reader.py     Gemini poster/PDF extraction and Q&A
evaluate.py          Full evaluation (saves to eval_results/)
train.py             Model comparison charts (saves to reports/)
data/                Intents, faculty profile, lecturers, test sets, documents, images
evaluation/          Poster reader evaluation script
requirements.txt     Python libraries
```

## Run locally

```bash
git clone https://github.com/baojia0212/AskPSM_AI_GroupProject.git
cd AskPSM_AI_GroupProject
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` and add your key from https://aistudio.google.com:

```toml
GEMINI_API_KEY = "your-key-here"
```

Then start the app:

```bash
streamlit run app.py
```

Without a key, document answers and the poster reader are disabled. Never commit your key.

## Evaluation

```bash
python evaluate.py
python train.py
```

## Team: CTRL + AI

- Noor Amanina bt Mustafar@Mustafa
- Farah Aliya bt Zulkefli
- Huang Bao Jia
- Loh Xiang Yi

Lecturer: Dr. Ku Muhammad Na'im Ku Khalif
