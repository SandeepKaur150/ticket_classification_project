# Customer Support Ticket Classification

Comparing eight NLP techniques for routing customer support tickets to the correct department (queue), from a simple TF-IDF baseline through a fine-tuned pretrained transformer, prompting, and retrieval-augmented generation.

## Project Summary

Support teams need incoming tickets routed to the right department quickly and accurately. This project treats that as a multiclass text classification problem: given a ticket's body text, predict which of 10 queues (e.g. Technical Support, Billing and Payments, IT Support) it belongs to. We built and compared eight approaches of increasing complexity — a TF-IDF + logistic regression baseline, a feedforward network, static (GloVe) embeddings, an LSTM, a Transformer trained from scratch, a fine-tuned pretrained DistilBERT model, prompting an LLM (GPT-4o-mini), and a TF-IDF-based RAG pipeline — to find out which approach best fits this dataset, and why.

## Dataset

- Source: [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (Hugging Face), file `dataset-tickets-multi-lang-4-20k.csv`
- Filtered to English-language tickets only: **11,922 tickets**, 10 queue classes
- Split: 70% train / 15% validation / 15% test, stratified by queue, `random_state=42` (8,345 / 1,788 / 1,789 tickets)
- Class imbalance: queues range from a few dozen examples (e.g. General Inquiry) to several hundred (e.g. Technical Support), handled with oversampling on the minority queues for neural models

## Results

All numbers below are test-set results, using each model's best variant (after oversampling/weighting where applicable).

| Method | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.423 | 0.402 |
| Feedforward NN | 0.480 | 0.453 |
| Static Embeddings (GloVe) | 0.374 | 0.319 |
| LSTM (oversampled) | 0.461 | 0.400 |
| Transformer, trained from scratch (oversampled) | 0.387 | 0.329 |
| **Fine-tuned DistilBERT (oversampled)** | **0.495** | **0.489** |
| Prompting, few-shot (GPT-4o-mini) | 0.290 | 0.235 |
| RAG (TF-IDF retrieval + GPT-4o-mini) | 0.460 | 0.354 |

The oversampled, fine-tuned DistilBERT model performed best overall and is the recommended model for deployment: it has the highest accuracy and F1 among all methods, with inference latency fast enough for real-time ticket routing — unlike prompting or RAG, which are slower per ticket and scored lower here. Notably, RAG's accuracy comes close to DistilBERT's, but its macro F1 is far lower, meaning it struggles disproportionately on the smaller queues.

## Repository Structure

- `notebooks/baseline_01.ipynb` — TF-IDF + Logistic Regression
- `notebooks/feedforward_02.ipynb` — Feedforward neural network
- `notebooks/embeddings_03.ipynb` — Static GloVe embeddings
- `notebooks/Lstm_04.ipynb` — LSTM classifier
- `notebooks/transformer_05.ipynb` — Transformer built from scratch
- `notebooks/fine_tunning_06.ipynb` — Fine-tuned DistilBERT
- `notebooks/fine_tune_prompt_06.ipynb` — Prompting (zero-shot, few-shot, chain-of-thought)
- `notebooks/rag_06.ipynb` — RAG (TF-IDF retrieval + GPT-4o-mini)
- `reports/` — Final PDF report and results chart
- `requirements.txt`
- `README.md`

## Reproducing Results

1. Clone the repo and install dependencies: `pip install -r requirements.txt`
2. Each notebook loads the dataset directly from Hugging Face — no manual download needed
3. For `fine_tune_prompt_06.ipynb`, and `rag_06.ipynb`: create a `.env` file in the project root with `OPENAI_API_KEY=your_key_here` (needed for the prompting and RAG notebooks; fine-tuning itself does not require it)
4. Run each notebook top to bottom; all use the same 70/15/15 split with `random_state=42`, so results are directly comparable
5. Note: `finetuned_06.ipynb` downloads the pretrained DistilBERT weights (~250MB) and benefits from a GPU; it will run on CPU but more slowly

## Dependencies

See `requirements.txt`. Core packages: `torch`, `transformers`, `datasets`, `accelerate`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `openai`, `python-dotenv`, `captum`.