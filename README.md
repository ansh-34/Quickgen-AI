# QuizGen AI: Domain-Independent Automatic MCQ Generation System Using Hybrid NLP and Transformers

## Phases 1, 2 & 3: NLP Pipeline, Transformer Question Generation & MCQ Construction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co/)
[![SentenceTransformers](https://img.shields.io/badge/SentenceTransformers-all--MiniLM--L6--v2-orange.svg)](https://www.sbert.net/)
[![Tests: 74 Passed](https://img.shields.io/badge/Tests-74%20Passed-brightgreen.svg)](tests/)

---

## 1. Project Overview

**QuizGen AI** is an academic BTech AI/NLP project that automates the generation of domain-independent Multiple Choice Questions (MCQs) from arbitrary educational content (lecture notes, textbooks, slides, and syllabus summaries).

The project is structured into modular phases:
* **Phase 1 (Completed):** Dataset Collection, Document Text Extraction & NLP Preprocessing Pipeline.
* **Phase 2 (Completed):** Transformer-Based Question Generation (Fine-tuned T5 / Seq2Seq).
* **Phase 3 (Completed):** Answer Extraction, Distractor Generation & MCQ Validation.
* **Phase 4 (Completed):** FastAPI Backend, Lazy Model Service, and Next.js Interactive Web Application.
* **Phase 5:** Optimization, Containerization & Cloud Deployment.

> **Scope Note:** This repository implements **Phase 1, Phase 2, and Phase 3**. Phase 3 builds a complete MCQ construction engine that grounds correct answers, generates plausible distractors via WordNet and Sentence Transformers (`all-MiniLM-L6-v2`), classifies pedagogical difficulty (Easy, Medium, Hard), synthesizes explanations, and enforces strict validation.

---

## 2. Phase 1 Objectives

1. **SciQ Benchmark Dataset Integration:** Download, explore, audit, and analyze the AllenAI SciQ multiple-choice dataset across training, validation, and test splits without data leakage.
2. **Multi-Format Document Extraction:** Extract clean, readable text preserving paragraph and sentence boundaries from `.pdf`, `.docx`, `.pptx`, and `.txt` files.
3. **Linguistic NLP Preprocessing:** Build a processing chain using NLTK and spaCy for text cleaning, sentence tokenization, word tokenization, stopword filtering, lemmatization, POS tagging, and Named Entity Recognition (NER).
4. **Keyword Extraction:** Implement statistical **TF-IDF** keyword/phrase extraction and linguistic **POS-based** keyword extraction, with side-by-side comparison metrics (Jaccard similarity).
5. **Salient Sentence Extraction:** Score and extract candidate sentences using hybrid statistical heuristics (TF-IDF relevance, keyword coverage, named entity bonus, sentence length filtering, and deduplication).
6. **Unified Structured Pipeline:** Provide an end-to-end CLI and programmatic pipeline outputting structured JSON ready for Transformer question generation in Phase 2.

---

## 3. Technology Stack

* **Programming Language:** Python 3.10+ (tested on Python 3.11.9)
* **Dataset Management:** Hugging Face Datasets (`datasets`), Pandas, NumPy
* **NLP & Linguistics:** NLTK 3.10+, spaCy 3.8+ (`en_core_web_sm`)
* **Machine Learning / Feature Extraction:** Scikit-learn (TF-IDF Vectorizer)
* **Document Parsing:**
  * PDF: PyMuPDF (`fitz` / `pymupdf`)
  * DOCX: `python-docx`
  * PPTX: `python-pptx`
  * TXT: Built-in Python I/O with UTF-8 / fallback encodings
* **Data Visualization:** Matplotlib (headless `Agg` backend)
* **Unit Testing:** Pytest 9.2+

---

## 4. Project Directory Structure

```
QuizGen-AI/
│
├── dataset/
│   ├── raw/                           # Raw cached SciQ splits (sciq_train.json, etc.)
│   └── processed/                     # Processed CSVs and QG splits
│       ├── train.csv / val.csv / test.csv
│       ├── dataset_summary.json       # SciQ dataset summary
│       └── question_generation/       # Formatted sequence-to-sequence splits
│           ├── train_prepared.json    # 10,480 valid training records
│           ├── validation_prepared.json # 887 valid validation records
│           ├── test_prepared.json     # 884 valid test records
│           └── preparation_summary.json
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb   # SciQ dataset download, inspection & EDA
│   ├── 02_text_preprocessing.ipynb    # Cleaning, tokenization, lemmatization, POS, NER
│   ├── 03_keyword_extraction.ipynb    # TF-IDF vs POS comparison & sentence extraction
│   ├── 04_question_generation_data.ipynb # QG data preparation & tokenization
│   ├── 05_t5_fine_tuning.ipynb        # T5 fine-tuning loop (Google Colab / GPU)
│   ├── 06_question_generation_evaluation.ipynb # BLEU, ROUGE & qualitative benchmark
│   └── 07_mcq_construction_and_validation.ipynb # Answer extraction, distractors & validation
│
├── configs/
│   └── training_config.yaml           # Hyperparameters, batch size, lr, paths
│
├── models/
│   └── question_generation/           # Fine-tuned T5 checkpoint & tokenizer
│       ├── config.json
│       ├── generation_config.json
│       ├── model.safetensors          # Fine-tuned weights
│       ├── model_metadata.json        # Training hyperparameters & metrics
│       ├── tokenizer.json
│       └── tokenizer_config.json
│
├── src/
│   ├── __init__.py
│   ├── config.py                      # Centralized paths, thresholds, and logging setup
│   ├── dataset_exploration.py         # SciQ dataset manager, statistics & chart generator
│   ├── pipeline.py                    # Master Phase 1 unified CLI & programmatic pipeline
│   │
│   ├── document_processing/           # Multi-format document extractors (PDF, DOCX, PPTX)
│   │   ├── __init__.py
│   │   └── extractor.py
│   │
│   ├── nlp/                           # Linguistic processing, TF-IDF, POS, NER, Sentences
│   │   ├── __init__.py
│   │   ├── preprocessing.py
│   │   ├── keyword_extractor.py
│   │   └── sentence_extractor.py
│   │
│   ├── question_generation/           # Phase 2 Transformer Question Generation Engine
│   │   ├── __init__.py
│   │   ├── dataset_loader.py          # Loads official SciQ splits with integrity checks
│   │   ├── data_preparation.py       # T5 prompt formatting, filtering & deduplication
│   │   ├── tokenizer.py               # AutoTokenizer wrapper with -100 label padding mask
│   │   ├── model_loader.py            # Device detection, T5/FLAN-T5 loading & saving
│   │   ├── train.py                   # PyTorch fine-tuning loop, checkpointing & logging
│   │   ├── evaluate.py                # SacreBLEU, ROUGE-1/2/L, Exact Match & diagnostics
│   │   ├── inference.py               # Production generator with beam search
│   │   └── integration.py             # Seamless connector between Phase 1 and Phase 2
│   │
│   └── mcq_generation/                # Phase 3 MCQ Construction & Validation Engine
│       ├── __init__.py
│       ├── answer_extractor.py        # Candidate extraction & context grounding
│       ├── distractor_generator.py    # WordNet & SentenceTransformer distractor engine
│       ├── difficulty_classifier.py   # Rule-based difficulty scoring (Easy/Medium/Hard)
│       ├── mcq_validator.py           # Multi-stage structural and grounding validator
│       └── mcq_builder.py             # Master coordinator synthesizing final MCQs
│
├── tests/
│   ├── __init__.py
│   ├── test_extractor.py              # Unit tests for multi-format text extraction
│   ├── test_preprocessing.py          # Unit tests for text cleaning, tokens, POS, NER
│   ├── test_pipeline.py               # Unit tests for TF-IDF, POS, sentences & pipeline
│   ├── test_dataset_loader.py         # Unit tests for SciQ split loading
│   ├── test_data_preparation.py       # Unit tests for T5 formatting and deduplication
│   ├── test_tokenizer.py              # Unit tests for tokenization & label masking
│   ├── test_model_loader.py           # Unit tests for model loading & device placement
│   ├── test_inference.py              # Unit tests for generation, beam search & errors
│   ├── test_integration.py            # Unit tests for Phase 1 to Phase 2 pipeline bridge
│   ├── test_answer_extractor.py       # Unit tests for answer candidate extraction & grounding
│   ├── test_distractor_generator.py   # Unit tests for WordNet co-hyponyms & semantic foils
│   ├── test_difficulty_classifier.py  # Unit tests for pedagogical difficulty scoring
│   ├── test_mcq_validator.py          # Unit tests for structural and lexical validation
│   └── test_mcq_builder.py            # Unit tests for full MCQ synthesis and integration
│
├── outputs/
│   ├── dataset_analysis/              # Generated high-resolution EDA charts (.png)
│   ├── extracted_text/                # Extracted document text archives (.txt)
│   ├── processed_json/                # Structured JSON outputs for Phase 2 (.json)
│   ├── evaluation/                    # Phase 2 test metrics, report, and predictions
│   │   ├── evaluation_metrics.json
│   │   ├── generated_predictions.json
│   │   └── evaluation_report.md
│   ├── generated_mcqs/                # Phase 3 constructed and validated MCQs (.json)
│   └── training_history.json          # Optimization loss history per epoch and step
│
├── requirements.txt                   # Dependency specifications
├── README.md                          # Comprehensive documentation & Viva guide
└── .gitignore                         # Version control exclusions
```

---

## 5. Installation & Setup Instructions

### Step 1: Clone or Navigate to the Workspace
```bash
cd C:\Users\anshg\.gemini\antigravity\scratch\QuizGen-AI
```

### Step 2: Install Required Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Download Language Models & Corpora
```bash
python -m spacy download en_core_web_sm
python -c "import nltk; [nltk.download(r) for r in ['punkt', 'punkt_tab', 'stopwords', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'wordnet', 'omw-1.4']]"
```

---

## 6. How to Run

### A. Run Dataset Collection & EDA Analysis
Downloads the SciQ dataset, audits missing values and duplicates, computes length statistics, generates EDA charts, and exports processed CSV splits:
```bash
python -m src.dataset_exploration
```
* **Output CSVs:** `dataset/processed/train.csv`, `validation.csv`, `test.csv`
* **Output Plots:** `outputs/dataset_analysis/split_distribution.png`, `combined_sciq_analysis.png`, etc.

### B. Run the Unified Pipeline on Any Educational Document
Process any PDF, DOCX, PPTX, or TXT file into structured JSON:
```bash
python -m src.pipeline -i sample_lecture_notes.pdf -k 10 -s 5
```

**CLI Arguments:**
* `-i, --input`: Path to input document (`.pdf`, `.docx`, `.pptx`, `.txt`).
* `-o, --output`: (Optional) Custom destination path for output JSON.
* `-k, --keywords`: Number of top keywords to extract (default: `10`).
* `-s, --sentences`: Number of salient sentences to extract (default: `5`).
* `-m, --method`: Keyword extraction algorithm: `tfidf` or `pos` (default: `tfidf`).

### C. Run the Unit Test Suite
Run all 21 unit tests with verbose logging:
```bash
pytest tests -v
```

---

## 7. Example Pipeline Output

### Input Document: `sample_lecture_notes.pdf`
```
QuizGen AI: College Educational Lecture Notes.

Artificial intelligence is a branch of computer science focused on building intelligent machines capable of performing tasks that typically require human cognition.

Machine learning is a core subset of artificial intelligence that empowers computer systems to learn and improve automatically from experience without being explicitly programmed.

Deep learning, a specialized discipline within machine learning, utilizes multi-layered artificial neural networks inspired by the biological brain.

Convolutional neural networks are specifically engineered for visual imagery analysis and autonomous computer vision systems.

Natural language processing allows computers to interpret, understand, and manipulate human languages efficiently.

Supervised learning algorithms require labeled training datasets to discover mathematical mappings between input features and target outputs.

In 1950, Alan Turing published a seminal paper titled 'Computing Machinery and Intelligence' at the University of Manchester.
```

### Structured Output JSON: `outputs/processed_json/sample_lecture_notes_processed.json`
```json
{
  "document_name": "sample_lecture_notes.pdf",
  "total_sentences": 8,
  "keywords": [
    "learning",
    "intelligence",
    "computer",
    "artificial",
    "neural",
    "neural networks",
    "networks",
    "systems"
  ],
  "entities": [
    {
      "text": "1950",
      "label": "DATE"
    },
    {
      "text": "Alan Turing",
      "label": "PERSON"
    },
    {
      "text": "'Computing Machinery and Intelligence'",
      "label": "WORK_OF_ART"
    },
    {
      "text": "University of Manchester",
      "label": "ORG"
    }
  ],
  "important_sentences": [
    {
      "sentence": "Convolutional neural networks are specifically engineered for visual imagery analysis and autonomous computer vision systems.",
      "score": 0.6343,
      "keywords": [
        "computer",
        "neural",
        "neural networks",
        "networks",
        "systems"
      ]
    },
    {
      "sentence": "Machine learning is a core subset of artificial intelligence that empowers computer systems to learn and improve automatically from experience without being explicitly programmed.",
      "score": 0.6207,
      "keywords": [
        "learning",
        "intelligence",
        "computer",
        "artificial"
      ]
    },
    {
      "sentence": "Deep learning, a specialized discipline within machine learning, utilizes multi-layered artificial neural networks inspired by the biological brain.",
      "score": 0.583,
      "keywords": [
        "learning",
        "artificial",
        "neural",
        "neural networks",
        "networks"
      ]
    },
    {
      "sentence": "Artificial intelligence is a branch of computer science focused on building intelligent machines capable of performing tasks that typically require human cognition.",
      "score": 0.5441,
      "keywords": [
        "intelligence",
        "computer",
        "artificial"
      ]
    },
    {
      "sentence": "In 1950, Alan Turing published a seminal paper titled 'Computing Machinery and Intelligence' at the University of Manchester.",
      "score": 0.4563,
      "keywords": [
        "intelligence"
      ]
    }
  ],
  "metadata": {
    "file_type": ".pdf",
    "paragraph_count": 1,
    "total_words": 149,
    "vocabulary_size": 84,
    "keyword_method": "tfidf"
  }
}
```

---

## 8. NLP Algorithms Explained (College Viva / Oral Exam Guide)

To help you confidently explain your project to external examiners during your BTech viva, here is an explanation of every NLP technique used in Phase 1:

### 1. Unicode Normalization & Text Cleaning
* **What it is:** Real-world documents contain typographic artifacts: smart quotes (`“`, `”`), curly apostrophes (`’`), em-dashes (`—`), and non-standard spacing.
* **Why it matters:** In NLP, if `'machine-learning'` and `'machine—learning'` use different unicode dash bytes, a model treats them as completely distinct vocabulary tokens.
* **How we do it:** We apply **NFKC (Normalization Form Compatibility Composition)** from Python's `unicodedata`, which standardizes characters to canonical equivalents while preserving technical hyphens (e.g. *domain-independent*), chemical formulas (e.g. *CO2*), and numeric metrics (*99.5%*).

### 2. Sentence Tokenization
* **What it is:** Segmenting continuous paragraphs into discrete grammatical sentences.
* **Why it matters:** Simply splitting on periods (`.`) fails on abbreviations (*Dr.*, *e.g.*, *U.S.*) and decimal numbers (*3.14*).
* **How we do it:** We employ spaCy’s Dependency Parser / Rule-based Sentencizer and NLTK’s Punkt Sentence Tokenizer, which uses unsupervised machine learning to detect abbreviation patterns versus true sentence boundaries.

### 3. Word Tokenization
* **What it is:** Breaking sentences into individual lexical units (words, symbols, punctuation).
* **How we do it:** We use the Penn Treebank tokenization convention (NLTK/spaCy), separating punctuation attached to words (*"algorithms."* $\rightarrow$ `['algorithms', '.']`) while preserving contracted forms (*"don't"* $\rightarrow$ `["do", "n't"]`) and hyphenated compound nouns.

### 4. Stopword Removal (with Verbatim Sentence Preservation)
* **What it is:** Stopwords are high-frequency function words (*the, is, at, which, on*) that carry syntactic structure but little domain-specific semantic information (Zipf's Law).
* **Key Design Choice:** For keyword analysis, stopwords are filtered out. **However, the original sentence is preserved completely untouched.** This is critical because Seq2Seq Transformer models in Phase 2 (like T5) require natural, grammatically intact sentences to generate fluent English questions.

### 5. Lemmatization vs. Stemming
* **Stemming (e.g., Porter):** Heuristic crude rule stripping that cuts suffixes (*"studying"* $\rightarrow$ *"studi"*), often producing non-words.
* **Lemmatization (WordNet):** Uses morphological analysis and vocabulary lookup to return the true canonical base form (lemma) (*"studying"* $\rightarrow$ *"study"*, *"better"* $\rightarrow$ *"good"*).
* **Why we use Lemmatization:** Preserves valid English dictionary terms essential for clean MCQ question stems.

### 6. Part-of-Speech (POS) Tagging
* **What it is:** Assigning grammatical category tags to each token (Noun, Proper Noun, Verb, Adjective, Adverb) based on word definition and context.
* **How it helps MCQs:** Core educational concepts are overwhelmingly **Nouns (`NN`, `NNS`)** or **Proper Nouns (`NNP`, `NNPS`)**. Identifying them provides prime candidate words to be blanked out for fill-in-the-blank or MCQ answer keys.

### 7. Named Entity Recognition (NER)
* **What it is:** Locating and classifying real-world entities mentioned in text into predefined categories:
  * `PERSON` (*Alan Turing*)
  * `DATE` (*1950*)
  * `ORG` (*University of Manchester*)
  * `GPE` / `LOC` (*London, Mars*)
* **How it helps MCQs:** Named entities make the most objective, fact-based questions in educational assessments (e.g., *"In what year did Alan Turing publish his seminal paper?"*). They also provide categories for generating realistic distractors in Phase 3.

### 8. TF-IDF (Term Frequency - Inverse Document Frequency)
* **Formula:**
  $$\text{TF}(t, d) = \frac{\text{Count of term } t \text{ in document } d}{\text{Total terms in } d}$$
  $$\text{IDF}(t, D) = \log\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$
  $$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)$$
* **Intuition:** A term is important if it appears frequently in the current section ($\text{TF}$) but rarely across the entire corpus ($\text{IDF}$).
* **Our Enhancement:** We use Scikit-learn's `TfidfVectorizer` configured with `ngram_range=(1, 2)`. This captures both single technical words (*"intelligence"*) and key multi-word scientific phrases (*"machine learning"*, *"neural networks"*). We aggregate sentence TF-IDF across the document to prioritize prominent concepts.

### 9. POS-Based Keyword Extraction vs. TF-IDF
* **TF-IDF:** Statistical method. High scores for terms mathematically distinctive in the text.
* **POS Extraction:** Linguistic rule-based method. Extracts noun chunks and phrases matching grammatical patterns like `Adjective* + Noun+`.
* **Comparison Metric:** We compute **Jaccard Similarity** between both keyword sets:
  $$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$
  This provides a hybrid perspective showing terms agreed upon by both statistical frequency and grammatical importance.

### 10. Important Sentence Selection Formula
We rank candidate sentences using a multi-factor composite heuristic:
$$\text{Score}(S) = \left( 0.40 \cdot \text{TF-IDF}_{\text{norm}}(S) + 0.40 \cdot \text{KW-Density}(S) + 0.20 \cdot \text{NER-Bonus}(S) \right) \times \text{LengthPenalty}(S)$$
* **$\text{TF-IDF}_{\text{norm}}(S)$:** Summed TF-IDF weights normalized by logarithm of word count.
* **$\text{KW-Density}(S)$:** Fraction of top extracted keywords present in the sentence.
* **$\text{NER-Bonus}(S)$:** Boost for sentences containing verified named entities.
* **$\text{LengthPenalty}(S)$:** Ideal educational sentences have 10–35 words. Fragment sentences (< 5 words) or runaway text (> 60 words) receive a penalty factor.
* **Deduplication:** We calculate pairwise token overlap (Jaccard) to prevent near-identical sentences from occupying top ranks.

---

## 9. SciQ Dataset Details

The **SciQ dataset** (Allen Institute for AI) contains 13,679 crowdsourced science exam questions covering Biology, Chemistry, Earth Science, and Physics.

* **Splits:**
  * Training: 11,679 records
  * Validation: 1,000 records
  * Test: 1,000 records
* **Columns:**
  1. `question`: The multiple-choice question stem.
  2. `correct_answer`: The true answer string.
  3. `distractor1`: First incorrect option.
  4. `distractor2`: Second incorrect option.
  5. `distractor3`: Third incorrect option.
  6. `support`: Passage explaining the scientific principle.
* **Split Preservation:** Validation and test splits are strictly isolated in `dataset/processed/` and are never combined with training data.

---

## 10. Phase 2: Transformer-Based Question Generation

### 10.1 What is T5?
**T5 (Text-to-Text Transfer Transformer)**, developed by Google Research (Raffel et al., 2020), unifies all natural language processing tasks into a shared text-to-text paradigm. Instead of predicting isolated class logits or numbers, every NLP task—whether summarization, translation, classification, or question generation—is cast as taking text as input and generating new text as output.

In QuizGen AI Phase 2, we cast Question Generation (QG) as a text-to-text sequence-to-sequence problem:
- **Input Text:** `"generate question: context: {passage} answer: {target_keyword}"`
- **Output Target:** `"{question}"`

We utilize **T5-small** (`google-t5/t5-small`, 60.5M parameters) as our base foundation, with a modular configuration that enables switching to `google/flan-t5-small` or larger checkpoints without changing pipeline logic.

### 10.2 What is an Encoder-Decoder Transformer?
Unlike decoder-only architectures (e.g. GPT) or encoder-only models (e.g. BERT), T5 is a classic **Encoder-Decoder (Seq2Seq)** Transformer:
1. **The Encoder (Bidirectional):** Reads the entire context passage and answer simultaneously. Tokens attend to both previous and future tokens using bidirectional self-attention to build rich contextual embeddings.
2. **Cross-Attention Bridge:** Connects the encoder's representations directly to each decoder block.
3. **The Decoder (Autoregressive & Causal):** Generates the question one token at a time from left to right. It uses masked causal self-attention (preventing tokens from attending to future tokens) combined with cross-attention over the encoder's output representations.

```
Input Prompt ──────► [ Encoder (Bidirectional) ]
                             │
                             ▼ (Cross-Attention)
Target Tokens ─────► [ Decoder (Autoregressive) ] ─────► Generated Question
```

### 10.3 How Tokenization Works
T5 uses **SentencePiece subword tokenization** with a fixed vocabulary of 32,100 tokens:
- **Subword Splitting:** Common words remain whole (e.g., `"photosynthesis"`), while rare or out-of-vocabulary words are broken into subwords (e.g., `"_photo"`, `"synthesis"`), completely eliminating out-of-vocabulary (OOV) errors.
- **Prefix Space (` `):** SentencePiece uses the unicode character ` ` to denote word boundaries.
- **Special Tokens:** Includes `</s>` (end-of-sequence, token ID `1`) and `<pad>` (padding token, ID `0`).
- **Label Padding Masking (`-100`):** In PyTorch's `CrossEntropyLoss`, the parameter `ignore_index=-100` is active by default. During tokenization, all `<pad>` tokens in target question labels are replaced with `-100`. This ensures backpropagation calculates loss and updates gradients **strictly over genuine question tokens**, without penalizing the model for padding.

### 10.4 How Training Data is Prepared
We use the official **AllenAI SciQ** dataset. The preparation pipeline (`QuestionDataPreparator`):
1. **Field Validation:** Filters out records with empty strings, `None`, or missing context (`support`), answer (`correct_answer`), or question (`question`). (In raw SciQ, ~11% of questions lack a supporting passage; these are removed because QuizGen AI strictly generates context-grounded questions).
2. **Deduplication:** Removes redundant input-target pairs.
3. **Prompt Formatting:** Formats each sample as:
   ```
   generate question: context: {support} answer: {correct_answer}
   ```
4. **Split Preservation (Zero Leakage):**
   - **Train:** 11,679 initial ➔ **10,480 valid records** retained.
   - **Validation:** 1,000 initial ➔ **887 valid records** retained.
   - **Test:** 1,000 initial ➔ **884 valid records** retained.

### 10.5 Loss Function & Optimization
T5 question generation is trained using **Sequence-to-Sequence Cross-Entropy Loss** with Maximum Likelihood Estimation (MLE):
$$\mathcal{L}_{\theta} = - \sum_{t=1}^{|Y|} \log P_{\theta}(y_t \mid y_{<t}, X)$$
where:
- $X$ is the input prompt token sequence (context + answer).
- $Y = (y_1, y_2, \dots, y_T)$ is the target question token sequence.
- $P_{\theta}(y_t \mid y_{<t}, X)$ is the softmax probability of generating token $y_t$ given previous tokens $y_{<t}$ and encoded input $X$.
- Positions with label $y_t = -100$ are masked out and contribute zero loss.

**Optimizer & Hyperparameters:**
- **Optimizer:** AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay $=0.01$).
- **Learning Rate:** $5 \times 10^{-4}$ ($0.0005$), recommended for T5 fine-tuning.
- **Scheduler:** Linear warmup over 5% of training steps followed by linear decay.
- **Gradient Accumulation:** Accumulates gradients across 2 mini-batches before stepping, effectively doubling batch size while maintaining low VRAM overhead.
- **Mixed Precision:** Automatic FP16 / BF16 mixed precision acceleration on CUDA GPUs.

### 10.6 Quantitative Metrics & Their Limitations
We evaluate the model on the held-out SciQ test split (884 records) using:
- **BLEU (SacreBLEU):** Measures geometric precision of 1-gram to 4-gram matches between generated questions and reference questions, with a brevity penalty.
- **ROUGE-1 / ROUGE-2 / ROUGE-L:** Measures unigram recall/F1, bigram structure, and Longest Common Subsequence (LCS) sentence order fidelity.
- **Exact Match (EM):** Diagnostic measuring the percentage of generated questions matching the reference question verbatim.

> [!IMPORTANT] Critical Viva Discussion: Limitations of BLEU & ROUGE
> In an academic defense / viva, never claim BLEU or ROUGE alone prove question quality:
> 1. **Paraphrase Penalization:** Natural language allows multiple grammatically correct and scientifically valid ways to ask about the same concept. For example, if the reference question is *"What is the function of mitochondria?"* and the model generates *"Which organelle produces cellular energy?"*, BLEU drops to near **0.0** despite the generated question being superior.
> 2. **Single-Reference Bias:** Machine translation typically uses 4+ human references per sentence to balance stylistic variance. SciQ provides only a single reference question per passage.
> 3. **The True Benchmark:** A high-quality MCQ question must be:
>    - **Answerable:** Can a student answer it strictly using the passage?
>    - **Target-Specific:** Does it specifically assess the intended answer?
>    - **Grammatically Sound:** Does it have an interrogative starter and end with `?`?

---

## 11. How to Run Phase 2

### 11.1 Preparing the Dataset
```bash
python -c "from src.question_generation.data_preparation import QuestionDataPreparator; QuestionDataPreparator().prepare_and_save_all()"
```

### 11.2 Running Training
**Local Smoke Test (Verify end-to-end execution on CPU in <90 seconds):**
```bash
python -m src.question_generation.train --smoke-test --epochs 1
```

**Full Fine-Tuning (Using training_config.yaml):**
```bash
python -m src.question_generation.train --config configs/training_config.yaml
```

**Google Colab GPU Training:**
Open `notebooks/05_t5_fine_tuning.ipynb` in Google Colab, set runtime to **T4 GPU**, and run all cells.

### 11.3 Running Benchmark Evaluation
```bash
# Evaluate on 20 test samples
python -m src.question_generation.evaluate --samples 20 --beams 4

# Evaluate on all 884 official SciQ test samples
python -m src.question_generation.evaluate --beams 4
```
Results and sample predictions are saved to `outputs/evaluation/evaluation_report.md` and `outputs/evaluation/evaluation_metrics.json`.

### 11.4 Running Inference Programmatically
```python
from src.question_generation.inference import QuestionGenerator

generator = QuestionGenerator()
result = generator.generate(
    context="Machine learning is a subset of artificial intelligence that enables computers to learn from data.",
    answer="Machine learning"
)

print(result.to_dict())
# Output:
# {
#   "context": "Machine learning is a subset of artificial intelligence...",
#   "answer": "Machine learning",
#   "generated_question": "What is a subset of artificial intelligence that enables computers to learn from data?",
#   "status": "success",
#   "metadata": {"model": "T5ForConditionalGeneration", "num_beams": 4, ...}
# }
```

---

## 12. Integration with Phase 1

The module `src/question_generation/integration.py` provides a direct bridge between Phase 1 and Phase 2:
1. **Input:** Ingests the Phase 1 structured JSON output (`important_sentences`, `keywords`, `entities`).
2. **Linguistic Pairing:** Matches each salient sentence with candidate answers that lexically occur inside it, prioritizing NER entities (`PERSON`, `ORG`, `GPE`, `PRODUCT`) and high-salience TF-IDF keywords.
3. **Generation:** Passes the paired `(context, answer)` into `QuestionGenerator`.
4. **Structured MCQ Stem:** Returns clean JSON ready for Phase 3 distractor attachment:

```python
from src.question_generation.integration import Phase1Phase2Integrator
from src.pipeline import QuizGenNLPPipeline

# 1. Run Phase 1
pipeline = QuizGenNLPPipeline()
phase1_output = pipeline.process_file("sample_lecture_notes.pdf")

# 2. Bridge to Phase 2
integrator = Phase1Phase2Integrator()
phase2_output = integrator.generate_from_phase1_output(phase1_output)
print(f"Generated {phase2_output['total_questions_generated']} questions.")
```

---

## 13. Phase 3: Answer Extraction, Distractor Generation & MCQ Validation

### 13.1 Objective
Phase 3 transforms the question stems generated in Phase 2 into pedagogically complete, fully validated **Multiple-Choice Questions (MCQs)**:
1. **Meaningful Question:** Context-grounded inquiry.
2. **One Verified Correct Answer:** Strictly extracted and grounded in the source passage.
3. **Three Plausible Distractors:** Contextually related foils generated via WordNet co-hyponyms and Sentence Transformers (`all-MiniLM-L6-v2`).
4. **Four Unique Options:** Shuffled randomly to eliminate positional bias.
5. **Contextual Explanation:** Text-grounded justification for educational feedback.
6. **Difficulty Classification:** Objective rule-based difficulty score (Easy, Medium, Hard).
7. **Validation Status:** Multi-tier structural, lexical, and grounding audit.

```
                        Phase 3 MCQ Construction Architecture
                                         │
        ┌────────────────────────────────┼────────────────────────────────┐
        ▼                                ▼                                ▼
[ Answer Extraction ]         [ Distractor Generation ]       [ Difficulty Classifier ]
• spaCy Noun Chunks           • WordNet Co-hyponyms           • Question Length
• Named Entities (NER)        • Document Concepts (spaCy)     • Context Overlap %
• POS Nouns / Keywords        • Sentence Transformers         • Inquiry Patterns
• Context Grounding Check       (all-MiniLM-L6-v2)            • Multi-clause Complexity
        │                                │                                │
        └────────────────────────────────┼────────────────────────────────┘
                                         ▼
                             [ Option Assembly & Shuffle ]
                             • 1 Correct + 3 Foils (Unique)
                                         │
                                         ▼
                             [ Explanation Synthesis ]
                                         │
                                         ▼
                               [ MCQ Validation Audit ]
                               • Structural Integrity
                               • Answer Grounding
                               • Distractor Plausibility
                                         │
                                         ▼
                              Validated MCQ JSON Output
```

### 13.2 Module 1: Correct Answer Extraction (`src/mcq_generation/answer_extractor.py`)
- **Candidate Extraction:** Extracts candidate answers directly from the context using spaCy noun chunks (`doc.noun_chunks`), named entities (`doc.ents`), POS nouns/proper nouns, and Phase 1 TF-IDF keywords.
- **Normalization:** Cleans leading/trailing determiners (e.g. `"the chloroplast"` ➔ `"chloroplast"`), strips punctuation, and normalizes whitespace.
- **Strict Context Grounding:** Verifies exact word boundary matches, token subsets, or morphological variants in the context. Rejects hallucinated or unsupported answers.
- **Tautology Guardrail:** Rejects questions where the question stem is identical to the target answer.

### 13.3 Module 2: Distractor Generation (`src/mcq_generation/distractor_generator.py`)
Generates three plausible incorrect choices (foils) using multi-tier hybrid NLP:
1. **WordNet Co-hyponyms:** Sister terms that share the exact same ontological hypernym (e.g., `chloroplast` ➔ hypernym `plastid` ➔ co-hyponyms: `chromoplast`, `leucoplast`, `amyloplast`).
2. **Document-Level Concepts:** High-salience technical noun phrases extracted from the document using spaCy.
3. **Deep Semantic Filtering with Sentence Transformers:**
   - Embeds candidate options and the query representation (`{question} {answer}`) using `sentence-transformers/all-MiniLM-L6-v2`.
   - **Synonym Ceiling Filter (`similarity > 0.88`):** Rejects near-identical terms or WordNet synonyms that could create ambiguous double-correct choices.
   - **Relevance Floor Filter (`similarity < 0.20`):** Rejects completely unrelated, trivial, or arbitrary terms.
   - **Context Affirmation Check:** Rejects candidates that appear in the context in a way that would make them valid answers to the question.
   - **Semantic Ranking:** Ranks candidates by proximity to the optimal pedagogical sweet spot ($0.55$ cosine similarity) with a preference for co-hyponyms.
   - **Fail-Safe:** If 3 valid distractors cannot be found, returns `status="insufficient_distractors"` rather than fabricating random options.

### 13.4 Module 3: Difficulty Classification (`src/mcq_generation/difficulty_classifier.py`)
Classifies MCQs into three pedagogical tiers using quantifiable features:
- **Easy:** Direct factual or definition-based inquiries (e.g., `"What is..."`, `"Which organelle..."`), high direct lexical context overlap ($>65\%$), short sentence length ($<15$ words), and single-token answers.
- **Medium:** Functional or process-oriented inquiries (e.g., `"How does..."`, `"Why is..."`, `"What role does..."`), moderate context overlap ($35\% - 65\%$), and moderate sentence length ($15 - 22$ words).
- **Hard:** Multi-clause comparative reasoning inquiries, mechanism questions (e.g., `"Under what conditions..."`), low direct lexical overlap ($<35\%$), long sentences ($>22$ words), and high technical term density.

### 13.5 Module 4: MCQ Validation (`src/mcq_generation/mcq_validator.py`)
Executes an explicit validation audit across four dimensions:
1. **Structural Checks:** Question is non-empty ($\ge 8$ chars), exactly 4 options exist, all options are unique, and the correct answer is present.
2. **Grounding Checks:** Correct answer is explicitly supported by the context passage and not trivially leaked in the question stem.
3. **Distractor Checks:** Exactly 3 non-empty distractors, mutually distinct, not WordNet synonyms of the answer, and semantically plausible.
4. **Linguistic Checks:** Interrogative starter prefix, ending question mark `?`, and lexical grounding in context.
- Returns `is_valid: bool`, `validation_score: float` (0.0 to 1.0), `errors: List[str]`, and `warnings: List[str]`.

### 13.6 End-to-End MCQ Construction Example
```python
from src.mcq_generation.mcq_builder import MCQBuilder

builder = MCQBuilder()
mcq = builder.construct_mcq(
    question="What is a subset of artificial intelligence that enables computer systems to learn from data?",
    context="Machine learning is a subset of artificial intelligence that enables computer systems to learn from data.",
    intended_answer="Machine learning"
)

print(mcq.to_minimal_dict())
```

**Output:**
```json
{
  "question": "What is a subset of artificial intelligence that enables computer systems to learn from data?",
  "options": [
    "Computer Systems",
    "Artificial Intelligence",
    "Classification",
    "Machine learning"
  ],
  "correct_answer": "Machine learning",
  "difficulty": "Easy",
  "explanation": "Correct answer is 'Machine learning'. As stated in the source text: \"Machine learning is a subset of artificial intelligence that enables computer systems to learn from data.\"",
  "status": "validated"
}
```

---

## 14. Phase 4 Integration Instructions

In **Phase 4 (Interactive Web Application & Teacher Dashboard)**:
1. **FastAPI Backend:** Expose an API endpoint `/api/generate-mcqs` accepting document uploads (`.pdf`, `.docx`, `.pptx`, `.txt`) and returning structured validated MCQs.
2. **Interactive Streamlit / React Frontend:**
   - Document upload widget with processing status indicator.
   - Interactive quiz preview with difficulty filters (Easy/Medium/Hard).
   - Editable question stems and options for teacher oversight.
   - One-click export to **Moodle XML**, **Google Forms CSV**, and **Printable PDF Answer Sheets**.

---

## 15. Verification & Test Summary

The full test suite consists of **74 comprehensive unit tests** across Phase 1, Phase 2, and Phase 3:
```bash
pytest tests/
```

Results:
```
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.2.0, pluggy-1.7.0
rootdir: QuizGen-AI
collected 74 items

tests\test_answer_extractor.py .....                                     [  6%]
tests\test_data_preparation.py .....                                     [ 13%]
tests\test_dataset_loader.py .....                                       [ 20%]
tests\test_difficulty_classifier.py ....                                 [ 25%]
tests\test_distractor_generator.py ......                                [ 33%]
tests\test_extractor.py .......                                          [ 43%]
tests\test_inference.py ........                                         [ 54%]
tests\test_integration.py ....                                           [ 59%]
tests\test_mcq_builder.py ...                                            [ 63%]
tests\test_mcq_validator.py ......                                       [ 71%]
tests\test_model_loader.py ...                                           [ 75%]
tests\test_pipeline.py .....                                             [ 82%]
tests\test_preprocessing.py .........                                    [ 94%]
tests\test_tokenizer.py ....                                             [100%]

============================= 74 passed in 31.76s =============================
```

---

## 16. Full-Stack Web Application (FastAPI Backend + Next.js Frontend)

QuizGen AI includes a production-ready web application integrating all four locally trained Seq2Seq models (`flan-t5-base` default, `t5-base`, `t5-small`, `bart-base` via `models/bart_base_sciq_rerun/best_model`) with the Phase 1–3 NLP & MCQ validation pipeline.

### Architecture Summary
- **`backend/` (FastAPI + PyTorch + Transformers):**
  - Lazy on-demand local checkpoint loading (`local_files_only=True`, single active model in memory by default, automatic CPU/CUDA detection).
  - Secure multipart document validation (extension, size limit, PDF/Office/TXT signature verification, path-traversal blocking, guaranteed temp-file cleanup).
  - Async-safe generation pipeline running chunked NLP extraction, Transformer question generation (`torch.inference_mode()`), 3 semantic distractors, and strict 4-option validation in worker threads with timeout protection.
  - Answer-safe quiz session endpoints (`GET /quizzes/{id}` hides answers until `POST /quizzes/{id}/submit`).
- **`frontend/` (Next.js 15 + React 19 + TypeScript + Tailwind CSS + shadcn/ui + TanStack Query):**
  - Responsive light/dark UI across `/`, `/generate`, `/quiz/[quizId]`, and `/results/[quizId]`.
  - Centralized Axios API client (`NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api/v1`) with Zod + React Hook Form validation and Sonner toasts.

### Model Checkpoints Configuration
| Model ID | Default | Local Checkpoint Path |
|---|---|---|
| `flan-t5-base` | Yes | `models/flan_t5_base_sciq/best_model` |
| `t5-base` | No | `models/t5_base_sciq/best_model` |
| `t5-small` | No | `models/t5_sciq_finetuned/best_model` |
| `bart-base` | No | `models/bart_base_sciq_rerun/best_model` |

### Local Setup & Running on Windows PowerShell

#### 1. Backend Setup & Startup (Terminal 1)
```powershell
# From repository root: QuizGen-AI\
python --version   # Python 3.10+ (tested on 3.11.9)
python -m pip install -r backend\requirements.txt

# Optional: configure backend environment
Copy-Item backend\.env.example backend\.env -ErrorAction SilentlyContinue

# Start FastAPI server (watch backend and src only so frontend/.next is ignored)
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload --reload-dir backend --reload-dir src
```

#### 2. Frontend Setup & Startup (Terminal 2)
```powershell
# From repository root: QuizGen-AI\
node --version     # Node.js 18+ (tested on v24.14.1)
Set-Location frontend
npm install

# Ensure NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api/v1 is set in .env.local
Copy-Item .env.example .env.local -ErrorAction SilentlyContinue

# Start Next.js development server
npm run dev
```
Open `http://localhost:3000` in your browser.

### Environment Variables
- **Backend (`backend/.env.example`):** `QUIZGEN_DEFAULT_MODEL`, `QUIZGEN_MAX_UPLOAD_SIZE_MB`, `QUIZGEN_GENERATION_TIMEOUT_SECONDS`, `QUIZGEN_MAX_QUESTIONS_LIMIT`, `QUIZGEN_KEEP_SINGLE_MODEL_LOADED`, `QUIZGEN_CORS_ORIGINS`
- **Frontend (`frontend/.env.example`):** `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api/v1`

### API Endpoints (`/api/v1`)
- `GET /api/v1/health` — Backend status, compute device (`cpu`/`cuda`), available & loaded model info
- `GET /api/v1/models` — Registered models with availability & loaded status
- `GET /api/v1/models/{model_id}/status` — Single model availability & loaded status
- `POST /api/v1/documents/upload` — Upload `.pdf`, `.docx`, `.pptx`, or `.txt` for validation & extraction
- `POST /api/v1/generate` — Generate validated 4-option MCQs from uploaded `document_id` or `raw_text`
- `GET /api/v1/quizzes/{quiz_id}` — Fetch quiz questions & options (without revealing answers)
- `POST /api/v1/quizzes/{quiz_id}/submit` — Submit answers, grade score/percentage, reveal answers & explanations
- `GET /api/v1/quizzes/{quiz_id}/results` — Retrieve graded submission details

### Running Full Test Suites
```powershell
# Backend + NLP/ML Python test suite (from repository root)
pytest -v

# Frontend Vitest, TypeScript check, and production build
Set-Location frontend
npm test
npx tsc --noEmit
npm run build
```

### Troubleshooting
- **Backend unavailable banner in frontend:** Confirm FastAPI is running on port `8000` and `frontend/.env.local` sets `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api/v1`.
- **NLTK WordNet warnings during tests:** Ensure local NLTK corpora (`wordnet`, `punkt`, `stopwords`) are installed (`python -c "import nltk; nltk.download('wordnet')"`).
- **Empty document error on scanned PDFs:** Scanned image-only PDFs require OCR (`pytesseract` + Tesseract binary); text-based PDFs extract cleanly via PyMuPDF.
- **Slow first generation:** Models load lazily on the first `/generate` request and are kept warm in memory until switched.




