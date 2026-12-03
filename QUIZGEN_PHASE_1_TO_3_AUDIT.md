# QuizGen AI — Phase Completion Audit

**Audit Date:** 2026-12-01  
**Workspace Audited:** `C:\Users\anshg\.gemini\antigravity\scratch\QuizGen-AI`  
**Audit Policy:** Strict read-only inspection of source code, datasets, saved model checkpoints, configs, notebooks, outputs, and safe runtime/test execution. No existing files were modified.

---

## 1. Project Overview

### Project Folder Structure
```text
QuizGen-AI/
├── configs/
│   └── training_config.yaml                  # Training & smoke-test hyperparameters
├── dataset/
│   ├── raw/
│   │   ├── sciq_{train,validation,test}.json # Official SciQ JSON splits (11,679 / 1,000 / 1,000)
│   │   └── {train,validation,test}.json      # Phase 1 synthetic fallback splits (60 / 8 / 8)
│   └── processed/
│       ├── {train,validation,test}.csv       # Phase 1 exported CSVs (60 / 8 / 8)
│       ├── dataset_summary.json              # Phase 1 EDA stats (reflects 60 / 8 / 8)
│       └── question_generation/
│           ├── {train,validation,test}_prepared.{json,csv} # Prepared T5 pairs (10,480 / 887 / 884)
│           └── preparation_summary.json
├── models/
│   └── question_generation/                  # Saved T5-small smoke-test checkpoint (1 epoch, 50 samples)
│       ├── config.json
│       ├── generation_config.json
│       ├── model.safetensors
│       ├── model_metadata.json
│       ├── tokenizer.json
│       └── tokenizer_config.json
├── notebooks/                                # 7 Jupyter notebooks (01–07; all unexecuted)
├── outputs/
│   ├── dataset_analysis/                     # 4 EDA PNG plots (from 60-row fallback train split)
│   ├── evaluation/
│   │   ├── evaluation_metrics.json           # Evaluated on 15 test samples only
│   │   ├── evaluation_report.md
│   │   └── generated_predictions.json
│   ├── extracted_text/                       # AI_Notes_extracted.txt, sample_lecture_notes_extracted.txt
│   ├── generated_mcqs/
│   │   └── sample_lecture_notes_mcqs.json    # 3 processed MCQs (1 validated, 2 rejected)
│   ├── processed_json/
│   │   └── sample_lecture_notes_processed.json
│   └── training_history.json                 # 1-epoch, 50-sample smoke-test log
├── src/
│   ├── config.py
│   ├── dataset_exploration.py                # Phase 1 SciQDatasetManager
│   ├── pipeline.py                           # Phase 1 QuizGenNLPPipeline
│   ├── document_processing/extractor.py      # Phase 1 DocumentExtractor
│   ├── nlp/
│   │   ├── preprocessing.py                  # Phase 1 NLPPreprocessor
│   │   ├── keyword_extractor.py              # Phase 1 TF-IDF & POS keyword extractors
│   │   └── sentence_extractor.py             # Phase 1 SentenceExtractor
│   ├── question_generation/
│   │   ├── dataset_loader.py                 # Phase 2 SciQDatasetLoader
│   │   ├── data_preparation.py               # Phase 2 QuestionDataPreparator
│   │   ├── tokenizer.py                      # Phase 2 QuestionTokenizer
│   │   ├── model_loader.py                   # Phase 2 load_qg_model / save_qg_model
│   │   ├── train.py                          # Phase 2 QuestionGenerationTrainer
│   │   ├── evaluate.py                       # Phase 2 QuestionGenerationEvaluator
│   │   ├── inference.py                      # Phase 2 QuestionGenerator
│   │   └── integration.py                    # Phase 1 -> Phase 2 Phase1Phase2Integrator
│   └── mcq_generation/
│       ├── answer_extractor.py               # Phase 3 AnswerExtractor
│       ├── distractor_generator.py           # Phase 3 DistractorGenerator
│       ├── difficulty_classifier.py          # Phase 3 DifficultyClassifier
│       ├── mcq_validator.py                  # Phase 3 MCQValidator
│       └── mcq_builder.py                    # Phase 3 MCQBuilder
├── tests/                                    # 14 pytest files (74 unit/integration tests total)
├── requirements.txt
├── sample_lecture_notes.pdf
└── README.md
```

### Runtime Environment Observed
- **OS / Python:** Windows, Python `3.11.9`
- **Hardware:** **CPU only** (`torch 2.15.0+cpu`, `torch.cuda.is_available() == False`) — no GPU available locally.
- **Core ML/NLP Packages Installed:** `transformers 5.22.1`, `datasets 5.1.0`, `spacy 3.8.18` (`en_core_web_sm` installed), `nltk 3.10.4`, `sentence-transformers 6.2.0`, `scikit-learn`, `pandas`, `numpy`, `PyMuPDF (fitz 2.1)`, `python-docx 1.2.0`, `python-pptx 1.0.2`, `sacrebleu 2.6.0`, `rouge_score`, `evaluate 0.4.6`, `accelerate 1.15.0`, `sentencepiece 0.2.3`, `PyYAML 6.0.3`.
- **Network / Cache Environment:** Restricted sandbox has no network access and blocks read access to `C:\Users\anshg\AppData\Roaming\nltk_data` (`Access is denied`). Running outside sandbox has local read access to cached `wordnet.zip`, `google-t5/t5-small`, and `sentence-transformers/all-MiniLM-L6-v2`.

---

## 2. Phase 1 Status

### A. Dataset (`SciQ`)

| Requirement | Relevant File & Function | Implementation Status | Test Result | Evidence |
|---|---|---|---|---|
| SciQ dataset integration & loading | `src/dataset_exploration.py`: `SciQDatasetManager.download_dataset()`, `_load_or_create_local_cache()` | **PARTIAL / FLAWED IN PHASE 1** (Official SciQ is loaded in Phase 2 `SciQDatasetLoader`, not in Phase 1 outputs) | **Not tested** (0 unit tests for `dataset_exploration.py`) | Phase 1 reads `dataset/raw/{split}.json` (not `sciq_{split}.json`) and fell back to `_generate_benchmark_sciq_split()`, producing 12 hardcoded base records repeated 5x in train. |
| Train / validation / test split handling | `src/dataset_exploration.py`: `SciQDatasetManager` | **PARTIAL** | **Not tested** | `dataset/raw/train.json` = 60 rows, `validation.json` = 8 rows, `test.json` = 8 rows; `dataset/processed/*.csv` = 60 / 8 / 8 instead of 11,679 / 1,000 / 1,000. |
| Required columns (`support`, `question`, `correct_answer`, `distractor1..3`) | `src/dataset_exploration.py`: `calculate_statistics()`, `save_processed_csvs()` | **IMPLEMENTED** | **Not tested** | All 6 columns exist in `dataset/processed/{train,validation,test}.csv` and `dataset_summary.json`. |
| Missing data handling | `src/dataset_exploration.py`: `check_missing_values()`, `save_processed_csvs()` | **PARTIAL** (Detection only; no filtering/removal) | **Not tested** | `check_missing_values()` counts nulls, but `save_processed_csvs()` writes all rows without dropping missing fields. |
| Duplicate or invalid record handling | `src/dataset_exploration.py`: `check_duplicate_questions()`, `save_processed_csvs()` | **PARTIAL / UNFILTERED** | **Not tested** | `dataset/processed/dataset_summary.json` reports `"duplicate_questions": {"train": 48}` out of 60 rows — duplicates were detected and left in `dataset/processed/train.csv`. |

### B. Document Extraction

| Requirement | Relevant File & Function | Implementation Status | Test Result | Evidence |
|---|---|---|---|---|
| PDF extraction (PyMuPDF) | `src/document_processing/extractor.py`: `DocumentExtractor._extract_pdf()` | **IMPLEMENTED** | **PASSED** (`test_extract_pdf` + live probe) | Extracted `sample_lecture_notes.pdf` (1 page, 1,049 chars, 133 words) cleanly. |
| DOCX extraction (`python-docx`) | `src/document_processing/extractor.py`: `DocumentExtractor._extract_docx()` | **IMPLEMENTED** | **PASSED** (`test_extract_docx` + live probe) | Extracts paragraphs and table rows; verified on generated `.docx` (46 chars). |
| PPTX extraction (`python-pptx`) | `src/document_processing/extractor.py`: `DocumentExtractor._extract_pptx()` | **IMPLEMENTED** | **PASSED** (`test_extract_pptx` + live probe) | Extracted `QuizGen_AI_5_Slide_Project_Proposal.pptx` (4 slides, 3,038 chars, 460 words). |
| TXT extraction | `src/document_processing/extractor.py`: `DocumentExtractor._extract_txt()` | **IMPLEMENTED** | **PASSED** (`test_extract_txt` + live probe) | Supports UTF-8, UTF-8-SIG, Latin-1, CP1252; verified on temp `.txt`. |
| OCR for scanned PDFs | `src/document_processing/extractor.py` | **NOT IMPLEMENTED** | **N/A** | Codebase search across `src/` found 0 references to `ocr`, `tesseract`, or image rendering fallback. Scanned image PDFs raise `EmptyDocumentError`. |

### C. NLP Preprocessing

| Requirement | Relevant File & Function | Implementation Status | Test Result | Evidence |
|---|---|---|---|---|
| Text cleaning | `src/nlp/preprocessing.py`: `NLPPreprocessor.clean_text()` | **IMPLEMENTED** | **PASSED** (2/2 cleaning tests) | NFKC normalization, quote/dash standardization, control-char stripping, compound hyphen preservation. |
| Sentence tokenization | `src/nlp/preprocessing.py`: `NLPPreprocessor.tokenize_sentences()` | **IMPLEMENTED** | **PASSED** (`test_sentence_tokenization`) | Uses `spaCy` `doc.sents` when available, with NLTK `sent_tokenize` & regex fallback. |
| Word tokenization | `src/nlp/preprocessing.py`: `NLPPreprocessor.tokenize_words()` | **IMPLEMENTED** | **PASSED** (`test_word_tokenization`) | Uses `nltk.word_tokenize()` with regex fallback. |
| Stopword handling | `src/nlp/preprocessing.py`: `NLPPreprocessor.remove_stopwords()` | **IMPLEMENTED** | **PASSED** (`test_stopword_removal_and_original_preservation`) | Filters NLTK English stopwords + punctuation tokens into `tokens_without_stopwords`. |
| Lemmatization | `src/nlp/preprocessing.py`: `NLPPreprocessor.lemmatize_tokens()` | **IMPLEMENTED** | **PASSED** (with `nltk_data` access; **FAILED** in restricted sandbox) | Uses `WordNetLemmatizer.lemmatize(t.lower())`. Failed in sandbox due to `LookupError: Resource 'wordnet' not found`. |
| POS tagging | `src/nlp/preprocessing.py`: `NLPPreprocessor.tag_pos()`, `categorize_pos()` | **IMPLEMENTED** | **PASSED** (`test_pos_tagging_and_categorization`) | Uses `nltk.pos_tag()` and categorizes into `nouns`, `proper_nouns`, `verbs`, `adjectives`, `adverbs`. |
| Named Entity Recognition (NER) | `src/nlp/preprocessing.py`: `NLPPreprocessor.extract_entities()` | **IMPLEMENTED** | **PASSED** (`test_named_entity_recognition`) | Uses `spaCy` `en_core_web_sm` `doc.ents` with deduplication. |
| Noun chunk extraction | `src/nlp/keyword_extractor.py`: `POSKeywordExtractor.extract_from_text()` | **PARTIAL** (Not in `NLPPreprocessor`; bypassed in default TF-IDF mode) | **PASSED** (`test_pos_keyword_extraction`) | `doc.noun_chunks` is implemented in `POSKeywordExtractor` only, while `QuizGenNLPPipeline` defaults to `keyword_method="tfidf"`. |
| TF-IDF keyword extraction | `src/nlp/keyword_extractor.py`: `TFIDFKeywordExtractor.extract_from_text()` | **IMPLEMENTED** | **PASSED** (`test_tfidf_keyword_extraction`) | Uses `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` over document sentences. |
| Important sentence extraction / ranking | `src/nlp/sentence_extractor.py`: `SentenceExtractor.extract_important_sentences()` | **IMPLEMENTED** | **PASSED** (with `nltk_data` access) | Scores sentences via 40% TF-IDF + 40% keyword coverage + 20% entity bonus, length multiplier, and Jaccard (>0.75) deduplication. |
| Original sentence preservation | `src/nlp/preprocessing.py`: `PreprocessedSentence.original`; `src/nlp/sentence_extractor.py`: `ImportantSentence.sentence` | **IMPLEMENTED** | **PASSED** | `PreprocessedSentence.original` and `ImportantSentence.sentence` retain verbatim original sentence strings. |

### D. Phase 1 Output

| Requirement | Relevant File & Function | Implementation Status | Test Result | Evidence |
|---|---|---|---|---|
| Structured JSON schema | `src/pipeline.py`: `QuizGenNLPPipeline.process_file()` (lines 146–159); `outputs/processed_json/sample_lecture_notes_processed.json` | **PARTIAL** | **PASSED** (`test_unified_pipeline_execution` with `nltk_data` access) | Valid JSON generated with `document_name`, `total_sentences`, `keywords`, `entities`, `important_sentences` (each with `sentence`, `score`, `keywords`), and `metadata`. **Missing from JSON:** `extracted_text` (saved separately to `outputs/extracted_text/*.txt`) and full list of `original_sentences` (only top-N `important_sentences` are kept). |

---

## 3. Phase 2 Status

### A. Model Setup

| Requirement | Relevant File & Function | Status | Evidence |
|---|---|---|---|
| `google-t5/t5-small` + HF Transformers + PyTorch | `src/config.py`, `src/question_generation/model_loader.py`: `load_qg_model()` | **IMPLEMENTED & VERIFIED** | `DEFAULT_BASE_MODEL = "google-t5/t5-small"`; loads `T5ForConditionalGeneration` (60,506,624 params) & `AutoTokenizer` (32,100 vocab / 32,128 config). |
| Pretrained base model availability | Local Hugging Face cache | **AVAILABLE LOCALLY** | Verified loading `google-t5/t5-small` with `local_files_only=True` during weight diff probe. |
| Tokenizer configuration | `src/question_generation/tokenizer.py`: `QuestionTokenizer` | **IMPLEMENTED & VERIFIED** | 4/4 tests in `tests/test_tokenizer.py` passed (`max_input_length=512`, `max_target_length=64`, padding, truncation, attention masks, `-100` label masking). |

### B. Training Dataset Preparation

| Requirement | Relevant File & Function | Status | Evidence |
|---|---|---|---|
| Supervised input/target construction | `src/question_generation/data_preparation.py`: `QuestionDataPreparator.format_input()`, `format_target()` | **IMPLEMENTED & VERIFIED** | Produces exact format `"generate question: context: {support} answer: {correct_answer}"` -> `"{question}"`. 5/5 tests passed. |
| Official SciQ loading | `src/question_generation/dataset_loader.py`: `SciQDatasetLoader.load_splits()` | **IMPLEMENTED & VERIFIED** | `dataset/raw/sciq_{train,validation,test}.json` contain `11,679` / `1,000` / `1,000` records. 5/5 tests passed. |
| Filtering missing/invalid & deduplication | `src/question_generation/data_preparation.py`: `prepare_split()`, `prepare_and_save_all()` | **IMPLEMENTED & EXECUTED** | `preparation_summary.json`: train `10,480` valid (1,198 missing/short, 1 dup), val `887` valid (113 missing/short), test `884` valid (116 missing/short). Saved to `dataset/processed/question_generation/`. |
| Train/val/test separation & data leakage | `src/question_generation/data_preparation.py`: `prepare_split()` | **PARTIAL** | Within-split deduplication works (`seen_inputs` reset per split), but cross-split deduplication is not performed: live probe found **11** `train∩val` and **6** `train∩test` identical questions in prepared splits (inherited from **12** `train∩val` and **7** `train∩test` overlaps in raw `allenai/sciq`). |

### C. Fine-Tuning (Four Completion Levels)

1. **Pretrained T5 loaded successfully:** **YES** (`google-t5/t5-small` loads locally; `tests/test_model_loader.py` 3/3 passed).
2. **Fine-tuning code implemented:** **YES**, with minor config mismatch — `src/question_generation/train.py` (`QuestionGenerationTrainer`, `TrainingConfig`, `Seq2SeqDataCollator`) implements dynamic padding, `AdamW` with weight decay, linear warmup/decay scheduler, gradient accumulation, gradient clipping, AMP on CUDA, validation loss evaluation, best-model checkpointing, and JSON loss logging. However, `early_stopping_patience: 2` in `configs/training_config.yaml` is **never parsed or implemented** in `train.py`, and **0 unit tests** exist for `train.py`.
3. **Fine-tuning actually executed:** **SMOKE TEST ONLY (NOT FULL TRAINING)** — `outputs/training_history.json` shows only **1 epoch on 50 training samples and 20 validation samples** on CPU (`"is_smoke_test": true`, `training_time_seconds: 89.13`, `train_loss: 2.1932`, `val_loss: 1.9333`). Full SciQ fine-tuning (10,480 train / 887 val, 3 epochs) has **NOT** been executed.
4. **Fine-tuned checkpoint successfully saved:** **SMOKE-TEST CHECKPOINT ONLY** — `models/question_generation/model.safetensors` exists and weight diff vs base `google-t5/t5-small` confirms weights changed (`shared` max diff `0.007080`, `enc_q` max diff `0.001003`), but `model_metadata.json` confirms it is the 1-epoch / 50-sample smoke-test checkpoint (`"is_smoke_test": true`).

### D. Inference

| Requirement | Relevant File & Function | Status | Inference Test Result | Evidence |
|---|---|---|---|---|
| Load checkpoint & run beam search (`model.eval()`, `torch.inference_mode()`) | `src/question_generation/inference.py`: `QuestionGenerator.generate()`, `generate_batch()` | **CODE IMPLEMENTED; OUTPUT QUALITY BROKEN DUE TO UNDER-TRAINED CHECKPOINT** | 8/8 unit tests in `test_inference.py` passed (only check `status == "success"` and `?` suffix); **live quality test FAILED semantically** | Live probe on saved checkpoint:<br>• `"Machine learning is a subset of AI..."` / `"Machine learning"` ➔ **`"True?"`**<br>• `"Photosynthesis..."` / `"chlorophyll"` ➔ **`"Answer:?"`**<br>• SciQ test #0 (`"oxidants"`) ➔ **`"Oxidants and Reductants Compounds that are capable of accepting electrons, such as O 2 or F2, are calledoxidants (or reducing agents) because they can oxidize other compounds?"`** |
| Empty / None / short input handling & deduplication | `src/question_generation/inference.py`: `generate()`, `generate_batch()` | **IMPLEMENTED & VERIFIED** | **PASSED** (`test_inference.py`) | Empty/None context & empty answer return `status="error"` cleanly; `_post_process_question()` appends `?` even to non-question fragments like `"True"`. |

### E. Evaluation

| Requirement | Relevant File & Function | Status | Execution / Evidence |
|---|---|---|---|
| BLEU, ROUGE-1/2/L, Exact Match & qualitative diagnostics | `src/question_generation/evaluate.py`: `QuestionGenerationEvaluator` | **IMPLEMENTED; EXECUTED ON 15/884 SAMPLES ONLY; 0 UNIT TESTS** | Uses `sacrebleu` and `rouge_score` directly (`evaluate` library unused). `outputs/evaluation/evaluation_metrics.json` (15 test samples): `bleu_score=19.18`, `rouge_1=35.07`, `rouge_2=23.52`, `rouge_l=32.26`, `exact_match=0.0%`, **`grammatical_validity_pct=0.0%`**, `context_relevance_pct=86.67%`. Inspected predictions in `evaluation_report.md` are fragments (`"True"`, `"Figure 29.7 Vertebrata"`) or verbatim passage copies, confirming the model cannot yet generate valid questions. |

---

## 4. Phase 3 Status

### A. Correct Answer Extraction

| Requirement | Relevant File & Function | Implementation Status | Integration Status | Test Result | Evidence |
|---|---|---|---|---|---|
| spaCy noun chunks, POS tagging, NER, keywords | `src/mcq_generation/answer_extractor.py`: `AnswerExtractor.extract_candidates_from_context()` | **IMPLEMENTED** | **INTEGRATED** into `MCQBuilder` | **PASSED** (5/5 in `test_answer_extractor.py`) | Extracts NER (excluding DATE/TIME/PERCENT/MONEY), `doc.noun_chunks`, `NOUN`/`PROPN` tokens, and `external_keywords`. |
| Context grounding verification | `AnswerExtractor.is_answer_grounded_in_context()`, `extract_and_validate_answer()` | **IMPLEMENTED** | **INTEGRATED** into `MCQBuilder` | **PASSED** | Validates exact normalized boundary match, token subset match, and morphological sub-match (`len>=4`); falls back to candidate match or rejects ungrounded answers. Guardrail at line 265 only blocks `q_norm == ans_norm` (does not reject partial leakage inside longer questions). |

### B. Distractor Generation

| Requirement | Relevant File & Function | Implementation Status | Integration Status | Test Result | Evidence |
|---|---|---|---|---|---|
| NLTK WordNet (synonyms, hypernyms, hyponyms, co-hyponyms) | `src/mcq_generation/distractor_generator.py`: `get_wordnet_cohyponyms()`, `get_wordnet_synonyms()` | **PARTIAL** | **INTEGRATED** into `MCQBuilder` | **PASSED** with `nltk_data` access; **FAILED** in sandbox (`LookupError`) | Generates **co-hyponyms** (via `syn.hypernyms()` ➔ `hypernym.hyponyms()`) and uses synonyms for exclusion. Does **not** expose/use direct hypernyms or direct hyponyms as separate candidate pools, and lacks exception handling if `wordnet` is missing. |
| spaCy noun phrases & entities | `get_spacy_document_candidates()` | **IMPLEMENTED** | **INTEGRATED** | **PASSED** | Extracts `doc.ents` and stopword-free `doc.noun_chunks` from `document_text or context`. |
| Sentence Transformers (`all-MiniLM-L6-v2`) & cosine ranking | `__init__()`, `compute_similarity()`, `filter_and_rank_candidates()` | **IMPLEMENTED** | **INTEGRATED** (verified loading locally in probe) | **PASSED** (`test_distractor_generator.py`) | Probe confirmed `embedding_model loaded?: True` (`all-MiniLM-L6-v2` cached locally). Ranks candidates by `abs(sim - 0.55) - (0.05 if wordnet)`. |
| Rejection of synonyms, duplicates & potentially correct answers | `filter_and_rank_candidates()` (lines 243–339) | **PARTIAL / HAS LOGIC GAPS** | **INTEGRATED** | **PASSED** unit tests; **FLAW OBSERVED IN LIVE PROBE & SAVED OUTPUT** | Filters WordNet synonyms, substrings of answer, `sim > 0.88`, `sim < 0.20`, and mutually overlapping distractors. **Flaws found:**<br>1. `q_norm` (line 246) is **unused**, so words appearing inside the question stem itself (e.g., `"Convolutional Neural Networks"` in `sample_lecture_notes_mcqs.json`) are NOT filtered out.<br>2. Check 3 (line 283) uses `elif` and still permits candidates verbatim in the same source sentence if `sim <= 0.88` (e.g., `"Artificial Intelligence"` and `"Computer Systems"` chosen as distractors for `"Machine learning"` in the standalone probe). |

### C. MCQ Validation

| Requirement | Relevant File & Function | Implementation Status | Integration Status | Test Result | Evidence |
|---|---|---|---|---|---|
| Structural, uniqueness, grounding & non-equivalence checks | `src/mcq_generation/mcq_validator.py`: `MCQValidator.validate_mcq()` | **PARTIAL** | **INTEGRATED** into `MCQBuilder` | **PASSED** (6/6 with `nltk_data`; **FAILED** in sandbox) | Enforces critical errors for: question `<8` chars, `!=4` options, duplicate/blank options, answer not in options, and answer not grounded in context. **Weaknesses:** WordNet synonym match (line 169) and answer appearing in `>=5`-word question (line 143) only emit **warnings**, not errors — so synonym distractors can still pass validation if score `>= 0.70`. No regeneration loop occurs when distractors fail; `MCQBuilder` simply returns `status="rejected"`. |

### D. Difficulty Classification

| Requirement | Relevant File & Function | Implementation Status | Integration Status | Test Result | Evidence |
|---|---|---|---|---|---|
| Easy / Medium / Hard classification | `src/mcq_generation/difficulty_classifier.py`: `DifficultyClassifier` | **IMPLEMENTED (Rule-Based)** | **INTEGRATED** into `MCQBuilder` | **PASSED** (4/4 in `test_difficulty_classifier.py`) | 100% **rule-based** heuristic scoring using regex patterns (`EASY_PATTERNS`, `MEDIUM_PATTERNS`, `HARD_PATTERNS`), word length, context lexical overlap %, multi-clause regex, and long-word (`>=9` chars) density. |

### E. Explanation Generation & F. Final MCQ Output

| Requirement | Relevant File & Function | Implementation Status | Integration Status | Test Result | Evidence |
|---|---|---|---|---|---|
| Grounded explanation synthesis | `src/mcq_generation/mcq_builder.py`: `MCQBuilder.generate_explanation()` | **IMPLEMENTED** | **INTEGRATED** | **PASSED** (`test_mcq_builder.py`) | Template wrapping the context sentence containing `answer`: `"Correct answer is '{answer}'. As stated in the source text: \"{core_explanation}\""`. |
| Final structured JSON & safe option shuffling | `src/mcq_generation/mcq_builder.py`: `CompleteMCQ`, `MCQBuilder.construct_mcq()` | **IMPLEMENTED** | **INTEGRATED** | **PASSED** (with `nltk_data`; **FAILED** in sandbox) | Shuffles `options` via `random.shuffle()` and sets `correct_option_index = options.index(correct_ans)` afterward. Produces all required fields (`question`, `options`, `correct_answer`, `difficulty`, `explanation`, `status`, `source_context`, etc.). |

---

## 5. Cross-Phase Integration

### Actual Traced Pipeline Flow
```text
Document Upload (PDF/DOCX/PPTX/TXT)
  ➔ DocumentExtractor.extract()                           [WORKS on sample_lecture_notes.pdf & Proposal.pptx]
  ➔ NLPPreprocessor.process_text()                        [WORKS when NLTK wordnet accessible; FAILS in sandbox]
  ➔ KeywordExtractor / SentenceExtractor                  [WORKS; preserves original sentences]
  ➔ Phase1Phase2Integrator.generate_from_phase1_output()  [CONNECTED, BUT drops document_text & keywords from return dict]
  ➔ QuestionGenerator.generate() (T5-small checkpoint)    [BREAKS QUALITY: outputs "True?", "Answer:?", or sentence fragments]
  ➔ AnswerExtractor.extract_and_validate_answer()         [WORKS]
  ➔ DistractorGenerator.generate_distractors()            [WORKS if document_text supplied; fails to filter question-stem tokens]
  ➔ DifficultyClassifier + MCQBuilder.generate_explanation() [WORKS]
  ➔ MCQValidator.validate_mcq()                           [WORKS; rejects bad Phase 2 outputs ("True?")]
  ➔ Final MCQ JSON                                        [LIVE E2E PROBE: 0/3 validated MCQs; pre-saved JSON: 1/3 weak MCQ]
```

### Working vs Broken / Missing Connections
1. **No single Phase 1 ➔ Phase 2 ➔ Phase 3 orchestrator in `src/`:** `src/pipeline.py` covers Phase 1 only; `src/question_generation/integration.py` covers Phase 1 ➔ Phase 2 (`process_document_end_to_end`); `src/mcq_generation/mcq_builder.py` covers Phase 2 dict ➔ Phase 3 (`process_phase2_output`). Nothing in `src/` runs Phases 1–3 in one call.
2. **Data loss across Phase 2 ➔ Phase 3 handoff (`integration.py` lines 180–185):** `Phase1Phase2Integrator.generate_from_phase1_output()` returns `{"document_name", "total_questions_generated", "questions", "status"}` and discards both Phase 1 `keywords` and the full extracted text. Thus `MCQBuilder.process_phase2_output(phase2_output)` receives `document_text=None` and `phase1_keywords=None` by default, starving `DistractorGenerator` of document-wide candidate concepts (causing `insufficient_distractors` in our E2E probe on `sample_lecture_notes.pdf`).
3. **End-to-End Runtime Failure Caused by Phase 2 Smoke-Test Weights:** In our live read-only E2E run on `sample_lecture_notes.pdf`:
   - Q1 (`answer="computer"`): Generated `"Convolutional neural networks are specifically engineered for visual imagery analysis?"` ➔ **Rejected** (`Only 2 valid distractors met the strict semantic and grounding criteria`).
   - Q2 (`answer="Intelligence"`): Generated `"True?"` ➔ **Rejected** (`Question stem is empty or too short (< 8 characters)`).
   - Q3 (`answer="learning"`): Generated `"True?"` ➔ **Rejected** (`Question stem is empty or too short (< 8 characters)`).
   - **Standalone Phase 3 Check (with clean human question):** Passed and produced a `validated` MCQ for `"Machine learning"`, proving Phase 3 works independently when given a valid question and broader `document_text`, even though distractor candidates (`"Artificial Intelligence"`, `"Computer Systems"`) still came from the context sentence.
4. **Unused/Disconnected Modules & Configs:**
   - `src/dataset_exploration.py` is disconnected from `src/question_generation/dataset_loader.py` (Phase 1 reads/writes 60-row fallback files, Phase 2 downloads/caches 11,679-row `sciq_*.json`).
   - `early_stopping_patience: 2` in `configs/training_config.yaml` is unused in `src/question_generation/train.py`.
   - `evaluate` library in `requirements.txt` is unused in `src/question_generation/evaluate.py`.
   - `q_norm` in `src/mcq_generation/distractor_generator.py` line 246 is computed and unused.
   - `notebooks/01`–`07` all have `executed_cells = 0`.

---

## 6. Test Results

| Run Environment | Total Tests | Passed | Failed | Skipped | Not Covered by Existing Tests |
|---|---:|---:|---:|---:|---|
| **Unrestricted local environment** (with access to `C:\Users\anshg\AppData\Roaming\nltk_data`) | **74** | **74** | **0** | **0** | `src/dataset_exploration.py`, `src/question_generation/train.py`, `src/question_generation/evaluate.py` (0 tests exist for these 3 modules) |
| **Restricted sandbox environment** (blocked from reading `C:\Users\anshg\AppData\Roaming\nltk_data`) | **74** | **57** | **17** | **0** | Same 3 untested modules above |

- **Reason for 17 sandbox failures:** `LookupError: Resource 'wordnet' not found` when `C:\Users\anshg\AppData\Roaming\nltk_data` is outside sandbox permissions (NLTK cannot fetch online without network either). Failed tests in sandbox: `test_distractor_generator.py` (4), `test_mcq_builder.py` (2), `test_mcq_validator.py` (6), `test_pipeline.py` (2), `test_preprocessing.py` (3).
- **Important Caveat on Passing Tests:**
  - `tests/test_integration.py` (4/4) uses `MagicMock` (`MockedT5`), so it never tests real T5 question quality.
  - `tests/test_inference.py::test_inference_valid_input` only asserts `len(generated_question) > 0` and `endswith("?")`, so degenerate outputs like `"True?"` still pass the unit test.
  - `tests/test_distractor_generator.py::test_mocked_semantic_similarity_ranking` mocks `compute_similarity` and `get_wordnet_synonyms` (though the other 5 tests in that file use the real `DistractorGenerator` + `all-MiniLM-L6-v2`).

---

## 7. Final Completion Summary

| Phase | Completed | Partially Completed | Not Completed | Verification |
|---|---|---|---|---|
| **Phase 1** | Document extractors (PDF, DOCX, PPTX, TXT), NLP cleaning, sentence/word tokenization, stopwords, lemmatization, POS, NER, TF-IDF keywords, important sentence extraction & ranking | Phase 1 SciQ dataset exploration/export (`dataset_exploration.py` outputs 60/8/8 synthetic data with 48 duplicates instead of 11,679/1,000/1,000), Phase 1 JSON schema (missing `extracted_text` & full `original_sentences`), noun chunks not used in default pipeline | OCR for scanned PDFs; unit tests for `dataset_exploration.py` | **PARTIALLY COMPLETED** — Verified 21/21 Phase 1 tests pass (with `nltk_data`) & live PDF/DOCX/PPTX/TXT extraction works; dataset exploration CSVs & OCR remain incomplete |
| **Phase 2** | Official SciQ loading (`sciq_*.json`), T5 supervised data preparation (`10,480 / 887 / 884`), `QuestionTokenizer`, `model_loader.py`, training script (`train.py`), evaluation code (`evaluate.py`), inference wrapper (`inference.py`) | Model checkpoint (`is_smoke_test: true`, 1 epoch / 50 samples), evaluation run (15/884 samples, `0.0%` grammatical validity), cross-split leak check (`11` train∩val, `6` train∩test), `early_stopping_patience` config unused | Full GPU fine-tuning on SciQ (`10,480` samples, 3+ epochs), full 884-sample test evaluation of trained model, unit tests for `train.py` & `evaluate.py` | **PARTIALLY COMPLETED** — Code & 29/29 unit tests pass, but model is **not actually fine-tuned** beyond a 50-sample smoke test and generates `"True?"` / `"Answer:?"` in live inference |
| **Phase 3** | `AnswerExtractor` (NER/POS/chunks/keywords + grounding), `DifficultyClassifier` (rule-based), `MCQBuilder` (shuffling, grounded explanation, JSON schema) | WordNet integration (co-hyponyms only; unhandled `LookupError` if missing), distractor filtering (unused `q_norm` leaks question terms; context terms with `sim <= 0.88` allowed), `MCQValidator` (synonym & answer-leakage checks only warn), Phase 1➔2➔3 data handoff | Direct hypernym/hyponym distractor generation, MCQ regeneration loop on `insufficient_distractors`, top-level Phase 1➔2➔3 pipeline entrypoint | **PARTIALLY COMPLETED** — 24/24 Phase 3 unit tests pass (with `nltk_data`) and standalone MCQ construction succeeds on clean inputs, but real E2E flow yields `0/3` valid MCQs and distractor filtering has edge-case bugs |

---

## 8. Missing Work

1. **Full T5-small Fine-Tuning Execution (Critical):** Run `train.py` without `--smoke-test` on a GPU (e.g., Google Colab) over the full `10,480` training / `887` validation records for 3–5 epochs and replace `models/question_generation/` with the converged checkpoint.
2. **Full SciQ Test-Split Evaluation:** Run `evaluate.py` across all `884` held-out test samples on the fully fine-tuned checkpoint and inspect grammaticality, answerability, and target-answer alignment.
3. **Phase 1 SciQ Cleanup Alignment:** Point `src/dataset_exploration.py` to official SciQ (`sciq_*.json` or HF `allenai/sciq`), drop duplicates/nulls before writing `dataset/processed/*.csv`, and regenerate `dataset_summary.json` and `outputs/dataset_analysis/*.png`.
4. **OCR Support for Scanned PDFs (if required):** Add image-based PDF detection + OCR fallback (e.g., `pytesseract` / `pdf2image` or PyMuPDF pixmap OCR) to `DocumentExtractor._extract_pdf()`.
5. **Phase 1 Output & Noun-Chunk Alignment:** Include `extracted_text` and full `original_sentences` (if needed downstream) in `QuizGenNLPPipeline` JSON, and extract noun chunks in `NLPPreprocessor` rather than only in `POSKeywordExtractor`.
6. **Cross-Split Leakage Removal:** Deduplicate `validation_prepared` and `test_prepared` against `train_prepared` in `data_preparation.py` (removing the 11 train∩val and 6 train∩test overlapping SciQ questions).
7. **Distractor Filtering & Validator Fixes:**
   - Use `q_norm` in `DistractorGenerator.filter_and_rank_candidates()` to reject candidates appearing in the question stem.
   - Strengthen Check 3 in `distractor_generator.py` to avoid selecting co-occurring answer-like nouns from the target sentence as distractors.
   - Elevate WordNet synonym detection in `MCQValidator` from `warning` to `error` (or stronger penalty), and add direct hypernym/hyponym support if required.
   - Add retry/fallback candidate selection in `MCQBuilder` when `insufficient_distractors` occurs.
8. **End-to-End Phase 1➔2➔3 Wiring:** Propagate `document_text` and `keywords` through `Phase1Phase2Integrator.generate_from_phase1_output()` into `MCQBuilder.process_phase2_output()`, and add a unified CLI/pipeline runner.
9. **Missing Unit Tests & Training Early Stopping:** Add tests for `dataset_exploration.py`, `train.py`, and `evaluate.py`; wire `early_stopping_patience` from `training_config.yaml` into `train.py`; and execute notebooks `01`–`07` if notebook artifacts with outputs are required.

---

## 9. Recommended Next Steps (Prioritized)

1. **[Priority 1 — Blocking Everything] Train `t5-small` on Google Colab GPU:** Upload the repo/prepared data to Colab GPU, run `python -m src.question_generation.train --config configs/training_config.yaml --epochs 4 --batch-size 16`, verify training/validation loss convergence, and copy the resulting `models/question_generation/` checkpoint back locally.
2. **[Priority 2] Re-run Full Phase 2 Evaluation:** Run `python -m src.question_generation.evaluate` on all 884 test samples and verify grammatical validity rises substantially above `0.0%` and generated questions actually target `correct_answer`.
3. **[Priority 3] Fix Phase 3 Distractor & Cross-Phase Handoff Bugs:** Filter `q_norm` tokens inside `distractor_generator.py`, pass `document_text` and `keywords` from `Phase1Phase2Integrator` to `MCQBuilder`, and promote synonym distractors to validation errors in `mcq_validator.py`.
4. **[Priority 4] Re-run Phase 1 Dataset Exploration on Official SciQ:** Update `src/dataset_exploration.py` to load `sciq_{split}.json` (or `SciQDatasetLoader`), remove duplicates/missing rows before exporting `dataset/processed/*.csv`, and refresh EDA plots.
5. **[Priority 5] Add Missing Tests & Optional OCR:** Write pytest suites for `train.py`, `evaluate.py`, and `dataset_exploration.py`, and add OCR fallback in `extractor.py` if scanned PDFs are in scope.

---

## 10. Evidence

### Verified Test Runs
- **Unrestricted local pytest run (`pytest -v`):** `74 passed in 35.97s` (all 14 test files).
- **Sandboxed pytest run (`pytest -v`):** `17 failed, 57 passed in 77.43s` (all 17 failures caused by `LookupError: Resource 'wordnet' not found` when `C:\Users\anshg\AppData\Roaming\nltk_data` is outside sandbox read scope).

### Observed Dataset & Checkpoint Metadata
- `dataset/processed/dataset_summary.json`: `splits = {"train": 60, "validation": 8, "test": 8}`, `duplicate_questions = {"train": 48, "validation": 0, "test": 0}`.
- `dataset/raw/sciq_{train,validation,test}.json`: `11,679` / `1,000` / `1,000` records.
- `dataset/processed/question_generation/preparation_summary.json`: `train = 10,480`, `validation = 887`, `test = 884`.
- Cross-split question overlap check: Raw SciQ `train∩val=12, train∩test=7, val∩test=0`; Prepared splits `train∩val=11, train∩test=6, val∩test=0`.
- `outputs/training_history.json`: `"is_smoke_test": true`, `"smoke_train_samples": 50`, `"smoke_val_samples": 20`, `"num_train_epochs": 1`, `"train_loss": 2.1932`, `"val_loss": 1.9333`, `"training_time_seconds": 89.13`.
- Checkpoint vs base `google-t5/t5-small` weight diff: `shared=0.007080`, `lm_head=0.007080`, `enc_q=0.001003` (confirms smoke-test weights saved).
- `outputs/evaluation/evaluation_metrics.json`: `total_samples=15`, `bleu_score=19.18`, `rouge_1=35.07`, `rouge_2=23.52`, `rouge_l=32.26`, `exact_match=0.0`, `grammatical_validity_pct=0.0`, `context_relevance_pct=86.67`.

### Live Probe Executions (2026-12-01)
- **Extraction Probe (`DocumentExtractor.extract`):**
  - `sample_lecture_notes.pdf`: `.pdf`, `1,049` chars, `1` para, `page_count=1`, `word_count=133`
  - `QuizGen_AI_5_Slide_Project_Proposal.pptx`: `.pptx`, `3,038` chars, `4` paras, `slide_count=4`, `word_count=460`
  - Temp `.docx`: `46` chars, `6` words; Temp `.txt`: `58` chars, `7` words
- **Phase 2 Inference Probe (`QuestionGenerator.generate`):**
  - `("Machine learning is a subset of artificial intelligence that enables computers to learn from data.", "Machine learning")` ➔ `Status=success`, **`Gen='True?'`**
  - `("Photosynthesis is the process by which green plants transform light energy into chemical energy using chlorophyll.", "chlorophyll")` ➔ `Status=success`, **`Gen='Answer:?'`**
  - SciQ `test_prepared.json[0]` (`"oxidants"`) ➔ `Status=success`, **`Gen='Oxidants and Reductants Compounds that are capable of accepting electrons, such as O 2 or F2, are calledoxidants (or reducing agents) because they can oxidize other compounds?'`**
- **End-to-End Phase 1 ➔ Phase 2 ➔ Phase 3 Probe (`sample_lecture_notes.pdf`):**
  - `total=3, validated=0, rejected=3`
  - Rejected #1 (`answer='computer'`): `Only 2 valid distractors met the strict semantic and grounding criteria (3 required).`
  - Rejected #2 (`answer='Intelligence'`): `Gen='True?'`, `Question stem is empty or too short (< 8 characters).`
  - Rejected #3 (`answer='learning'`): `Gen='True?'`, `Question stem is empty or too short (< 8 characters).`
- **Standalone Phase 3 Probe (`MCQBuilder.construct_mcq` with clean question):**
  - Input: `"What is a subset of artificial intelligence that enables computer systems to learn from data?"`, Answer: `"Machine learning"`
  - Output: `options=["Artificial Intelligence", "Classification", "Computer Systems", "Machine learning"]`, `difficulty="Easy"`, `status="validated"`
