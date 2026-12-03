# QuizGen AI — Phase 1 & Phase 3 Fix Report

**Date:** 2026-12-01  
**Project:** QuizGen AI — An Automated Domain-Independent MCQ Generation System Using Hybrid NLP and Transformer-Based Models  
**Scope:** Phase 1 Fixes, Phase 3 Fixes, Cross-Phase Integration, Unified Pipeline Entrypoint, and Verification Testing (Phase 2 training code and `models/question_generation/` checkpoint left completely untouched per instructions).

---

## 1. Files Inspected

### Source Modules
- `src/config.py`
- `src/dataset_exploration.py`
- `src/document_processing/extractor.py`
- `src/nlp/preprocessing.py`
- `src/nlp/keyword_extractor.py`
- `src/nlp/sentence_extractor.py`
- `src/pipeline.py`
- `src/question_generation/integration.py`
- `src/mcq_generation/answer_extractor.py`
- `src/mcq_generation/distractor_generator.py`
- `src/mcq_generation/mcq_validator.py`
- `src/mcq_generation/difficulty_classifier.py`
- `src/mcq_generation/mcq_builder.py`
- `src/__init__.py`

### Datasets, Outputs & Existing Tests
- `dataset/raw/sciq_{train,validation,test}.json` and `dataset/raw/{train,validation,test}.json`
- `dataset/processed/dataset_summary.json` and `dataset/processed/*.csv`
- `outputs/processed_json/sample_lecture_notes_processed.json`
- `outputs/generated_mcqs/sample_lecture_notes_mcqs.json`
- All 14 test files under `tests/`

---

## 2. Files Modified & Created

### Modified Source Files
1. `src/dataset_exploration.py`
2. `src/document_processing/extractor.py`
3. `src/nlp/preprocessing.py`
4. `src/pipeline.py`
5. `src/question_generation/integration.py`
6. `src/mcq_generation/distractor_generator.py`
7. `src/mcq_generation/mcq_validator.py`
8. `src/mcq_generation/mcq_builder.py`

### New Source File
9. `src/end_to_end.py` (Unified Phase 1 ➔ Phase 2 ➔ Phase 3 pipeline & CLI)

### Modified / New Test Files
10. `tests/test_dataset_exploration.py` (new)
11. `tests/test_end_to_end.py` (new)
12. `tests/test_extractor.py` (updated)
13. `tests/test_preprocessing.py` (updated)
14. `tests/test_pipeline.py` (updated)
15. `tests/test_integration.py` (updated)
16. `tests/test_distractor_generator.py` (updated)
17. `tests/test_mcq_validator.py` (updated)
18. `tests/test_mcq_builder.py` (updated)

### Regenerated Outputs / Data Artifacts
- `dataset/processed/{train,validation,test}.csv` and `dataset/processed/dataset_summary.json`
- `outputs/dataset_analysis/{split_distribution,question_length_distribution,answer_length_distribution,combined_sciq_analysis}.png`
- `outputs/processed_json/sample_lecture_notes_processed.json`
- `outputs/generated_mcqs/sample_lecture_notes_mcqs.json`

*(Note: Phase 2 training files and `models/question_generation/` checkpoint were NOT modified.)*

---

## 3. Changes Implemented

### Part A — Phase 1 Fixes
1. **Official SciQ Alignment (`src/dataset_exploration.py`):**
   - Updated `SciQDatasetManager` to prioritize `sciq_train.json`, `sciq_validation.json`, and `sciq_test.json` before generic fallback filenames (`prefer_local_official=True`), avoiding synthetic fallback generation whenever official files exist while preserving raw files.
   - Added `REQUIRED_SCIQ_COLUMNS` (`support`, `question`, `correct_answer`, `distractor1`, `distractor2`, `distractor3`) validation via `validate_columns()`.
   - Added `clean_splits()` to independently clean each split by removing rows with missing/empty/NaN required fields and deduplicating normalized questions within each split.
   - Fixed Matplotlib 3.11+ `boxplot(..., tick_labels=...)` compatibility and regenerated `dataset/processed/*.csv`, `dataset_summary.json`, and all 4 EDA PNG plots.
2. **Complete Phase 1 JSON Schema (`src/pipeline.py`):**
   - Updated `QuizGenNLPPipeline.process_file()` and `process_raw_text()` outputs to include `document_name`, `extracted_text`, `total_sentences`, `original_sentences`, `noun_chunks`, `keywords`, `entities`, `important_sentences` (preserving `score` and `keywords`), and `metadata`.
   - Kept `extracted_text` and `original_sentences` verbatim without stopword removal or lemmatization.
3. **Noun Chunk Extraction in Main Pipeline (`src/nlp/preprocessing.py`, `src/pipeline.py`):**
   - Added `NLPPreprocessor.extract_noun_chunks()` (using spaCy `doc.noun_chunks` with NLTK POS regex fallback) and populated `PreprocessedSentence.noun_chunks` and `PreprocessedDocument.all_noun_chunks`, normalizing embedded PDF line breaks (`" ".join(...)`).
   - Exposed `noun_chunks` directly in the Phase 1 JSON output regardless of whether `keyword_method` is `"tfidf"` or `"pos"`.
4. **Optional OCR Support for Scanned PDFs (`src/document_processing/extractor.py`):**
   - Added `DocumentExtractor.is_ocr_available()` and `_extract_pdf_via_ocr(doc)` using PyMuPDF `page.get_pixmap(dpi=200)` + Pillow + optional `pytesseract`.
   - Regular PDFs bypass OCR (`ocr_used=False`). When a PDF has 0 extractable text blocks, OCR is attempted automatically; if `pytesseract` or the Tesseract binary is missing, `extract()` handles it gracefully and raises an informative `EmptyDocumentError` stating the missing OCR dependency.

### Part B — Phase 3 Fixes
1. **Distractor Filtering (`src/mcq_generation/distractor_generator.py`):**
   - Utilized `q_norm` and content question tokens (`FILTER_STOPWORDS`) in `filter_and_rank_candidates()` to reject candidates appearing in the question stem or sharing all multi-word content tokens with the question.
   - Added lightweight morphological key matching (`_simple_lemma_key`) and bidirectional WordNet synonym exclusion (`are_wordnet_synonyms`) so plural variants, synonyms, and answer substrings are rejected.
   - Added contextual equivalence filtering (e.g., `"X or Y"`, `"X also known as Y"`) while allowing distinct concepts from other parts of `document_text` and preferring WordNet / document-wide candidates over same-sentence nouns.
   - Wrapped all NLTK WordNet calls in `try ... except LookupError` for graceful degradation when WordNet is unavailable.
2. **Expanded WordNet Candidate Generation (`src/mcq_generation/distractor_generator.py`):**
   - Retained `get_wordnet_synonyms()` strictly for exclusion and `get_wordnet_cohyponyms()` for coordinate sister concepts.
   - Added `get_wordnet_hypernyms_and_hyponyms()` (filtering generic top-level synsets via `GENERIC_HYPERNYM_BLACKLIST` and excluding synonyms/substrings of the answer).
   - Preserved strict non-fabrication: returns `status="insufficient_distractors"` when fewer than 3 valid candidates remain.
3. **Strengthened MCQ Validation (`src/mcq_generation/mcq_validator.py`):**
   - Enforced 4 unique non-empty options, exact single occurrence of `correct_answer` in `options`, context grounding (with morphological sub-matching), and rejection of equivalent/synonymous options via `_are_equivalent_terms()`.
   - Promoted WordNet synonym distractors, answer-in-question leakage (`answer_not_leaked`), option equivalence, and declarative/malformed fragments without `?` or interrogative intent from warnings to hard **errors** (`is_valid=False`).
   - Added safe WordNet `LookupError` handling (`_get_synonyms_safe()`).
4. **Distractor Regeneration & Grounded Explanations (`src/mcq_generation/mcq_builder.py`):**
   - Added configurable `max_distractor_retries` (default `2`) and retry loop in `MCQBuilder.construct_mcq()`.
   - On insufficient distractors or distractor validation errors, collects problematic distractors into `exclude_candidates`, relaxes the similarity floor conservatively across retries (`min_similarity_override`), explores alternative grounded `answer_candidates` when `intended_answer` is omitted, and re-runs `MCQValidator.validate_mcq()` after every regeneration.
   - Stops retrying immediately if the question stem itself is broken/leaked and never force-fills invalid distractors.
   - Enhanced `generate_explanation()` to locate the exact grounding sentence in `context` or `document_text` without introducing external facts.

### Part C — Cross-Phase Integration
1. **Context & Keyword Propagation (`src/question_generation/integration.py`, `src/mcq_generation/mcq_builder.py`):**
   - Updated `Phase1Phase2Integrator.generate_from_phase1_output()` to preserve `extracted_text`, `original_sentences`, `keywords`, `noun_chunks`, and `entities` in its returned dictionary.
   - Updated `MCQBuilder.process_phase2_output()` to automatically ingest `extracted_text` and merge `keywords` + `noun_chunks` when explicit overrides are not provided, and report `used_document_text` and `used_phase1_keywords_count`.
2. **Unified Pipeline Entrypoint (`src/end_to_end.py`):**
   - Created `QuizGenFullPipeline` (`run_on_file`, `run_on_text`), `run_full_pipeline()`, and CLI entrypoint (`python -m src.end_to_end`) executing `Document -> Extraction -> NLP -> T5 Question Generation (existing checkpoint) -> Answer Extraction -> Distractor Generation -> MCQ Validation -> Final MCQ JSON`.

---

## 4. Features Not Implemented (Scope / Environment Boundaries)

- **Live Tesseract OCR Execution on Scanned PDFs:** Code fallback is implemented (`_extract_pdf_via_ocr`) and verified via monkeypatched unit tests, but neither the `tesseract` binary nor the `pytesseract` package is installed in this Windows environment (`tesseract binary: None`, `pytesseract NOT installed`). Live OCR extraction on a physical scanned PDF was therefore not executed.
- **Full Phase 2 T5 Fine-Tuning & Cross-Split SciQ Deduplication:** Phase 2 training code (`train.py`, `data_preparation.py`) and `models/question_generation/` checkpoint were intentionally left untouched per instructions.

---

## 5. Test Results

| Run Mode | Total Tests | Passed | Failed | Skipped | Notes |
|---|---:|---:|---:|---:|---|
| **Local Unrestricted Environment** (`pytest -v`, after final edit) | **87** | **87** | **0** | **0** | All 16 test files passed in `57.48s` |
| **Restricted Sandbox Environment** (`pytest -q`, after final edit) | **87** | **80** | **7** | **0** | Improved from 17 failures to 7; 0 unhandled `LookupError` crashes remain |

- **Exact Reasons for 7 Sandboxed Failures:** The sandbox blocks read access to `C:\Users\anshg\AppData\Roaming\nltk_data`. While production code now degrades gracefully without crashing, those 7 unit tests explicitly assert non-empty real WordNet / lemmatized outputs (`test_wordnet_cohyponyms`, `test_wordnet_synonym_detection`, `test_synonym_and_missing_wordnet_graceful_handling`, `test_lemmatization`, `test_synonym_distractor_rejected_as_error`, `test_construct_mcq_end_to_end`, `test_process_phase2_output_integration`). All 7 pass when `nltk_data` is readable.
- **T5 Quality Note:** `tests/test_end_to_end.py` tests the real T5 checkpoint end-to-end for schema and data propagation without claiming smoke-test T5 outputs represent fine-tuned question quality; `tests/test_integration.py` continues to use `MockedT5` for deterministic integration unit testing.

---

## 6. Before-and-After Behavior

### Phase 1 Dataset (`src/dataset_exploration.py`)
| Metric | Before Fix | After Fix |
|---|---|---|
| Raw Source Used | Synthetic fallback (`train.json` / `validation.json` / `test.json`) | Official SciQ (`sciq_train.json` / `sciq_validation.json` / `sciq_test.json`) |
| Split Sizes (Train / Val / Test) | `60 / 8 / 8` | Raw: `11,679 / 1,000 / 1,000` ➔ Cleaned: `10,417 / 887 / 884` |
| Missing/Empty Support Records Retained | Present (unfiltered) | `0` (Removed `1,198` train, `113` val, `116` test) |
| Duplicate Questions in Train | `48` duplicates | `0` (Removed `64` duplicate questions) |

### Phase 1 JSON (`outputs/processed_json/sample_lecture_notes_processed.json`)
- **Before:** Missing `extracted_text`, `original_sentences`, and `noun_chunks`.
- **After:** Contains complete verbatim `extracted_text` (`1,049` chars), all `8` `original_sentences`, `33` normalized `noun_chunks`, `10` `keywords`, `7` `entities`, and `5` scored `important_sentences`.

### Phase 3 & End-to-End Output (`outputs/generated_mcqs/sample_lecture_notes_mcqs.json`)
- **Before (MCQ #2 — `answer="computer"`):**
  - Question: `"Convolutional neural networks are specifically engineered for visual imagery analysis?"`
  - Distractors: `["Convolutional Neural Networks", "Visual Imagery Analysis", "Deep Learning"]` *(two distractors leaked directly from the question stem; `used_document_text=False`)*.
  - MCQ #5 (`answer="1950"` leaked in question): previously only warned if `len >= 5` words.
- **After (MCQ #2 — `answer="computer"`):**
  - Distractors: `["Machine Learning", "Intelligent Machines", "Artificial Intelligence"]` *(question-stem terms filtered out; document-wide concepts propagated cleanly with `used_document_text=true`, `used_phase1_keywords_count=10`)*.
  - MCQ #5 (`answer="1950"`): explicitly **rejected** (`"Question stem leaks the correct answer '1950'."`).

---

## 7. Sample Final MCQs Generated from `sample_lecture_notes.pdf`

From `python -m src.end_to_end --input sample_lecture_notes.pdf` (real PDF, using untouched Phase 2 smoke-test T5 checkpoint — `5 processed | 1 validated | 4 rejected`):

### Validated Example (Structural & Grounding Pass)
```json
{
  "question": "Convolutional neural networks are specifically engineered for visual imagery analysis?",
  "options": [
    "Machine Learning",
    "Intelligent Machines",
    "computer",
    "Artificial Intelligence"
  ],
  "correct_answer": "computer",
  "difficulty": "Easy",
  "explanation": "Correct answer is 'computer'. As stated in the source text: \"Convolutional neural networks are specifically engineered for visual imagery analysis and autonomous computer vision systems.\"",
  "status": "validated",
  "validation_score": 1.0,
  "correct_option_index": 2
}
```

### Properly Rejected Examples (Guardrails Working Against Smoke-Test T5 Outputs)
- **Rejected (Short/Malformed Stem):** `"True?"` (`answer="Intelligence"`) ➔ `status="rejected"`, error: `"Question stem is empty or too short (< 8 characters or < 3 words)."`.
- **Rejected (Answer Leakage):** `"In 1950, Alan Turing published a seminal paper titled 'Computing Machinery and Intelligence'?"` (`answer="1950"`) ➔ `status="rejected"`, error: `"Question stem leaks the correct answer '1950'."`.

*(Note: In isolated `MCQBuilder.construct_mcq()` tests with clean human-authored questions such as `"What subset of AI learns patterns directly from data?"` or `"In which organelle does photosynthesis occur?"`, validated MCQs pass with 4 clean domain options.)*

---

## 8. Remaining Limitations

1. **Untrained Phase 2 T5 Checkpoint:** The saved checkpoint in `models/question_generation/` is still the 50-sample, 1-epoch smoke test (`"is_smoke_test": true`), which frequently generates `"True?"` or declarative echoes and causes 4/5 E2E rejections on `sample_lecture_notes.pdf`. Full GPU fine-tuning on SciQ (`10,480` records) is required for high-quality question stems.
2. **Tesseract Binary Not Installed:** OCR fallback for scanned PDFs relies on external `tesseract` + `pytesseract`, which are absent on this host.
3. **Rule-Based Difficulty & Lexical Distractor Bounds:** `DifficultyClassifier` remains rule-based, and `DistractorGenerator` still relies on WordNet + document concepts (very short 1-sentence inputs with no external `document_text` and no WordNet co-hyponyms will still return `rejected` after retries rather than hallucinating distractors).

---

## 9. Phase 1 Completion Status

**Status:** **`COMPLETED`** *(with external Tesseract OCR dependency limitation noted)*

Phase 1 now uses the official SciQ splits (`10,417 / 887 / 884` cleaned rows, 0 missing, 0 duplicates), preserves complete `extracted_text`, `original_sentences`, and `noun_chunks` in structured JSON, handles scanned PDFs gracefully with optional OCR support, and passes all Phase 1 unit tests (`26/26`).

## 10. Phase 3 Completion Status

**Status:** **`COMPLETED`**

Phase 3 distractor filtering (including question-stem filtering and bidirectional synonym checks), WordNet co-hyponym/hypernym/hyponym generation with graceful fallback, strict error-based validation, configurable distractor regeneration retries, source-grounded explanations, and unified Phase 1 ➔ Phase 2 ➔ Phase 3 data propagation are all implemented, integrated, and verified (`36/36` Phase 3 & cross-phase tests passing).

*(Phase 2 remains **`PARTIALLY COMPLETED`** pending separate full GPU fine-tuning.)*
