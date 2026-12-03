"""Script to generate Notebook 07 for Phase 3."""

from pathlib import Path
import json

def md_cell(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")]
    }

def code_cell(code: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().split("\n")]
    }

cells = [
    md_cell("""# QuizGen AI - Phase 3: Notebook 07
## Answer Extraction, Distractor Generation & MCQ Validation

### Overview
In **Phase 1**, we extracted educational passages, cleaned text, identified linguistic features, and extracted important sentences.
In **Phase 2**, we fine-tuned T5 to generate grammatically correct, answer-focused questions.

Now in **Phase 3**, we implement the **MCQ Construction Engine**:
1. **Module 1: Answer Extraction & Context Grounding**: Extract candidate answers, normalize text, and ensure strict grounding against the source passage.
2. **Module 2: Distractor Generation**: Generate 3 plausible incorrect options (foils) using WordNet co-hyponyms, spaCy document concepts, and Sentence Transformers (`all-MiniLM-L6-v2`).
3. **Module 3: Difficulty Classification**: Assign pedagogical difficulty (Easy, Medium, Hard) using rule-based cognitive heuristics.
4. **Module 4: Explanation Synthesis**: Synthesize an evidence-backed rationale grounded in the source text.
5. **Module 5: MCQ Validation**: Verify structural integrity (4 unique options, correct answer present), answer grounding, and linguistic quality."""),

    code_cell("""import sys
from pathlib import Path
import json

PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mcq_generation.answer_extractor import AnswerExtractor
from src.mcq_generation.distractor_generator import DistractorGenerator
from src.mcq_generation.difficulty_classifier import DifficultyClassifier
from src.mcq_generation.mcq_validator import MCQValidator
from src.mcq_generation.mcq_builder import MCQBuilder

print("QuizGen AI Phase 3 modules loaded successfully.")"""),

    md_cell("""### 1. Answer Extraction & Context Grounding
We first extract candidate answers from the context and verify whether an intended answer is genuinely grounded in the source document."""),

    code_cell("""context = (
    "Photosynthesis is the biochemical process by which green plants transform light energy "
    "into chemical energy inside cellular organelles called chloroplasts."
)
question = "In which cellular organelle does photosynthesis occur in green plants?"
intended_answer = "chloroplasts"

extractor = AnswerExtractor()
ans_result = extractor.extract_and_validate_answer(
    question=question,
    context=context,
    intended_answer=intended_answer,
    phase1_keywords=["photosynthesis", "chloroplasts", "chemical energy"]
)

print("Validated Answer:   ", ans_result.answer)
print("Is Answer Valid:    ", ans_result.is_answer_valid)
print("Validation Reason:  ", ans_result.validation_reason)
print("Candidate Answers:  ", ans_result.answer_candidates[:8])"""),

    md_cell("""### 2. Multi-Source Distractor Generation
We combine:
1. **WordNet Co-hyponyms**: Sister concepts under the same hypernym.
2. **spaCy Document Concepts**: Technical concepts extracted from the broader document.
3. **Semantic Similarity (Sentence Transformers)**: Measuring cosine similarity with `all-MiniLM-L6-v2` to filter out near-synonyms (similarity > 0.88) and completely unrelated words (similarity < 0.20)."""),

    code_cell("""dist_generator = DistractorGenerator()
dist_result = dist_generator.generate_distractors(
    correct_answer=ans_result.answer,
    context=context,
    question=question,
    document_text="Plant cells contain vacuoles, mitochondria, chloroplasts, ribosomes, and nuclei.",
    num_distractors=3
)

print("Correct Answer: ", dist_result.correct_answer)
print("Distractors:    ", dist_result.distractors)
print("Status:         ", dist_result.status)"""),

    md_cell("""### 3. Difficulty Classification
We classify questions into **Easy**, **Medium**, or **Hard** using quantifiable linguistic features (length, context lexical overlap, pattern indicators, and technical density)."""),

    code_cell("""classifier = DifficultyClassifier()
diff_result = classifier.classify(
    question=question,
    context=context,
    answer=ans_result.answer
)

print("Difficulty Tier: ", diff_result.difficulty)
print("Confidence:      ", diff_result.confidence)
print("Explanation:     ", diff_result.explanation)
print("Feature Audit:   ", diff_result.features)"""),

    md_cell("""### 4. End-to-End MCQ Construction & Full Validation
We assemble the 4 unique options (1 correct + 3 distractors), shuffle their positions, synthesize an explanation, and run the complete validation check."""),

    code_cell("""builder = MCQBuilder()
mcq = builder.construct_mcq(
    question=question,
    context=context,
    intended_answer=intended_answer,
    document_text="Plant cells contain vacuoles, mitochondria, chloroplasts, ribosomes, and nuclei."
)

print("--- Final Constructed MCQ ---")
print(json.dumps(mcq.to_minimal_dict(), indent=2))
print("\nValidation Score: ", mcq.validation_score)
print("Correct Index:    ", mcq.correct_option_index)
print("Validation Errors:", mcq.errors)
print("Warnings:         ", mcq.warnings)"""),

    md_cell("""### 5. Integration with Phase 1 and Phase 2 Output
We simulate passing the output of Phase 2 directly into the Phase 3 builder."""),

    code_cell("""phase2_output_mock = {
    "document_name": "AI_Lecture_Notes.pdf",
    "questions": [
        {
            "generated_question": "What is a subset of artificial intelligence that enables computer systems to learn from data?",
            "context": "Machine learning is a subset of artificial intelligence that enables computer systems to learn from data.",
            "answer": "Machine learning",
            "status": "success"
        }
    ]
}

batch_result = builder.process_phase2_output(
    phase2_output=phase2_output_mock,
    save_output=False
)

print(f"Total MCQs Processed: {batch_result['total_mcqs_processed']}")
print(f"Total Validated:      {batch_result['total_validated']}")
print(f"Validation Rate:      {batch_result['validation_rate_pct']}%")
print(json.dumps(batch_result['mcqs'][0], indent=2))"""),

    md_cell("""### Phase 3 Summary
- **Answer Grounding**: Guardrail ensures only verified facts are accepted as answers.
- **Distractor Quality**: Semantic similarity and WordNet co-hyponyms eliminate irrelevant distractors and near-synonyms.
- **Pedagogical Difficulty**: Classifies questions into Easy, Medium, or Hard.
- **Validation**: Strict structural and lexical checks guarantee that every accepted MCQ has exactly 4 unique options and 1 grounded correct answer.""")
]

nb_dict = {
    "cells": cells,
    "metadata": {
        "language_info": {"name": "python", "version": "3.11"},
        "colab": {"name": "07_mcq_construction_and_validation", "provenance": []},
        "accelerator": "CPU"
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

out_file = Path("notebooks") / "07_mcq_construction_and_validation.ipynb"
with open(out_file, "w", encoding="utf-8") as f:
    json.dump(nb_dict, f, indent=2)

print(f"Saved notebook: {out_file} ({len(cells)} cells)")

