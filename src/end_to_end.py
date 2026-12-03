"""Unified End-to-End MCQ Generation Pipeline for QuizGen AI (Phases 1 -> 2 -> 3).

Connects all three project phases in a single cohesive entry point:
1. Phase 1: Document Extraction (PDF/DOCX/PPTX/TXT + optional OCR) & NLP Preprocessing
2. Phase 2: T5 Question Generation (loads existing saved checkpoint; never retrains)
3. Phase 3: Answer Extraction, Distractor Generation (WordNet + spaCy + MiniLM),
            Distractor Regeneration, Difficulty Classification, Explanation & MCQ Validation
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import argparse
import json

from src.config import (
    ACTIVE_QG_MODEL_DIR,
    DEFAULT_TOP_K_KEYWORDS,
    DEFAULT_TOP_N_SENTENCES,
    MCQS_OUTPUT_DIR,
    get_logger,
)
from src.mcq_generation.mcq_builder import MCQBuilder
from src.pipeline import QuizGenNLPPipeline
from src.question_generation.integration import Phase1Phase2Integrator

logger = get_logger("QuizGenFullPipeline")


class QuizGenFullPipeline:
    """Unified Phase 1 -> Phase 2 -> Phase 3 end-to-end MCQ generation pipeline."""

    def __init__(
        self,
        model_path: Union[str, Path] = ACTIVE_QG_MODEL_DIR,
        top_k_keywords: int = DEFAULT_TOP_K_KEYWORDS,
        top_n_sentences: int = DEFAULT_TOP_N_SENTENCES,
        keyword_method: str = "tfidf",
        max_distractor_retries: int = 2,
        device: Optional[str] = None,
        nlp_pipeline: Optional[QuizGenNLPPipeline] = None,
        integrator: Optional[Phase1Phase2Integrator] = None,
        mcq_builder: Optional[MCQBuilder] = None,
    ) -> None:
        """Initializes all three phases using existing pretrained/saved checkpoints."""
        self.model_path = Path(model_path).resolve()
        self.nlp_pipeline = nlp_pipeline or QuizGenNLPPipeline(
            top_k_keywords=top_k_keywords,
            top_n_sentences=top_n_sentences,
            keyword_method=keyword_method,
        )
        self.integrator = integrator or Phase1Phase2Integrator(
            model_path=self.model_path,
            device=device,
        )
        self.mcq_builder = mcq_builder or MCQBuilder(
            max_distractor_retries=max_distractor_retries,
        )
        logger.info("QuizGenFullPipeline initialized (checkpoint=%s).", self.model_path)

    def _run_from_phase1_output(
        self,
        phase1_output: Dict[str, Any],
        max_questions: Optional[int] = None,
        num_beams: int = 4,
        save_final_json: bool = True,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Executes Phase 2 and Phase 3 from a structured Phase 1 output dictionary."""
        phase2_output = self.integrator.generate_from_phase1_output(
            phase1_data=phase1_output,
            max_questions=max_questions,
            num_beams=num_beams,
        )

        phase3_output = self.mcq_builder.process_phase2_output(
            phase2_output=phase2_output,
            document_text=phase1_output.get("extracted_text", ""),
            phase1_keywords=phase1_output.get("keywords", []),
            save_output=False,
        )

        final_result: Dict[str, Any] = {
            "document_name": phase1_output.get("document_name", "unknown_document"),
            "phase1_summary": {
                "total_sentences": phase1_output.get("total_sentences", 0),
                "keywords": phase1_output.get("keywords", []),
                "noun_chunks": phase1_output.get("noun_chunks", []),
                "entities_count": len(phase1_output.get("entities", [])),
                "important_sentences_count": len(phase1_output.get("important_sentences", [])),
            },
            "phase2_summary": {
                "total_questions_generated": phase2_output.get("total_questions_generated", 0),
                "model_path": str(self.model_path),
            },
            "total_mcqs_processed": phase3_output["total_mcqs_processed"],
            "total_validated": phase3_output["total_validated"],
            "total_rejected": phase3_output["total_rejected"],
            "validation_rate_pct": phase3_output["validation_rate_pct"],
            "used_document_text": phase3_output["used_document_text"],
            "used_phase1_keywords_count": phase3_output["used_phase1_keywords_count"],
            "mcqs": phase3_output["mcqs"],
        }

        if save_final_json:
            doc_stem = Path(final_result["document_name"]).stem
            out_file = (
                Path(output_path).resolve()
                if output_path is not None
                else MCQS_OUTPUT_DIR / f"{doc_stem}_mcqs.json"
            )
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(final_result, f, indent=2, ensure_ascii=False)
            final_result["output_path"] = str(out_file)
            logger.info("Saved unified MCQ JSON output to %s", out_file)

        return final_result

    def run_on_file(
        self,
        file_path: Union[str, Path],
        max_questions: Optional[int] = None,
        num_beams: int = 4,
        save_intermediate_json: bool = False,
        save_final_json: bool = True,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Executes the full pipeline on a PDF, DOCX, PPTX, or TXT document."""
        phase1_output = self.nlp_pipeline.process_file(
            file_path=file_path,
            save_extracted_text=save_intermediate_json,
            save_output_json=save_intermediate_json,
        )
        return self._run_from_phase1_output(
            phase1_output=phase1_output,
            max_questions=max_questions,
            num_beams=num_beams,
            save_final_json=save_final_json,
            output_path=output_path,
        )

    def run_on_text(
        self,
        text: str,
        document_name: str = "direct_input.txt",
        max_questions: Optional[int] = None,
        num_beams: int = 4,
        save_final_json: bool = False,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Executes the full pipeline directly on a raw text passage."""
        phase1_output = self.nlp_pipeline.process_raw_text(
            text=text,
            document_name=document_name,
        )
        return self._run_from_phase1_output(
            phase1_output=phase1_output,
            max_questions=max_questions,
            num_beams=num_beams,
            save_final_json=save_final_json,
            output_path=output_path,
        )


def run_full_pipeline(
    file_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    model_path: Union[str, Path] = ACTIVE_QG_MODEL_DIR,
    top_k_keywords: int = DEFAULT_TOP_K_KEYWORDS,
    top_n_sentences: int = DEFAULT_TOP_N_SENTENCES,
    max_questions: Optional[int] = None,
    save_final_json: bool = True,
) -> Dict[str, Any]:
    """Convenience function executing Document -> Extraction -> NLP -> T5 QG -> MCQ JSON."""
    pipeline = QuizGenFullPipeline(
        model_path=model_path,
        top_k_keywords=top_k_keywords,
        top_n_sentences=top_n_sentences,
    )
    return pipeline.run_on_file(
        file_path=file_path,
        max_questions=max_questions,
        save_final_json=save_final_json,
        output_path=output_path,
    )


def main() -> None:
    """CLI entrypoint for unified Phase 1 -> 2 -> 3 MCQ generation."""
    parser = argparse.ArgumentParser(
        description="QuizGen AI - End-to-End Automated MCQ Generation Pipeline"
    )
    parser.add_argument("--input", "-i", required=True, type=str, help="Input document path.")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output MCQ JSON path.")
    parser.add_argument("--model-path", "-m", type=str, default=str(ACTIVE_QG_MODEL_DIR), help="T5 checkpoint dir.")
    parser.add_argument("--keywords", "-k", type=int, default=DEFAULT_TOP_K_KEYWORDS, help="Top keywords.")
    parser.add_argument("--sentences", "-s", type=int, default=DEFAULT_TOP_N_SENTENCES, help="Top sentences.")
    parser.add_argument("--max-questions", "-q", type=int, default=None, help="Max MCQs to generate.")
    args = parser.parse_args()

    result = run_full_pipeline(
        file_path=args.input,
        output_path=args.output,
        model_path=args.model_path,
        top_k_keywords=args.keywords,
        top_n_sentences=args.sentences,
        max_questions=args.max_questions,
        save_final_json=True,
    )
    print(f"Document: {result['document_name']}")
    print(
        f"MCQs: {result['total_mcqs_processed']} processed | "
        f"{result['total_validated']} validated | {result['total_rejected']} rejected"
    )


if __name__ == "__main__":
    main()
