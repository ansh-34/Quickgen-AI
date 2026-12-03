"""Unified NLP Pipeline module for QuizGen AI Phase 1.

Connects all Phase 1 components:
1. Document text extraction (PDF, DOCX, PPTX, TXT)
2. Text cleaning & normalization
3. Sentence tokenization
4. Word tokenization
5. Lemmatization
6. Part-of-Speech (POS) tagging
7. Named Entity Recognition (NER)
8. Important keyword extraction (TF-IDF & POS)
9. Important sentence extraction (TF-IDF, keyword coverage, length filtering)

Generates structured JSON output designed for seamless consumption by Phase 2
(Transformer-based MCQ Question Generation).
"""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import argparse
import json

from src.config import (
    DEFAULT_TOP_K_KEYWORDS,
    DEFAULT_TOP_N_SENTENCES,
    EXTRACTED_TEXT_DIR,
    PROCESSED_JSON_DIR,
    get_logger,
)
from src.document_processing.extractor import DocumentExtractor, ExtractedDocument
from src.nlp.keyword_extractor import KeywordExtractor
from src.nlp.preprocessing import NLPPreprocessor, PreprocessedDocument
from src.nlp.sentence_extractor import SentenceExtractor

logger = get_logger("UnifiedPipeline")


class QuizGenNLPPipeline:
    """Master pipeline orchestrating the entire Phase 1 NLP workflow."""

    def __init__(
        self,
        top_k_keywords: int = DEFAULT_TOP_K_KEYWORDS,
        top_n_sentences: int = DEFAULT_TOP_N_SENTENCES,
        keyword_method: str = "tfidf",
    ) -> None:
        """Initializes the unified pipeline.

        Args:
            top_k_keywords: Number of keywords to extract.
            top_n_sentences: Number of salient sentences to extract for Phase 2.
            keyword_method: 'tfidf' or 'pos' (default: 'tfidf').
        """
        self.top_k_keywords = top_k_keywords
        self.top_n_sentences = top_n_sentences
        self.keyword_method = keyword_method

        logger.info("Initializing QuizGen AI Phase 1 NLP components...")
        self.extractor = DocumentExtractor()
        self.preprocessor = NLPPreprocessor(use_spacy=True)
        self.keyword_extractor = KeywordExtractor(top_k=top_k_keywords)
        self.sentence_extractor = SentenceExtractor(default_top_n=top_n_sentences)
        logger.info("QuizGen AI Pipeline successfully initialized.")

    def process_file(
        self,
        file_path: Union[str, Path],
        save_extracted_text: bool = True,
        save_output_json: bool = True,
        output_json_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Runs the full NLP pipeline on an input document file.

        Args:
            file_path: Path to the target PDF, DOCX, PPTX, or TXT file.
            save_extracted_text: Whether to archive the extracted text.
            save_output_json: Whether to write structured JSON to disk.
            output_json_path: Optional custom path for the output JSON.

        Returns:
            Structured dictionary matching the Phase 2 consumption schema.
        """
        path = Path(file_path).resolve()
        logger.info("==================================================")
        logger.info("Starting QuizGen AI Pipeline for: %s", path.name)
        logger.info("==================================================")

        # Step 1: Document Text Extraction
        logger.info("[Step 1/9] Extracting text from document...")
        extracted_doc: ExtractedDocument = self.extractor.extract(path)
        logger.info(
            "Extracted %d characters across %d paragraphs.",
            extracted_doc.metadata.get("char_count", len(extracted_doc.text)),
            extracted_doc.paragraph_count,
        )

        # Optionally save extracted raw text for auditability
        if save_extracted_text:
            out_txt_file = EXTRACTED_TEXT_DIR / f"{path.stem}_extracted.txt"
            try:
                with open(out_txt_file, "w", encoding="utf-8") as f:
                    f.write(extracted_doc.text)
                logger.info("Saved extracted text to %s", out_txt_file)
            except Exception as e:
                logger.warning("Could not save extracted text copy: %s", e)

        # Steps 2 to 7: NLP Preprocessing (Clean, Sentences, Words, Lemmas, POS, NER)
        logger.info("[Steps 2-7/9] Running NLP preprocessing chain...")
        prep_doc: PreprocessedDocument = self.preprocessor.process_text(extracted_doc.text)
        logger.info(
            "Processed %d sentences, %d total tokens, vocabulary size %d.",
            prep_doc.total_sentences,
            len(prep_doc.all_tokens),
            len(prep_doc.vocabulary),
        )

        # Step 8: Keyword Extraction
        logger.info("[Step 8/9] Extracting top keywords (method=%s)...", self.keyword_method)
        raw_keywords = self.keyword_extractor.extract_keywords(
            text=prep_doc.cleaned_text,
            method=self.keyword_method,
            top_k=self.top_k_keywords,
            sentences=[s.cleaned for s in prep_doc.sentences],
        )
        keyword_strings = [k.keyword for k in raw_keywords]
        logger.info("Keywords identified: %s", keyword_strings)

        # Step 9: Important Sentence Extraction
        logger.info("[Step 9/9] Identifying top %d important sentences...", self.top_n_sentences)
        imp_sentences = self.sentence_extractor.extract_important_sentences(
            text=prep_doc.cleaned_text,
            sentences=prep_doc.sentences,
            keywords=raw_keywords,
            top_n=self.top_n_sentences,
        )
        logger.info("Extracted %d salient sentences.", len(imp_sentences))

        # Format NER entities for structured JSON output
        formatted_entities: List[Dict[str, str]] = [
            {"text": ent["text"], "label": ent["label"]}
            for ent in prep_doc.all_entities
        ]

        # Construct final structured output (Phase 2 & Phase 3 ready)
        structured_output: Dict[str, Any] = {
            "document_name": path.name,
            "extracted_text": extracted_doc.text,
            "total_sentences": prep_doc.total_sentences,
            "original_sentences": [s.original for s in prep_doc.sentences],
            "noun_chunks": prep_doc.all_noun_chunks,
            "keywords": keyword_strings,
            "entities": formatted_entities,
            "important_sentences": [s.to_dict() for s in imp_sentences],
            "metadata": {
                "file_type": extracted_doc.file_type,
                "paragraph_count": extracted_doc.paragraph_count,
                "total_words": len(prep_doc.all_tokens),
                "vocabulary_size": len(prep_doc.vocabulary),
                "noun_chunk_count": len(prep_doc.all_noun_chunks),
                "keyword_method": self.keyword_method,
                "extraction_metadata": extracted_doc.metadata,
            },
        }

        # Save output JSON
        if save_output_json:
            if output_json_path is None:
                json_dest = PROCESSED_JSON_DIR / f"{path.stem}_processed.json"
            else:
                json_dest = Path(output_json_path).resolve()

            json_dest.parent.mkdir(parents=True, exist_ok=True)
            with open(json_dest, "w", encoding="utf-8") as f:
                json.dump(structured_output, f, indent=2, ensure_ascii=False)
            logger.info("Saved structured output JSON to: %s", json_dest)

        logger.info("Pipeline execution completed successfully.")
        return structured_output

    def process_raw_text(
        self,
        text: str,
        document_name: str = "direct_input.txt",
    ) -> Dict[str, Any]:
        """Runs the pipeline directly on raw text without requiring a physical file.

        Args:
            text: Raw input text.
            document_name: Identifier name for the text snippet.

        Returns:
            Structured output dictionary.
        """
        prep_doc = self.preprocessor.process_text(text)
        raw_keywords = self.keyword_extractor.extract_keywords(
            text=prep_doc.cleaned_text,
            method=self.keyword_method,
            top_k=self.top_k_keywords,
            sentences=[s.cleaned for s in prep_doc.sentences],
        )
        keyword_strings = [k.keyword for k in raw_keywords]
        imp_sentences = self.sentence_extractor.extract_important_sentences(
            text=prep_doc.cleaned_text,
            sentences=prep_doc.sentences,
            keywords=raw_keywords,
            top_n=self.top_n_sentences,
        )

        formatted_entities = [
            {"text": ent["text"], "label": ent["label"]}
            for ent in prep_doc.all_entities
        ]

        return {
            "document_name": document_name,
            "extracted_text": text,
            "total_sentences": prep_doc.total_sentences,
            "original_sentences": [s.original for s in prep_doc.sentences],
            "noun_chunks": prep_doc.all_noun_chunks,
            "keywords": keyword_strings,
            "entities": formatted_entities,
            "important_sentences": [s.to_dict() for s in imp_sentences],
            "metadata": {
                "file_type": ".txt",
                "total_words": len(prep_doc.all_tokens),
                "vocabulary_size": len(prep_doc.vocabulary),
                "noun_chunk_count": len(prep_doc.all_noun_chunks),
                "keyword_method": self.keyword_method,
            },
        }


def run_pipeline(
    file_path: Union[str, Path],
    output_json_path: Optional[Union[str, Path]] = None,
    top_k_keywords: int = DEFAULT_TOP_K_KEYWORDS,
    top_n_sentences: int = DEFAULT_TOP_N_SENTENCES,
) -> Dict[str, Any]:
    """Convenience function to run the QuizGen NLP pipeline."""
    pipeline = QuizGenNLPPipeline(
        top_k_keywords=top_k_keywords,
        top_n_sentences=top_n_sentences,
    )
    return pipeline.process_file(file_path=file_path, output_json_path=output_json_path)


def main() -> None:
    """Command-line interface entrypoint for the NLP pipeline."""
    parser = argparse.ArgumentParser(
        description="QuizGen AI Phase 1 - NLP Preprocessing & Sentence Extraction Pipeline"
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=str,
        help="Path to the document to process (PDF, DOCX, PPTX, TXT).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Optional destination path for the output JSON.",
    )
    parser.add_argument(
        "--keywords",
        "-k",
        type=int,
        default=DEFAULT_TOP_K_KEYWORDS,
        help=f"Number of top keywords to extract (default: {DEFAULT_TOP_K_KEYWORDS}).",
    )
    parser.add_argument(
        "--sentences",
        "-s",
        type=int,
        default=DEFAULT_TOP_N_SENTENCES,
        help=f"Number of salient sentences to extract (default: {DEFAULT_TOP_N_SENTENCES}).",
    )
    parser.add_argument(
        "--method",
        "-m",
        choices=["tfidf", "pos"],
        default="tfidf",
        help="Keyword extraction method: 'tfidf' or 'pos' (default: 'tfidf').",
    )

    args = parser.parse_args()

    pipeline = QuizGenNLPPipeline(
        top_k_keywords=args.keywords,
        top_n_sentences=args.sentences,
        keyword_method=args.method,
    )
    result = pipeline.process_file(
        file_path=args.input,
        output_json_path=args.output,
    )

    print("\n--- Pipeline Execution Summary ---")
    print(f"Document: {result['document_name']}")
    print(f"Total Sentences: {result['total_sentences']}")
    print(f"Top Keywords: {result['keywords']}")
    print(f"Extracted Sentences ({len(result['important_sentences'])}):")
    for idx, s in enumerate(result["important_sentences"], 1):
        print(f"  [{idx}] (Score: {s['score']}) {s['sentence']}")


if __name__ == "__main__":
    main()

