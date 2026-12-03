"""Phase 1 to Phase 2 Integration Module.

Seamlessly bridges Phase 1 NLP pipeline outputs with the Phase 2 Transformer
Question Generation engine:
1. Ingests Phase 1 structured JSON (important sentences, TF-IDF keywords, NER entities)
2. Selects optimal (context_sentence, answer_candidate) pairings based on lexical presence
3. Passes paired context and answer to fine-tuned T5 QuestionGenerator
4. Formats clean, structured question generation outputs ready for downstream consumption
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import re

from src.config import ACTIVE_QG_MODEL_DIR, get_logger
from src.pipeline import QuizGenNLPPipeline
from src.question_generation.inference import GenerationResult, QuestionGenerator

logger = get_logger("Phase1Phase2Integration")


@dataclass
class QuestionContextPair:
    """Pairing of an extracted sentence and an identified answer candidate."""

    context: str
    answer: str
    score: float
    candidate_type: str  # "keyword" or "entity"


class Phase1Phase2Integrator:
    """Integrates Phase 1 extraction with Phase 2 Transformer question generation."""

    def __init__(
        self,
        generator: Optional[QuestionGenerator] = None,
        model_path: Union[str, Path] = ACTIVE_QG_MODEL_DIR,
        device: Optional[str] = None,
    ) -> None:
        """Initializes the integrator.

        Args:
            generator: Pre-instantiated QuestionGenerator instance.
            model_path: Checkpoint path if generator is not provided.
            device: Optional compute device string.
        """
        if generator is not None:
            self.generator = generator
        else:
            self.generator = QuestionGenerator(model_path=model_path, device=device)

    @staticmethod
    def _clean_candidate_text(text: str) -> str:
        """Strips unmatched quotes, punctuation, and leading articles from candidate phrases."""
        cleaned = " ".join((text or "").split()).strip(" '\"`.,;:!?")
        cleaned = re.sub(r"^(the|a|an)\s+", "", cleaned, flags=re.IGNORECASE).strip(" '\"`.,;:!?")
        return cleaned

    @staticmethod
    def match_answers_to_sentences(
        important_sentences: List[Dict[str, Any]],
        keywords: List[str],
        entities: Optional[List[Dict[str, str]]] = None,
        max_questions_per_sentence: int = 1,
        noun_chunks: Optional[List[str]] = None,
    ) -> List[QuestionContextPair]:
        """Aligns extracted sentences with complete, grounded answer candidates occurring in them.

        Prioritizes complete multi-word noun phrases and clean named entities over
        isolated unigram fragments (e.g. 'Deep learning' over 'learning').
        """
        pairs: List[QuestionContextPair] = []
        generic_nouns = {"branch", "subset", "discipline", "paper", "study", "type", "kind", "part", "form", "example"}
        kw_lower_set = {k.lower().strip() for k in (keywords or []) if k}

        # Clean entities while filtering malformed/truncated quotes
        cleaned_entities: List[Tuple[str, str]] = []
        for e in (entities or []):
            raw_ent = e.get("text", "")
            clean_ent = Phase1Phase2Integrator._clean_candidate_text(raw_ent)
            label = e.get("label", "")
            if len(clean_ent) >= 2 and "'" not in raw_ent[:1]:
                cleaned_entities.append((clean_ent, label))

        # Clean multi-word noun chunks (prefer 2-4 words technical phrases)
        cleaned_chunks: List[str] = []
        seen_ch = set()
        for ch in (noun_chunks or []):
            clean_ch = Phase1Phase2Integrator._clean_candidate_text(ch)
            words = clean_ch.split()
            if len(words) >= 2 and len(words) <= 5 and clean_ch.lower() not in seen_ch:
                if words[0].lower() not in generic_nouns:
                    seen_ch.add(clean_ch.lower())
                    cleaned_chunks.append(clean_ch)

        for s_item in important_sentences:
            sentence_text = s_item.get("sentence", "").strip()
            sentence_score = float(s_item.get("score", 0.5))
            sentence_keywords = s_item.get("keywords", [])

            if not sentence_text:
                continue

            # Collect scored candidates: (priority_score, answer_text, candidate_type)
            scored_candidates: List[Tuple[float, str, str]] = []
            seen_lower: set = set()

            def register(cand: str, ctype: str, base_priority: float) -> None:
                c_low = cand.lower()
                if not cand or c_low in seen_lower:
                    return
                if not re.search(r"\b" + re.escape(cand) + r"\b", sentence_text, re.IGNORECASE):
                    return
                # Match surface casing from sentence text for clean grounding
                m = re.search(r"\b" + re.escape(cand) + r"\b", sentence_text, re.IGNORECASE)
                surface = m.group(0) if m else cand
                seen_lower.add(c_low)
                words = surface.split()
                # Multi-word bonus encourages complete technical terms over isolated unigrams
                phrase_bonus = min(len(words) - 1, 3) * 1.5
                kw_overlap_bonus = 1.0 if any(kw in c_low for kw in kw_lower_set) else 0.0
                scored_candidates.append((base_priority + phrase_bonus + kw_overlap_bonus, surface, ctype))

            # 1. Strong named entities (PERSON/ORG/GPE/LOC prioritized over DATE/WORK_OF_ART fragments)
            for ent_text, ent_label in cleaned_entities:
                if ent_label in ("PERSON", "LOC", "GPE"):
                    register(ent_text, "entity", 10.0)
                elif ent_label in ("ORG", "PRODUCT", "EVENT") and len(ent_text.split()) >= 2:
                    register(ent_text, "entity", 8.5)
                elif ent_label in ("DATE", "TIME"):
                    register(ent_text, "entity", 4.5)
                elif len(ent_text.split()) >= 2:
                    register(ent_text, "entity", 6.5)

            # 2. Complete multi-word noun phrases (e.g. 'Deep learning', 'artificial intelligence', 'computer vision systems')
            for ch in cleaned_chunks:
                register(ch, "noun_phrase", 7.5)

            # 3. Multi-word keywords first, then unigrams
            for kw in list(sentence_keywords) + list(keywords):
                if kw:
                    clean_kw = Phase1Phase2Integrator._clean_candidate_text(kw)
                    base = 6.5 if len(clean_kw.split()) >= 2 else 2.5
                    register(clean_kw, "keyword", base)

            # Suppress isolated unigrams when a matching multi-word phrase already covers them
            multi_word_lowers = [c[1].lower() for c in scored_candidates if len(c[1].split()) >= 2]
            filtered_candidates = []
            for prio, text_val, ctype in scored_candidates:
                t_low = text_val.lower()
                if len(text_val.split()) == 1 and any(
                    re.search(r"\b" + re.escape(t_low) + r"\b", mw) for mw in multi_word_lowers
                ):
                    continue
                filtered_candidates.append((prio, text_val, ctype))

            final_pool = filtered_candidates or scored_candidates
            final_pool.sort(key=lambda x: x[0], reverse=True)

            # Fallback if no candidate matched at all
            if not final_pool:
                words = [w for w in re.findall(r"\b[A-Za-z0-9_-]+\b", sentence_text) if len(w) >= 3]
                if words:
                    final_pool.append((1.0, words[0], "keyword"))

            for _, ans, cand_type in final_pool[:max_questions_per_sentence]:
                pairs.append(
                    QuestionContextPair(
                        context=sentence_text,
                        answer=ans,
                        score=sentence_score,
                        candidate_type=cand_type,
                    )
                )

        return pairs

    def generate_from_phase1_output(
        self,
        phase1_data: Dict[str, Any],
        max_questions: Optional[int] = None,
        num_beams: int = 4,
    ) -> Dict[str, Any]:
        """Generates structured questions from a Phase 1 output dictionary.

        Args:
            phase1_data: Dictionary produced by QuizGenNLPPipeline.
            max_questions: Optional cap on generated questions.
            num_beams: Beam search size.

        Returns:
            Dictionary matching the Phase 2 specification.
        """
        doc_name = phase1_data.get("document_name", "unknown_document")
        imp_sentences = phase1_data.get("important_sentences", [])
        keywords = phase1_data.get("keywords", [])
        entities = phase1_data.get("entities", [])
        noun_chunks = phase1_data.get("noun_chunks", [])
        original_sentences = phase1_data.get("original_sentences", [])
        extracted_text = phase1_data.get("extracted_text", "")
        if not extracted_text and original_sentences:
            extracted_text = "\n".join(original_sentences)

        logger.info(
            "Integrating Phase 1 output for '%s': %d sentences, %d keywords.",
            doc_name,
            len(imp_sentences),
            len(keywords),
        )

        pairs = self.match_answers_to_sentences(
            important_sentences=imp_sentences,
            keywords=keywords,
            entities=entities,
            noun_chunks=noun_chunks,
        )

        if max_questions is not None:
            pairs = pairs[:max_questions]

        question_items: List[Dict[str, Any]] = []
        for pair in pairs:
            res: GenerationResult = self.generator.generate(
                context=pair.context,
                answer=pair.answer,
                num_beams=num_beams,
            )

            item = {
                "context": pair.context,
                "answer": pair.answer,
                "generated_question": res.generated_question,
                "status": res.status,
                "sentence_score": pair.score,
                "candidate_type": pair.candidate_type,
            }
            if res.error_message:
                item["error_message"] = res.error_message

            question_items.append(item)

        return {
            "document_name": doc_name,
            "extracted_text": extracted_text,
            "original_sentences": original_sentences,
            "keywords": keywords,
            "noun_chunks": noun_chunks,
            "entities": entities,
            "total_questions_generated": len(question_items),
            "questions": question_items,
            "status": "success" if question_items else "warning",
        }

    def generate_single_question(
        self,
        context: str,
        answer: str,
        num_beams: int = 4,
    ) -> Dict[str, Any]:
        """Generates a question for a single context-answer pair (Prompt Example schema).

        Returns:
            {
                "context": context,
                "answer": answer,
                "generated_question": question,
                "status": "success" | "error"
            }
        """
        res = self.generator.generate(context=context, answer=answer, num_beams=num_beams)
        return {
            "context": res.context,
            "answer": res.answer,
            "generated_question": res.generated_question,
            "status": res.status,
        }

    def process_document_end_to_end(
        self,
        file_path: Union[str, Path],
        top_n_sentences: int = 5,
        top_k_keywords: int = 10,
        max_questions: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Runs Phase 1 document extraction & NLP, followed by Phase 2 question generation."""
        logger.info("Executing end-to-end Phase 1 + Phase 2 pipeline on: %s", file_path)
        nlp_pipeline = QuizGenNLPPipeline(
            top_k_keywords=top_k_keywords,
            top_n_sentences=top_n_sentences,
        )
        phase1_result = nlp_pipeline.process_file(file_path, save_output_json=False)
        return self.generate_from_phase1_output(phase1_result, max_questions=max_questions)

