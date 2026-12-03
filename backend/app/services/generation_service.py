"""Async-safe orchestration connecting DocumentService, ModelService, Phase 1-3, and QuizService."""

import asyncio
from collections import Counter
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from backend.app.core.config import BackendSettings, settings
from backend.app.core.exceptions import GenerationFailedError, GenerationTimeoutError
from backend.app.core.logging import get_backend_logger
from backend.app.schemas.generation import GenerationRequest, GenerationResponse, GenerationStats
from backend.app.services.cached_distractor import CachedDistractorGenerator
from backend.app.services.document_service import DocumentService
from backend.app.services.model_service import ModelService
from backend.app.services.quiz_service import QuizService
from src.mcq_generation.mcq_builder import MCQBuilder
from src.nlp.sentence_extractor import SentenceExtractor
from src.question_generation.inference import GenerationResult, QuestionGenerator
from src.question_generation.integration import Phase1Phase2Integrator, QuestionContextPair

logger = get_backend_logger("quizgen.backend.generation_service")

SPEED_PRESETS: Dict[str, Tuple[int, int]] = {
    "fast": (2, 1),
    "balanced": (3, 1),
    "quality": (4, 2),
}


class GenerationService:
    """Executes single-pass NLP analysis, batched lazy Transformer QG, and cached MCQ validation."""

    def __init__(
        self,
        document_service: DocumentService,
        model_service: ModelService,
        quiz_service: QuizService,
        app_settings: Optional[BackendSettings] = None,
        mcq_builder: Optional[MCQBuilder] = None,
    ) -> None:
        self.settings = app_settings or settings
        self.document_service = document_service
        self.model_service = model_service
        self.quiz_service = quiz_service
        if mcq_builder is not None:
            self.mcq_builder = mcq_builder
        else:
            spacy_nlp = getattr(self.document_service.preprocessor, "spacy_nlp", None)
            cached_dist = CachedDistractorGenerator(spacy_nlp=spacy_nlp)
            self.mcq_builder = MCQBuilder(
                distractor_generator=cached_dist,
                max_distractor_retries=1,
            )
        self._inference_lock = threading.Lock()

    def _extract_chunked_phase1_bundle(
        self,
        full_text: str,
        requested_questions: int,
    ) -> Dict[str, Any]:
        """Runs a single spaCy pass over the document and slices sentences into chunks cleanly."""
        prep_full = self.document_service.preprocessor.process_text(full_text)

        global_keywords_raw = self.document_service.keyword_extractor.extract_keywords(
            text=prep_full.cleaned_text,
            method="tfidf",
            top_k=max(12, min(30, requested_questions * 2)),
            sentences=[s.cleaned for s in prep_full.sentences],
        )
        global_keywords = [k.keyword for k in global_keywords_raw]
        global_entities = [
            {"text": ent["text"], "label": ent["label"]}
            for ent in prep_full.all_entities
        ]

        # Build sentence chunks directly from prep_full.sentences without re-running spaCy
        target_words = self.settings.chunk_target_words
        sentence_chunks: List[List[Any]] = []
        current_chunk: List[Any] = []
        current_words = 0
        for sent in prep_full.sentences:
            if not sent.original.strip():
                continue
            w_cnt = len(sent.original.split())
            if current_chunk and current_words + w_cnt > target_words:
                sentence_chunks.append(current_chunk)
                current_chunk = [sent]
                current_words = w_cnt
            else:
                current_chunk.append(sent)
                current_words += w_cnt
        if current_chunk:
            sentence_chunks.append(current_chunk)

        chunks_count = max(1, len(sentence_chunks))
        per_chunk_top_n = max(4, min(12, (requested_questions * 3) // chunks_count + 3))
        sent_extractor = SentenceExtractor(default_top_n=per_chunk_top_n)

        merged_sentences: List[Dict[str, Any]] = []
        seen_sentences: set[str] = set()
        for sent_slice in sentence_chunks or [prep_full.sentences]:
            chunk_text = " ".join(s.cleaned for s in sent_slice)
            imp_list = sent_extractor.extract_important_sentences(
                text=chunk_text or prep_full.cleaned_text,
                sentences=sent_slice,
                keywords=global_keywords_raw,
                top_n=per_chunk_top_n,
            )
            for item in imp_list:
                norm_s = " ".join(item.sentence.lower().split())
                if norm_s and norm_s not in seen_sentences:
                    seen_sentences.add(norm_s)
                    merged_sentences.append(item.to_dict())

        merged_sentences.sort(key=lambda s: float(s.get("score", 0.0)), reverse=True)

        return {
            "chunks_count": chunks_count,
            "extracted_text": full_text,
            "total_sentences": prep_full.total_sentences,
            "original_sentences": [s.original for s in prep_full.sentences],
            "noun_chunks": prep_full.all_noun_chunks,
            "keywords": global_keywords,
            "entities": global_entities,
            "important_sentences": merged_sentences,
        }

    @staticmethod
    def _batch_generate_questions(
        generator: QuestionGenerator,
        pairs: Sequence[QuestionContextPair],
        num_beams: int,
        batch_size: int = 6,
    ) -> List[GenerationResult]:
        """Batches initial Seq2Seq generation and regenerates only invalid candidates."""
        if not pairs:
            return []

        results: List[GenerationResult] = []
        max_len = generator.max_input_length
        max_new = generator.max_target_length
        raw_tok = generator.tokenizer.tokenizer

        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            prompts = [
                f"generate question: context: {' '.join(p.context.strip().split())} answer: {' '.join(p.answer.strip().split())}"
                for p in chunk
            ]
            encoded = raw_tok(
                prompts,
                max_length=max_len,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(generator.device)
            attention_mask = encoded["attention_mask"].to(generator.device)

            t0 = time.perf_counter()
            with torch.inference_mode():
                output_ids = generator.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new,
                    num_beams=num_beams,
                    early_stopping=True,
                    no_repeat_ngram_size=2,
                    use_cache=True,
                )
            batch_elapsed = time.perf_counter() - t0
            per_item_time = round(batch_elapsed / max(1, len(chunk)), 4)

            decoded_raw = generator.tokenizer.batch_decode(output_ids)
            for pair, raw_q in zip(chunk, decoded_raw):
                post_q = QuestionGenerator._post_process_question(raw_q)
                norm_q = QuestionGenerator.normalize_interrogative_word(
                    post_q, answer=pair.answer, context=pair.context
                )
                is_clean, issues = generator._score_candidate(norm_q, pair.answer, context=pair.context)
                if is_clean:
                    results.append(
                        GenerationResult(
                            generated_question=norm_q,
                            context=pair.context,
                            answer=pair.answer,
                            status="success",
                            metadata={
                                "batched": True,
                                "time_seconds": per_item_time,
                                "quality_passed": True,
                            },
                        )
                    )
                else:
                    # Only fall back to multi-attempt regeneration for failed candidates
                    regen_res = generator.generate(
                        context=pair.context,
                        answer=pair.answer,
                        num_beams=num_beams,
                        max_regeneration_attempts=1,
                    )
                    results.append(regen_res)

        return results

    def _generate_sync(self, request: GenerationRequest) -> GenerationResponse:
        wall_start = time.perf_counter()

        preset_beams, preset_retries = SPEED_PRESETS.get(request.speed_mode, (2, 1))
        effective_beams = request.num_beams if request.num_beams is not None else preset_beams
        effective_retries = (
            request.max_distractor_retries
            if request.max_distractor_retries is not None
            else preset_retries
        )

        if request.document_id:
            doc_record = self.document_service.get_document(request.document_id)
            doc_name = doc_record.filename
            source_text = doc_record.extracted_text
            source_doc_id = doc_record.document_id
            if (
                doc_record.cached_phase1_bundle is not None
                and len(doc_record.cached_phase1_bundle.get("important_sentences", []))
                >= request.num_questions
            ):
                phase1_bundle = doc_record.cached_phase1_bundle
            else:
                phase1_bundle = self._extract_chunked_phase1_bundle(
                    full_text=source_text,
                    requested_questions=request.num_questions,
                )
                doc_record.cached_phase1_bundle = phase1_bundle
        else:
            source_text = str(request.raw_text or "").strip()
            doc_name = (request.document_name or "Study Notes").strip() or "Study Notes"
            source_doc_id = None
            phase1_bundle = self._extract_chunked_phase1_bundle(
                full_text=source_text,
                requested_questions=request.num_questions,
            )

        candidate_cap = min(max(request.num_questions * 2 + 2, request.num_questions + 3), 50)
        max_q_per_sentence = 1 if len(phase1_bundle["important_sentences"]) >= request.num_questions else 2

        with self._inference_lock:
            loaded_entry = self.model_service.get_generator(request.model_id)
            integrator = Phase1Phase2Integrator(generator=loaded_entry.generator)
            pairs = integrator.match_answers_to_sentences(
                important_sentences=phase1_bundle["important_sentences"],
                keywords=phase1_bundle["keywords"],
                entities=phase1_bundle["entities"],
                max_questions_per_sentence=max_q_per_sentence,
                noun_chunks=phase1_bundle["noun_chunks"],
            )[:candidate_cap]

            if not pairs:
                raise GenerationFailedError(
                    "No answerable concepts could be extracted from this document."
                )

            accepted_mcqs: List[Dict[str, Any]] = []
            rejected_mcqs: List[Dict[str, Any]] = []
            rejection_counts: Counter[str] = Counter()
            seen_questions: set[str] = set()
            difficulty_matched: List[Dict[str, Any]] = []
            difficulty_fallback: List[Dict[str, Any]] = []
            candidates_generated = 0

            # Generate first target slice in one batch, and only generate surplus pairs if needed
            batch_window = min(len(pairs), request.num_questions + 2)
            cursor = 0
            while cursor < len(pairs):
                chunk_pairs = pairs[cursor : cursor + batch_window]
                cursor += len(chunk_pairs)

                gen_results = self._batch_generate_questions(
                    generator=loaded_entry.generator,
                    pairs=chunk_pairs,
                    num_beams=effective_beams,
                    batch_size=len(chunk_pairs),
                )

                for pair, gen_res in zip(chunk_pairs, gen_results):
                    candidates_generated += 1
                    if gen_res.status != "success" or not gen_res.generated_question.strip():
                        reason = gen_res.error_message or "Question generation failed quality gate."
                        rejection_counts[reason] += 1
                        continue

                    norm_q = " ".join(gen_res.generated_question.lower().split())
                    if norm_q in seen_questions:
                        continue
                    seen_questions.add(norm_q)

                    mcq_obj = self.mcq_builder.construct_mcq(
                        question=gen_res.generated_question,
                        context=pair.context,
                        intended_answer=pair.answer,
                        document_text=source_text,
                        phase1_keywords=phase1_bundle["keywords"],
                        shuffle_options=True,
                        max_retries=effective_retries,
                    )
                    mcq_dict = mcq_obj.to_dict()

                    if mcq_obj.status == "validated":
                        accepted_mcqs.append(mcq_dict)
                        if request.difficulty == "Any" or mcq_obj.difficulty == request.difficulty:
                            difficulty_matched.append(mcq_dict)
                        else:
                            difficulty_fallback.append(mcq_dict)
                    else:
                        rejected_mcqs.append(mcq_dict)
                        for err in mcq_obj.errors or ["Validation rejected question."]:
                            rejection_counts[err] += 1

                if request.difficulty == "Any" and len(accepted_mcqs) >= request.num_questions:
                    break
                if request.difficulty != "Any" and len(difficulty_matched) >= request.num_questions:
                    break

                # Fetch smaller follow-up batches if initial batch had rejections
                batch_window = max(2, request.num_questions - len(accepted_mcqs) + 1)

        selected_mcqs = (
            accepted_mcqs[: request.num_questions]
            if request.difficulty == "Any"
            else (difficulty_matched + difficulty_fallback)[: request.num_questions]
        )

        if not selected_mcqs:
            raise GenerationFailedError(
                "Could not generate valid 4-option MCQs supported by this document. "
                "Try uploading richer educational paragraphs or a longer document."
            )

        stored_quiz = self.quiz_service.create_quiz(
            document_name=doc_name,
            model_id=loaded_entry.config.model_id,
            model_name=loaded_entry.config.display_name,
            validated_mcqs=selected_mcqs,
        )

        processed_total = len(accepted_mcqs) + len(rejected_mcqs)
        val_rate = round((len(accepted_mcqs) / processed_total) * 100.0, 2) if processed_total else 0.0
        diff_dist = dict(sorted(Counter(m["difficulty"] for m in selected_mcqs).items()))
        elapsed = round(time.perf_counter() - wall_start, 3)

        stats = GenerationStats(
            chunks_processed=phase1_bundle["chunks_count"],
            sentences_analyzed=phase1_bundle["total_sentences"],
            candidate_questions_generated=candidates_generated,
            total_mcqs_processed=processed_total,
            accepted_mcqs=len(selected_mcqs),
            rejected_mcqs=len(rejected_mcqs),
            validation_rate_pct=val_rate,
            difficulty_distribution=diff_dist,
            rejection_reasons_summary=dict(sorted(rejection_counts.items())),
            difficulty_filter_applied=request.difficulty,
            generation_time_seconds=elapsed,
        )

        return GenerationResponse(
            quiz_id=stored_quiz.quiz_id,
            document_id=source_doc_id,
            document_name=doc_name,
            model_id=loaded_entry.config.model_id,
            model_name=loaded_entry.config.display_name,
            requested_questions=request.num_questions,
            generated_count=len(selected_mcqs),
            rejected_count=len(rejected_mcqs),
            validation_rate_pct=val_rate,
            stats=stats,
            quiz_url=f"{self.settings.api_v1_prefix}/quizzes/{stored_quiz.quiz_id}",
        )

    async def generate_quiz(self, request: GenerationRequest) -> GenerationResponse:
        """Runs synchronous ML inference in a worker thread with a bounded timeout."""
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._generate_sync, request),
                timeout=self.settings.generation_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise GenerationTimeoutError(self.settings.generation_timeout_seconds) from exc
