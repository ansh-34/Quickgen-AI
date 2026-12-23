export type DifficultyOption = "Any" | "Easy" | "Medium" | "Hard";
export type SpeedModeOption = "fast" | "balanced" | "quality";
export type RetrievalModeOption = "hybrid" | "dense" | "bm25";

export interface HealthResponse {
  status: string;
  version: string;
  device: string;
  cuda_available: boolean;
  default_model_id: string;
  available_models_count: number;
  loaded_model_id: string | null;
  model_service_status: string;
}

export interface ModelSummary {
  model_id: string;
  display_name: string;
  description: string;
  architecture: string;
  parameter_count: number;
  is_default: boolean;
  available: boolean;
  loaded: boolean;
}

export interface ModelsListResponse {
  default_model_id: string;
  models: ModelSummary[];
}

export interface ModelStatusResponse {
  model_id: string;
  display_name: string;
  architecture: string;
  parameter_count: number;
  is_default: boolean;
  available: boolean;
  loaded: boolean;
  device: string | null;
}

export interface DocumentUploadResponse {
  document_id: string;
  filename: string;
  file_type: string;
  file_size_bytes: number;
  char_count: number;
  word_count: number;
  sentence_count: number;
  paragraph_count: number;
  keywords_preview: string[];
  suggested_max_questions: number;
  extracted_preview: string;
  created_at: string;
}

export interface GenerationRequest {
  document_id?: string | null;
  document_ids?: string[] | null;
  raw_text?: string | null;
  document_name?: string | null;
  model_id: string;
  num_questions: number;
  difficulty: DifficultyOption;
  speed_mode?: SpeedModeOption;
  num_beams?: number;
  max_distractor_retries?: number;
  topic_query?: string | null;
  retrieval_mode?: RetrievalModeOption;
  retrieval_top_k?: number;
}

export interface GenerationStats {
  chunks_processed: number;
  sentences_analyzed: number;
  candidate_questions_generated: number;
  total_mcqs_processed: number;
  accepted_mcqs: number;
  rejected_mcqs: number;
  validation_rate_pct: number;
  difficulty_distribution: Record<string, number>;
  rejection_reasons_summary: Record<string, number>;
  difficulty_filter_applied: string;
  generation_time_seconds: number;
  rag_enabled?: boolean;
  topic_query?: string | null;
  retrieval_mode?: string | null;
  retrieved_chunks_count?: number;
  total_indexed_chunks?: number;
}

export interface GenerationResponse {
  quiz_id: string;
  document_id: string | null;
  document_name: string;
  model_id: string;
  model_name: string;
  requested_questions: number;
  generated_count: number;
  rejected_count: number;
  validation_rate_pct: number;
  stats: GenerationStats;
  quiz_url: string;
}

export interface QuizQuestionPublic {
  question_id: string;
  index: number;
  question: string;
  options: string[];
  difficulty: string;
}

export interface QuizPublicResponse {
  quiz_id: string;
  document_name: string;
  model_id: string;
  model_name: string;
  total_questions: number;
  created_at: string;
  questions: QuizQuestionPublic[];
}

export interface QuizSubmissionRequest {
  answers: Record<string, string | null>;
}

export interface QuestionResultDetail {
  question_id: string;
  index: number;
  question: string;
  options: string[];
  user_selected_answer: string | null;
  correct_answer: string;
  is_correct: boolean;
  is_unanswered: boolean;
  difficulty: string;
  explanation: string;
  source_context: string;
  source_document?: string | null;
  source_chunk_id?: string | null;
  retrieval_score?: number | null;
}

export interface QuizSubmissionResponse {
  quiz_id: string;
  document_name: string;
  model_id: string;
  model_name: string;
  total_questions: number;
  correct_answers: number;
  incorrect_answers: number;
  unanswered_questions: number;
  score: number;
  percentage: number;
  submitted_at: string;
  results: QuestionResultDetail[];
}

export interface ApiErrorPayload {
  detail: string;
  error_code?: string;
}
