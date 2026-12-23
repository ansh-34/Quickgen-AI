import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const pushMock = vi.fn();
let currentParams: Record<string, string> = {};

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: pushMock }),
  useParams: () => currentParams,
  usePathname: () => "/",
}));

vi.mock("next/link", () => ({
  default: ({ href, children, ...props }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...props}>
      {children}
    </a>
  ),
}));

const apiMocks = vi.hoisted(() => ({
  fetchHealth: vi.fn(),
  fetchModels: vi.fn(),
  fetchModelStatus: vi.fn(),
  uploadDocument: vi.fn(),
  generateQuiz: vi.fn(),
  fetchQuiz: vi.fn(),
  submitQuiz: vi.fn(),
  fetchQuizResults: vi.fn(),
  extractApiError: vi.fn((err: unknown) =>
    err instanceof Error ? err : new Error("Unexpected error")
  ),
}));

vi.mock("@/lib/api-client", () => apiMocks);

import LandingPage from "@/app/page";
import GenerateQuizPage from "@/app/generate/page";
import QuizAttemptPage from "@/app/quiz/[quizId]/page";
import ResultsPage from "@/app/results/[quizId]/page";
import { validateClientFile } from "@/components/document-dropzone";

function renderWithQueryClient(ui: React.ReactElement) {
  const qc = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  });
  return render(<QueryClientProvider client={qc}>{ui}</QueryClientProvider>);
}

const SAMPLE_MODELS = {
  default_model_id: "flan-t5-base",
  models: [
    {
      model_id: "flan-t5-base",
      display_name: "FLAN-T5-base",
      description: "Default instruction-tuned Seq2Seq model.",
      architecture: "T5ForConditionalGeneration",
      parameter_count: 247577856,
      is_default: true,
      available: true,
      loaded: false,
    },
    {
      model_id: "t5-base",
      display_name: "T5-base",
      description: "223M general Seq2Seq model.",
      architecture: "T5ForConditionalGeneration",
      parameter_count: 222903552,
      is_default: false,
      available: true,
      loaded: false,
    },
    {
      model_id: "t5-small",
      display_name: "T5-small",
      description: "Fast 60M baseline.",
      architecture: "T5ForConditionalGeneration",
      parameter_count: 60506624,
      is_default: false,
      available: true,
      loaded: false,
    },
    {
      model_id: "bart-base",
      display_name: "BART-base",
      description: "Fresh BART rerun checkpoint.",
      architecture: "BartForConditionalGeneration",
      parameter_count: 139420416,
      is_default: false,
      available: true,
      loaded: false,
    },
  ],
};

describe("QuizGen AI Frontend", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    currentParams = {};
    apiMocks.fetchHealth.mockResolvedValue({
      status: "ok",
      version: "1.0.0",
      device: "cpu",
      cuda_available: false,
      default_model_id: "flan-t5-base",
      available_models_count: 4,
      loaded_model_id: null,
      model_service_status: "ready",
    });
    apiMocks.fetchModels.mockResolvedValue(SAMPLE_MODELS);
    apiMocks.fetchModelStatus.mockResolvedValue({
      model_id: "flan-t5-base",
      display_name: "FLAN-T5-base",
      architecture: "T5ForConditionalGeneration",
      parameter_count: 247577856,
      is_default: true,
      available: true,
      loaded: false,
      device: null,
    });
  });

  it("renders landing page branding, CTA, steps, and supported document formats", () => {
    renderWithQueryClient(<LandingPage />);
    expect(
      screen.getByText(/Turn Study Documents Into Validated Practice Quizzes/i)
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Generate Quiz/i })).toHaveAttribute("href", "/generate");
    expect(screen.getByRole("heading", { name: /How It Works/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /Supported Document Formats/i })).toBeInTheDocument();
    expect(screen.getByText("PDF")).toBeInTheDocument();
    expect(screen.getByText("DOCX")).toBeInTheDocument();
    expect(screen.getByText("PPTX")).toBeInTheDocument();
    expect(screen.getByText("TXT")).toBeInTheDocument();
  });

  it("validates uploaded files client-side before API upload", () => {
    const validPdf = new File(["%PDF-1.4 content"], "notes.pdf", { type: "application/pdf" });
    expect(validateClientFile(validPdf)).toBeNull();

    const invalidExe = new File(["MZ"], "malware.exe", { type: "application/octet-stream" });
    expect(validateClientFile(invalidExe)).toMatch(/Unsupported file type/i);

    const emptyTxt = new File([], "empty.txt", { type: "text/plain" });
    expect(validateClientFile(emptyTxt)).toMatch(/empty/i);
  });

  it("handles document upload, model selection defaulting to FLAN-T5-base, and quiz generation", async () => {
    apiMocks.uploadDocument.mockResolvedValue({
      document_id: "doc_123",
      filename: "biology.pdf",
      file_type: ".pdf",
      file_size_bytes: 2048,
      char_count: 900,
      word_count: 150,
      sentence_count: 8,
      paragraph_count: 3,
      keywords_preview: ["photosynthesis", "chloroplast"],
      suggested_max_questions: 5,
      extracted_preview: "Photosynthesis converts light energy into chemical energy...",
      created_at: "2026-12-03T00:00:00Z",
    });

    apiMocks.generateQuiz.mockResolvedValue({
      quiz_id: "quiz_abc",
      document_id: "doc_123",
      document_name: "biology.pdf",
      model_id: "bart-base",
      model_name: "BART-base",
      requested_questions: 3,
      generated_count: 3,
      rejected_count: 0,
      validation_rate_pct: 100,
      stats: {
        chunks_processed: 1,
        sentences_analyzed: 8,
        candidate_questions_generated: 4,
        total_mcqs_processed: 3,
        accepted_mcqs: 3,
        rejected_mcqs: 0,
        validation_rate_pct: 100,
        difficulty_distribution: { Easy: 2, Medium: 1 },
        rejection_reasons_summary: {},
        difficulty_filter_applied: "Any",
        generation_time_seconds: 1.4,
      },
      quiz_url: "/api/v1/quizzes/quiz_abc",
    });

    renderWithQueryClient(<GenerateQuizPage />);

    // Default model is flan-t5-base
    const modelSelect = (await screen.findByLabelText(/Model selection/i)) as HTMLSelectElement;
    await waitFor(() => {
      expect(modelSelect.value).toBe("flan-t5-base");
    });

    // Submitting before document upload shows validation alert
    fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/upload and extract a study document/i);

    // Upload valid PDF
    const fileInput = screen.getByTestId("document-file-input") as HTMLInputElement;
    const pdfFile = new File(["%PDF-1.4 biology lecture"], "biology.pdf", {
      type: "application/pdf",
    });
    fireEvent.change(fileInput, { target: { files: [pdfFile] } });

    expect(await screen.findByText("biology.pdf")).toBeInTheDocument();
    expect(screen.getByText("photosynthesis")).toBeInTheDocument();

    // Switch model to bart-base and set 3 questions
    fireEvent.change(modelSelect, { target: { value: "bart-base" } });
    const countInput = screen.getByLabelText(/Number of Questions/i) as HTMLInputElement;
    fireEvent.change(countInput, { target: { value: "3" } });

    fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }));

    await waitFor(() => {
      expect(apiMocks.generateQuiz).toHaveBeenCalledWith({
        document_id: "doc_123",
        model_id: "bart-base",
        num_questions: 3,
        difficulty: "Any",
        speed_mode: "fast",
      });
      expect(pushMock).toHaveBeenCalledWith("/quiz/quiz_abc");
    });
  });

  it("displays backend unavailable error banner cleanly when models API fails", async () => {
    apiMocks.fetchModels.mockRejectedValue(
      new Error("Unable to reach the QuizGen AI backend server.")
    );
    renderWithQueryClient(<GenerateQuizPage />);
    expect(await screen.findByText(/Backend Server Unavailable/i)).toBeInTheDocument();
    expect(screen.getByText(/Unable to reach the QuizGen AI backend server/i)).toBeInTheDocument();
  });

  it("renders interactive quiz navigation, answer selection, confirmation, and submission", async () => {
    currentParams = { quizId: "quiz_abc" };
    apiMocks.fetchQuiz.mockResolvedValue({
      quiz_id: "quiz_abc",
      document_name: "biology.pdf",
      model_id: "flan-t5-base",
      model_name: "FLAN-T5-base",
      total_questions: 2,
      created_at: "2026-12-03T00:00:00Z",
      questions: [
        {
          question_id: "q1",
          index: 1,
          question: "Where does photosynthesis primarily occur in plant cells?",
          options: ["Mitochondria", "Chloroplasts", "Ribosomes", "Lysosomes"],
          difficulty: "Easy",
        },
        {
          question_id: "q2",
          index: 2,
          question: "Which pigment captures light energy?",
          options: ["Hemoglobin", "Chlorophyll", "Melanin", "Keratin"],
          difficulty: "Medium",
        },
      ],
    });
    apiMocks.submitQuiz.mockResolvedValue({
      quiz_id: "quiz_abc",
      document_name: "biology.pdf",
      model_id: "flan-t5-base",
      model_name: "FLAN-T5-base",
      total_questions: 2,
      correct_answers: 1,
      incorrect_answers: 0,
      unanswered_questions: 1,
      score: 1,
      percentage: 50,
      submitted_at: "2026-12-03T00:05:00Z",
      results: [],
    });

    renderWithQueryClient(<QuizAttemptPage />);

    expect(
      await screen.findByText(/Where does photosynthesis primarily occur/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Question 1 of 2/i)).toBeInTheDocument();

    // Select an answer for Question 1
    fireEvent.click(screen.getByRole("radio", { name: /Chloroplasts/i }));
    expect(screen.getByText(/1 of 2 answered/i)).toBeInTheDocument();

    // Navigate to Question 2
    fireEvent.click(screen.getByRole("button", { name: /^Next$/i }));
    expect(screen.getByText(/Which pigment captures light energy/i)).toBeInTheDocument();

    // Submit confirmation dialog
    const submitButtons = screen.getAllByRole("button", { name: /Submit Quiz/i });
    fireEvent.click(submitButtons[0]);
    expect(await screen.findByRole("dialog")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Confirm & Submit/i }));
    await waitFor(() => {
      expect(apiMocks.submitQuiz).toHaveBeenCalledWith("quiz_abc", {
        answers: { q1: "Chloroplasts" },
      });
      expect(pushMock).toHaveBeenCalledWith("/results/quiz_abc");
    });
  });

  it("renders quiz results scorecard, question breakdown, answers, and explanations", async () => {
    currentParams = { quizId: "quiz_abc" };
    apiMocks.fetchQuizResults.mockResolvedValue({
      quiz_id: "quiz_abc",
      document_name: "biology.pdf",
      model_id: "flan-t5-base",
      model_name: "FLAN-T5-base",
      total_questions: 2,
      correct_answers: 1,
      incorrect_answers: 1,
      unanswered_questions: 0,
      score: 1,
      percentage: 50,
      submitted_at: "2026-12-03T00:05:00Z",
      results: [
        {
          question_id: "q1",
          index: 1,
          question: "Where does photosynthesis occur?",
          options: ["Mitochondria", "Chloroplasts", "Ribosomes", "Golgi body"],
          user_selected_answer: "Chloroplasts",
          correct_answer: "Chloroplasts",
          is_correct: true,
          is_unanswered: false,
          difficulty: "Easy",
          explanation: "Correct answer is 'Chloroplasts'.",
          source_context: "Photosynthesis takes place inside chloroplasts.",
        },
        {
          question_id: "q2",
          index: 2,
          question: "Which pigment absorbs sunlight?",
          options: ["Hemoglobin", "Chlorophyll", "Myosin", "Insulin"],
          user_selected_answer: "Hemoglobin",
          correct_answer: "Chlorophyll",
          is_correct: false,
          is_unanswered: false,
          difficulty: "Medium",
          explanation: "Correct answer is 'Chlorophyll'.",
          source_context: "Chlorophyll absorbs light energy in leaves.",
        },
      ],
    });

    renderWithQueryClient(<ResultsPage />);

    expect(await screen.findByText(/1 \/ 2/i)).toBeInTheDocument();
    expect(screen.getByText(/\(50\.0%\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Where does photosynthesis occur\?/i)).toBeInTheDocument();
    expect(screen.getByText(/Photosynthesis takes place inside chloroplasts/i)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Generate Another Quiz/i })).toHaveAttribute(
      "href",
      "/generate"
    );
  });

  it("supports Hybrid RAG topic query submission and citation badges in results", async () => {
    const file = new File(["ACID transactions ensure durability."], "dbms.txt", {
      type: "text/plain",
    });
    apiMocks.uploadDocument.mockResolvedValue({
      document_id: "doc_rag",
      filename: "dbms.txt",
      file_type: ".txt",
      file_size_bytes: 512,
      char_count: 300,
      word_count: 45,
      sentence_count: 5,
      paragraph_count: 2,
      keywords_preview: ["ACID", "transactions"],
      suggested_max_questions: 5,
      extracted_preview: "ACID transactions ensure durability...",
      created_at: "2026-12-23T00:00:00Z",
    });
    apiMocks.generateQuiz.mockResolvedValue({
      quiz_id: "quiz_rag",
      document_id: "doc_rag",
      document_name: "dbms.txt",
      model_id: "flan-t5-base",
      model_name: "FLAN-T5-base",
      requested_questions: 2,
      generated_count: 2,
      rejected_count: 0,
      validation_rate_pct: 100,
      stats: {
        chunks_processed: 2,
        sentences_analyzed: 5,
        candidate_questions_generated: 2,
        total_mcqs_processed: 2,
        accepted_mcqs: 2,
        rejected_mcqs: 0,
        validation_rate_pct: 100,
        difficulty_distribution: { Medium: 2 },
        rejection_reasons_summary: {},
        difficulty_filter_applied: "Any",
        generation_time_seconds: 1.5,
        rag_enabled: true,
        topic_query: "ACID transactions",
        retrieval_mode: "hybrid",
        retrieved_chunks_count: 2,
        total_indexed_chunks: 4,
      },
      quiz_url: "/api/v1/quizzes/quiz_rag",
    });

    const { container } = renderWithQueryClient(<GenerateQuizPage />);
    const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement;
    fireEvent.change(fileInput, { target: { files: [file] } });
    expect(await screen.findByText(/dbms\.txt/i)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/Focus Topic/i), {
      target: { value: "ACID transactions" },
    });
    fireEvent.change(screen.getByLabelText(/RAG retrieval mode/i), {
      target: { value: "dense" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }));

    await waitFor(() => {
      expect(apiMocks.generateQuiz).toHaveBeenCalledWith({
        document_id: "doc_rag",
        model_id: "flan-t5-base",
        num_questions: 5,
        difficulty: "Any",
        speed_mode: "fast",
        topic_query: "ACID transactions",
        retrieval_mode: "dense",
        retrieval_top_k: 5,
      });
    });

    currentParams = { quizId: "quiz_rag" };
    apiMocks.fetchQuizResults.mockResolvedValue({
      quiz_id: "quiz_rag",
      document_name: "dbms.txt",
      model_id: "flan-t5-base",
      model_name: "FLAN-T5-base",
      total_questions: 1,
      correct_answers: 1,
      incorrect_answers: 0,
      unanswered_questions: 0,
      score: 1,
      percentage: 100,
      submitted_at: "2026-12-23T00:05:00Z",
      results: [
        {
          question_id: "q1",
          index: 1,
          question: "What guarantees database durability?",
          options: ["ACID transactions", "TCP", "HTTP", "UDP"],
          user_selected_answer: "ACID transactions",
          correct_answer: "ACID transactions",
          is_correct: true,
          is_unanswered: false,
          difficulty: "Medium",
          explanation: "ACID transactions enforce durability.",
          source_context: "ACID transactions ensure durability.",
          source_document: "dbms.txt",
          source_chunk_id: "doc_rag_c0",
          retrieval_score: 0.98,
        },
      ],
    });
    renderWithQueryClient(<ResultsPage />);
    expect(await screen.findByText(/Chunk doc_rag_c0 · Rel 0.98/i)).toBeInTheDocument();
  });
});
