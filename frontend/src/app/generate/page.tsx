"use client";

import * as React from "react";
import { useRouter } from "next/navigation";
import { zodResolver } from "@hookform/resolvers/zod";
import { useMutation, useQuery } from "@tanstack/react-query";
import { AlertCircle, Cpu, Loader2, RefreshCw, Sparkles } from "lucide-react";
import { useForm } from "react-hook-form";
import { toast } from "sonner";
import { z } from "zod";

import { DocumentDropzone } from "@/components/document-dropzone";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input, Label, Select } from "@/components/ui/form-controls";
import { Progress } from "@/components/ui/progress";
import {
  extractApiError,
  fetchModels,
  fetchModelStatus,
  generateQuiz,
  uploadDocument,
} from "@/lib/api-client";
import { formatParamCount } from "@/lib/utils";
import type {
  DifficultyOption,
  DocumentUploadResponse,
  RetrievalModeOption,
  SpeedModeOption,
} from "@/types/api";

const generationFormSchema = z.object({
  model_id: z.string().min(1, "Please select a Transformer model."),
  num_questions: z.coerce
    .number()
    .int("Question count must be a whole number.")
    .min(1, "Generate at least 1 question.")
    .max(25, "Maximum 25 questions per quiz."),
  difficulty: z.enum(["Any", "Easy", "Medium", "Hard"]),
  speed_mode: z.enum(["fast", "balanced", "quality"]),
  topic_query: z.string().max(200, "Topic query must be under 200 characters.").optional(),
  retrieval_mode: z.enum(["hybrid", "dense", "bm25"]).optional(),
});

type GenerationFormValues = z.infer<typeof generationFormSchema>;

const PROGRESS_STAGES = [
  "Analyzing extracted document & ranking key sentences...",
  "Loading Transformer model checkpoint...",
  "Generating contextual questions & 3 semantic distractors...",
  "Running 4-option validation & quality checks...",
];

export default function GenerateQuizPage() {
  const router = useRouter();
  const [uploadedDoc, setUploadedDoc] = React.useState<DocumentUploadResponse | null>(null);
  const [uploadError, setUploadError] = React.useState<string | null>(null);
  const [generationError, setGenerationError] = React.useState<string | null>(null);
  const [progressStageIndex, setProgressStageIndex] = React.useState(0);

  const modelsQuery = useQuery({
    queryKey: ["models-list"],
    queryFn: fetchModels,
  });

  const form = useForm<GenerationFormValues>({
    resolver: zodResolver(generationFormSchema),
    defaultValues: {
      model_id: "flan-t5-base",
      num_questions: 5,
      difficulty: "Any",
      speed_mode: "fast",
      topic_query: "",
      retrieval_mode: "hybrid",
    },
  });

  const selectedModelId = form.watch("model_id");

  const modelStatusQuery = useQuery({
    queryKey: ["model-status", selectedModelId],
    queryFn: () => fetchModelStatus(selectedModelId),
    enabled: Boolean(selectedModelId) && !modelsQuery.isError,
    retry: false,
  });

  React.useEffect(() => {
    if (modelsQuery.data?.default_model_id) {
      const current = form.getValues("model_id");
      if (!current) {
        form.setValue("model_id", modelsQuery.data.default_model_id);
      }
    }
  }, [modelsQuery.data, form]);

  React.useEffect(() => {
    if (uploadedDoc) {
      const currentCount = form.getValues("num_questions");
      if (currentCount > uploadedDoc.suggested_max_questions) {
        form.setValue("num_questions", uploadedDoc.suggested_max_questions);
      }
    }
  }, [uploadedDoc, form]);

  const uploadMutation = useMutation({
    mutationFn: (file: File) => uploadDocument(file),
    onSuccess: (doc) => {
      setUploadError(null);
      setGenerationError(null);
      setUploadedDoc(doc);
      toast.success(`Extracted ${doc.sentence_count} sentences from ${doc.filename}.`);
    },
    onError: (err) => {
      const apiErr = extractApiError(err);
      setUploadError(apiErr.message);
      toast.error(apiErr.message);
    },
  });

  const generateMutation = useMutation({
    mutationFn: (payload: Parameters<typeof generateQuiz>[0]) => generateQuiz(payload),
    onSuccess: (res) => {
      setGenerationError(null);
      toast.success(`Generated ${res.generated_count} validated MCQs!`);
      router.push(`/quiz/${res.quiz_id}`);
    },
    onError: (err) => {
      const apiErr = extractApiError(err);
      setGenerationError(apiErr.message);
      toast.error(apiErr.message);
    },
  });

  React.useEffect(() => {
    if (!generateMutation.isPending) {
      setProgressStageIndex(0);
      return;
    }
    const timer = window.setInterval(() => {
      setProgressStageIndex((prev) => Math.min(PROGRESS_STAGES.length - 1, prev + 1));
    }, 3500);
    return () => window.clearInterval(timer);
  }, [generateMutation.isPending]);

  const selectedModelMeta = modelsQuery.data?.models.find(
    (m) => m.model_id === selectedModelId
  );
  const maxAllowedQuestions = uploadedDoc
    ? Math.max(1, Math.min(25, uploadedDoc.suggested_max_questions))
    : 25;

  const onSubmit = form.handleSubmit((values) => {
    if (!uploadedDoc) {
      const msg = "Please upload and extract a study document before generating a quiz.";
      setGenerationError(msg);
      toast.error(msg);
      return;
    }
    if (selectedModelMeta && !selectedModelMeta.available) {
      const msg = `Model '${selectedModelMeta.display_name}' checkpoint is unavailable on the server.`;
      setGenerationError(msg);
      toast.error(msg);
      return;
    }
    setGenerationError(null);
    const trimmedTopic = values.topic_query?.trim();
    generateMutation.mutate({
      document_id: uploadedDoc.document_id,
      model_id: values.model_id,
      num_questions: Math.min(values.num_questions, maxAllowedQuestions),
      difficulty: values.difficulty as DifficultyOption,
      speed_mode: values.speed_mode as SpeedModeOption,
      ...(trimmedTopic
        ? {
            topic_query: trimmedTopic,
            retrieval_mode: (values.retrieval_mode || "hybrid") as RetrievalModeOption,
            retrieval_top_k: 5,
          }
        : {}),
    });
  });

  const progressPercent = generateMutation.isPending
    ? ((progressStageIndex + 1) / PROGRESS_STAGES.length) * 92
    : 0;

  return (
    <div className="mx-auto max-w-4xl space-y-6 px-4 py-10 sm:px-6">
      <div className="space-y-2">
        <h1 className="text-3xl font-bold tracking-tight">Generate Educational Quiz</h1>
        <p className="text-sm text-muted-foreground sm:text-base">
          Upload study material, choose your fine-tuned Transformer model, and configure quiz
          parameters.
        </p>
      </div>

      {modelsQuery.isError && (
        <Card className="border-destructive/40 bg-destructive/5">
          <CardContent className="flex flex-col gap-3 p-5 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-start gap-3">
              <AlertCircle className="mt-0.5 h-5 w-5 text-destructive" />
              <div className="space-y-1">
                <p className="font-medium text-destructive">Backend Server Unavailable</p>
                <p className="text-sm text-muted-foreground">
                  {extractApiError(modelsQuery.error).message}
                </p>
              </div>
            </div>
            <Button variant="outline" size="sm" onClick={() => modelsQuery.refetch()}>
              <RefreshCw className="h-4 w-4" />
              Retry
            </Button>
          </CardContent>
        </Card>
      )}

      {/* Step 1: Document Upload */}
      <Card>
        <CardHeader>
          <CardTitle>1. Upload Study Material</CardTitle>
          <CardDescription>
            Files are validated, parsed cleanly in temporary storage, and deleted immediately after
            text extraction.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <DocumentDropzone
            uploadedDoc={uploadedDoc}
            isUploading={uploadMutation.isPending}
            uploadError={uploadError}
            onFileSelected={(file) => {
              setUploadError(null);
              uploadMutation.mutate(file);
            }}
            onValidationError={(msg) => {
              setUploadError(msg);
              toast.error(msg);
            }}
            onClearDocument={() => {
              setUploadedDoc(null);
              setUploadError(null);
              setGenerationError(null);
            }}
          />
        </CardContent>
      </Card>

      {/* Step 2: Model & Quiz Settings */}
      <Card>
        <CardHeader>
          <CardTitle>2. Configure Model &amp; Quiz Options</CardTitle>
          <CardDescription>
            FLAN-T5-base is selected by default; switch models anytime to compare question style.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form onSubmit={onSubmit} className="space-y-6">
            <div className="grid gap-5 sm:grid-cols-3">
              {/* Model Selection */}
              <div className="space-y-2 sm:col-span-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <Label htmlFor="model_id">Question Generation Model</Label>
                  {modelStatusQuery.data && (
                    <div className="flex items-center gap-2 text-xs">
                      <Badge
                        variant={modelStatusQuery.data.available ? "success" : "destructive"}
                      >
                        {modelStatusQuery.data.available ? "Checkpoint Ready" : "Unavailable"}
                      </Badge>
                      <Badge variant="outline">
                        {modelStatusQuery.data.loaded
                          ? `Loaded (${modelStatusQuery.data.device || "ready"})`
                          : "Loads on demand"}
                      </Badge>
                    </div>
                  )}
                </div>

                <Select
                  id="model_id"
                  aria-label="Model selection"
                  disabled={generateMutation.isPending || modelsQuery.isLoading}
                  {...form.register("model_id")}
                >
                  {(modelsQuery.data?.models ?? [
                    {
                      model_id: "flan-t5-base",
                      display_name: "FLAN-T5-base",
                      is_default: true,
                      parameter_count: 247577856,
                      available: true,
                    },
                    {
                      model_id: "t5-base",
                      display_name: "T5-base",
                      is_default: false,
                      parameter_count: 222903552,
                      available: true,
                    },
                    {
                      model_id: "t5-small",
                      display_name: "T5-small",
                      is_default: false,
                      parameter_count: 60506624,
                      available: true,
                    },
                    {
                      model_id: "bart-base",
                      display_name: "BART-base",
                      is_default: false,
                      parameter_count: 139420416,
                      available: true,
                    },
                  ]).map((model) => (
                    <option key={model.model_id} value={model.model_id} disabled={!model.available}>
                      {model.display_name}
                      {model.is_default ? " (Default)" : ""} — {formatParamCount(model.parameter_count)}
                      {!model.available ? " [Unavailable]" : ""}
                    </option>
                  ))}
                </Select>

                {selectedModelMeta && (
                  <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
                    <Cpu className="h-3.5 w-3.5 shrink-0" />
                    {selectedModelMeta.description}
                  </p>
                )}
              </div>

              {/* Question Count */}
              <div className="space-y-2">
                <Label htmlFor="num_questions">Number of Questions</Label>
                <Input
                  id="num_questions"
                  type="number"
                  min={1}
                  max={maxAllowedQuestions}
                  disabled={generateMutation.isPending}
                  {...form.register("num_questions")}
                />
                <p className="text-xs text-muted-foreground">
                  {uploadedDoc
                    ? `1 to ${maxAllowedQuestions} recommended for this document`
                    : "Upload a document to calculate suggested limit (max 25)"}
                </p>
                {form.formState.errors.num_questions && (
                  <p className="text-xs text-destructive">
                    {form.formState.errors.num_questions.message}
                  </p>
                )}
              </div>

              {/* Difficulty */}
              <div className="space-y-2">
                <Label htmlFor="difficulty">Difficulty Preference</Label>
                <Select
                  id="difficulty"
                  aria-label="Difficulty selector"
                  disabled={generateMutation.isPending}
                  {...form.register("difficulty")}
                >
                  <option value="Any">Balanced (All Difficulties)</option>
                  <option value="Easy">Easy (Recall &amp; Definitions)</option>
                  <option value="Medium">Medium (Conceptual Understanding)</option>
                  <option value="Hard">Hard (Analytical &amp; Multi-Clause)</option>
                </Select>
                <p className="text-xs text-muted-foreground">
                  Prioritizes questions matching your target difficulty.
                </p>
              </div>

              {/* Speed Mode */}
              <div className="space-y-2">
                <Label htmlFor="speed_mode">Generation Mode</Label>
                <Select
                  id="speed_mode"
                  aria-label="Generation speed mode"
                  disabled={generateMutation.isPending}
                  {...form.register("speed_mode")}
                >
                  <option value="fast">Fast (Recommended for CPU)</option>
                  <option value="balanced">Balanced (3 Beams)</option>
                  <option value="quality">High Quality (4 Beams)</option>
                </Select>
                <p className="text-xs text-muted-foreground">
                  Fast mode uses 2 beams &amp; capped retries for quick turnaround.
                </p>
              </div>

              {/* Focus Topic (Hybrid RAG) */}
              <div className="space-y-2 sm:col-span-2">
                <Label htmlFor="topic_query">Focus Topic (Hybrid RAG — Optional)</Label>
                <Input
                  id="topic_query"
                  type="text"
                  placeholder="e.g. Neural Networks & Backpropagation (leave blank for full document)"
                  disabled={generateMutation.isPending}
                  {...form.register("topic_query")}
                />
                <p className="text-xs text-muted-foreground">
                  Retrieves matching document chunks via BM25 + MiniLM vectors before generating MCQs.
                </p>
              </div>

              {/* Retrieval Mode */}
              <div className="space-y-2">
                <Label htmlFor="retrieval_mode">RAG Retrieval Mode</Label>
                <Select
                  id="retrieval_mode"
                  aria-label="RAG retrieval mode"
                  disabled={generateMutation.isPending}
                  {...form.register("retrieval_mode")}
                >
                  <option value="hybrid">Hybrid (BM25 + Dense RRF)</option>
                  <option value="dense">Dense Semantic (MiniLM)</option>
                  <option value="bm25">Sparse Keyword (BM25)</option>
                </Select>
                <p className="text-xs text-muted-foreground">
                  Used when a Focus Topic is specified above.
                </p>
              </div>
            </div>

            {generateMutation.isPending && (
              <div className="space-y-2.5 rounded-xl border border-primary/20 bg-primary/5 p-4">
                <div className="flex items-center justify-between text-sm">
                  <span className="flex items-center gap-2 font-medium text-foreground">
                    <Loader2 className="h-4 w-4 animate-spin text-primary" />
                    {PROGRESS_STAGES[progressStageIndex]}
                  </span>
                  <span className="text-xs text-muted-foreground">
                    {Math.round(progressPercent)}%
                  </span>
                </div>
                <Progress value={progressPercent} />
              </div>
            )}

            {generationError && (
              <div
                role="alert"
                className="flex items-start gap-2.5 rounded-lg border border-destructive/40 bg-destructive/10 px-4 py-3 text-sm text-destructive"
              >
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>{generationError}</span>
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-4 border-t border-border pt-4">
              <p className="text-xs text-muted-foreground">
                Invalid or unsupported questions are automatically filtered out rather than
                fabricated.
              </p>
              <Button
                type="submit"
                size="lg"
                disabled={generateMutation.isPending || uploadMutation.isPending}
                className="gap-2"
              >
                {generateMutation.isPending ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Generating Quiz...
                  </>
                ) : (
                  <>
                    <Sparkles className="h-4 w-4" />
                    Generate Quiz
                  </>
                )}
              </Button>
            </div>
          </form>
        </CardContent>
      </Card>
    </div>
  );
}
