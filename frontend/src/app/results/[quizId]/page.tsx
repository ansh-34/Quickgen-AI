"use client";

import * as React from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertCircle,
  CheckCircle2,
  FileText,
  HelpCircle,
  Loader2,
  RotateCcw,
  Sparkles,
  XCircle,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { extractApiError, fetchQuizResults } from "@/lib/api-client";
import { cn } from "@/lib/utils";
import type { QuizSubmissionResponse } from "@/types/api";

export default function ResultsPage() {
  const params = useParams<{ quizId: string }>();
  const quizId = params.quizId;
  const queryClient = useQueryClient();

  const cached = queryClient.getQueryData<QuizSubmissionResponse>(["quiz-results", quizId]);

  const resultsQuery = useQuery({
    queryKey: ["quiz-results", quizId],
    queryFn: () => fetchQuizResults(quizId),
    initialData: cached,
    enabled: Boolean(quizId),
    retry: 1,
  });

  if (resultsQuery.isLoading) {
    return (
      <div className="mx-auto flex max-w-3xl flex-col items-center justify-center gap-3 px-4 py-24 text-center">
        <Loader2 className="h-8 w-8 animate-spin text-primary" />
        <p className="text-sm text-muted-foreground">Loading your quiz results...</p>
      </div>
    );
  }

  if (resultsQuery.isError || !resultsQuery.data) {
    const errMsg = resultsQuery.error
      ? extractApiError(resultsQuery.error).message
      : "Quiz results were not found.";
    return (
      <div className="mx-auto max-w-2xl px-4 py-16">
        <Card className="border-destructive/40">
          <CardContent className="space-y-4 p-8 text-center">
            <AlertCircle className="mx-auto h-10 w-10 text-destructive" />
            <h1 className="text-xl font-semibold">Results Not Available</h1>
            <p className="text-sm text-muted-foreground">{errMsg}</p>
            <div className="flex justify-center gap-3">
              <Link href={`/quiz/${quizId}`}>
                <Button variant="outline">Attempt Quiz</Button>
              </Link>
              <Link href="/generate">
                <Button>Generate Another Quiz</Button>
              </Link>
            </div>
          </CardContent>
        </Card>
      </div>
    );
  }

  const summary = resultsQuery.data;

  return (
    <div className="mx-auto max-w-4xl space-y-8 px-4 py-10 sm:px-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="secondary">{summary.model_name}</Badge>
            <span className="text-xs text-muted-foreground">{summary.document_name}</span>
          </div>
          <h1 className="text-3xl font-bold tracking-tight">Quiz Results &amp; Review</h1>
        </div>

        <div className="flex flex-wrap gap-2">
          <Link href={`/quiz/${summary.quiz_id}`}>
            <Button variant="outline" className="gap-1.5">
              <RotateCcw className="h-4 w-4" />
              Retake Quiz
            </Button>
          </Link>
          <Link href="/generate">
            <Button className="gap-1.5">
              <Sparkles className="h-4 w-4" />
              Generate Another Quiz
            </Button>
          </Link>
        </div>
      </div>

      {/* Summary Metrics */}
      <Card>
        <CardContent className="space-y-5 p-6">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <p className="text-sm font-medium text-muted-foreground">Final Score</p>
              <p className="text-4xl font-bold tracking-tight text-foreground">
                {summary.score} / {summary.total_questions}{" "}
                <span className="text-2xl font-semibold text-primary">
                  ({summary.percentage.toFixed(1)}%)
                </span>
              </p>
            </div>
            <Badge
              variant={
                summary.percentage >= 70
                  ? "success"
                  : summary.percentage >= 40
                  ? "warning"
                  : "destructive"
              }
              className="px-3 py-1 text-sm"
            >
              {summary.percentage >= 70
                ? "Strong Mastery"
                : summary.percentage >= 40
                ? "Needs Review"
                : "Keep Practicing"}
            </Badge>
          </div>

          <Progress value={summary.percentage} />

          <div className="grid grid-cols-3 gap-4 pt-1">
            <div className="rounded-lg border border-emerald-200 bg-emerald-50/70 p-3.5 dark:border-emerald-900 dark:bg-emerald-950/30">
              <p className="text-xs font-medium text-emerald-700 dark:text-emerald-300">
                Correct Answers
              </p>
              <p className="mt-1 text-2xl font-bold text-emerald-800 dark:text-emerald-200">
                {summary.correct_answers}
              </p>
            </div>
            <div className="rounded-lg border border-rose-200 bg-rose-50/70 p-3.5 dark:border-rose-900 dark:bg-rose-950/30">
              <p className="text-xs font-medium text-rose-700 dark:text-rose-300">
                Incorrect Answers
              </p>
              <p className="mt-1 text-2xl font-bold text-rose-800 dark:text-rose-200">
                {summary.incorrect_answers}
              </p>
            </div>
            <div className="rounded-lg border border-border bg-muted/50 p-3.5">
              <p className="text-xs font-medium text-muted-foreground">Unanswered</p>
              <p className="mt-1 text-2xl font-bold text-foreground">
                {summary.unanswered_questions}
              </p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Question-by-question breakdown */}
      <div className="space-y-4">
        <h2 className="text-xl font-semibold">Question-Wise Breakdown</h2>

        {summary.results.map((item) => (
          <Card key={item.question_id}>
            <CardHeader className="space-y-2 pb-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                    Question {item.index}
                  </span>
                  <Badge variant="outline">{item.difficulty}</Badge>
                </div>

                {item.is_correct ? (
                  <Badge variant="success" className="gap-1">
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    Correct
                  </Badge>
                ) : item.is_unanswered ? (
                  <Badge variant="warning" className="gap-1">
                    <HelpCircle className="h-3.5 w-3.5" />
                    Unanswered
                  </Badge>
                ) : (
                  <Badge variant="destructive" className="gap-1">
                    <XCircle className="h-3.5 w-3.5" />
                    Incorrect
                  </Badge>
                )}
              </div>

              <CardTitle className="text-base font-semibold leading-relaxed">
                {item.question}
              </CardTitle>
            </CardHeader>

            <CardContent className="space-y-4">
              <div className="grid gap-2 sm:grid-cols-2">
                {item.options.map((opt) => {
                  const isCorrectOpt =
                    opt.trim().toLowerCase() === item.correct_answer.trim().toLowerCase();
                  const isUserChoice =
                    item.user_selected_answer !== null &&
                    opt.trim().toLowerCase() === item.user_selected_answer.trim().toLowerCase();

                  return (
                    <div
                      key={opt}
                      className={cn(
                        "flex items-center justify-between gap-2 rounded-lg border px-3.5 py-2.5 text-sm",
                        isCorrectOpt
                          ? "border-emerald-300 bg-emerald-50/80 font-medium text-emerald-900 dark:border-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-200"
                          : isUserChoice
                          ? "border-rose-300 bg-rose-50/80 text-rose-900 dark:border-rose-800 dark:bg-rose-950/40 dark:text-rose-200"
                          : "border-border bg-card text-muted-foreground"
                      )}
                    >
                      <span>{opt}</span>
                      {isCorrectOpt && <span className="text-xs font-semibold">Correct Answer</span>}
                      {!isCorrectOpt && isUserChoice && (
                        <span className="text-xs font-semibold">Your Selection</span>
                      )}
                    </div>
                  );
                })}
              </div>

              <div className="space-y-1.5 rounded-lg border border-border bg-muted/40 p-3.5 text-sm">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                    <FileText className="h-3.5 w-3.5" />
                    Explanation &amp; Supporting Context
                  </p>
                  {(item.source_chunk_id || item.source_document) && (
                    <div className="flex flex-wrap items-center gap-1.5">
                      {item.source_document && (
                        <Badge variant="outline" className="text-[11px]">
                          {item.source_document}
                        </Badge>
                      )}
                      {item.source_chunk_id && (
                        <Badge variant="secondary" className="text-[11px]">
                          Chunk {item.source_chunk_id}
                          {typeof item.retrieval_score === "number"
                            ? ` · Rel ${item.retrieval_score.toFixed(2)}`
                            : ""}
                        </Badge>
                      )}
                    </div>
                  )}
                </div>
                {item.explanation && <p className="text-foreground">{item.explanation}</p>}
                {item.source_context && (
                  <p className="text-xs italic text-muted-foreground">
                    Source passage: &ldquo;{item.source_context}&rdquo;
                  </p>
                )}
              </div>
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}
