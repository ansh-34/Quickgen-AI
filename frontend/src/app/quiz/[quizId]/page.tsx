"use client";

import * as React from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Circle,
  Loader2,
  Send,
} from "lucide-react";
import { toast } from "sonner";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { Progress } from "@/components/ui/progress";
import { extractApiError, fetchQuiz, submitQuiz } from "@/lib/api-client";
import { cn } from "@/lib/utils";

const OPTION_LETTERS = ["A", "B", "C", "D"];

export default function QuizAttemptPage() {
  const params = useParams<{ quizId: string }>();
  const quizId = params.quizId;
  const router = useRouter();
  const queryClient = useQueryClient();

  const [currentIndex, setCurrentIndex] = React.useState(0);
  const [selectedAnswers, setSelectedAnswers] = React.useState<Record<string, string>>({});
  const [confirmOpen, setConfirmOpen] = React.useState(false);

  const quizQuery = useQuery({
    queryKey: ["quiz", quizId],
    queryFn: () => fetchQuiz(quizId),
    enabled: Boolean(quizId),
    retry: 1,
  });

  const submitMutation = useMutation({
    mutationFn: () => submitQuiz(quizId, { answers: selectedAnswers }),
    onSuccess: (results) => {
      queryClient.setQueryData(["quiz-results", quizId], results);
      setConfirmOpen(false);
      toast.success(`Quiz graded! Score: ${results.score}/${results.total_questions}`);
      router.push(`/results/${quizId}`);
    },
    onError: (err) => {
      setConfirmOpen(false);
      toast.error(extractApiError(err).message);
    },
  });

  if (quizQuery.isLoading) {
    return (
      <div className="mx-auto flex max-w-3xl flex-col items-center justify-center gap-3 px-4 py-24 text-center">
        <Loader2 className="h-8 w-8 animate-spin text-primary" />
        <p className="text-sm text-muted-foreground">Loading your generated quiz...</p>
      </div>
    );
  }

  if (quizQuery.isError || !quizQuery.data) {
    const errMsg = quizQuery.error
      ? extractApiError(quizQuery.error).message
      : "Quiz could not be loaded.";
    return (
      <div className="mx-auto max-w-2xl px-4 py-16">
        <Card className="border-destructive/40">
          <CardContent className="space-y-4 p-8 text-center">
            <AlertCircle className="mx-auto h-10 w-10 text-destructive" />
            <h1 className="text-xl font-semibold">Quiz Unavailable</h1>
            <p className="text-sm text-muted-foreground">{errMsg}</p>
            <Link href="/generate">
              <Button>Generate a New Quiz</Button>
            </Link>
          </CardContent>
        </Card>
      </div>
    );
  }

  const quiz = quizQuery.data;
  if (quiz.questions.length === 0) {
    return (
      <div className="mx-auto max-w-2xl px-4 py-16 text-center">
        <Card>
          <CardContent className="space-y-4 p-8">
            <h1 className="text-xl font-semibold">No Questions Available</h1>
            <p className="text-sm text-muted-foreground">
              This quiz does not contain any valid questions.
            </p>
            <Link href="/generate">
              <Button>Return to Generator</Button>
            </Link>
          </CardContent>
        </Card>
      </div>
    );
  }

  const question = quiz.questions[currentIndex];
  const answeredCount = quiz.questions.filter((q) => Boolean(selectedAnswers[q.question_id])).length;
  const unansweredCount = quiz.total_questions - answeredCount;
  const progressValue = ((currentIndex + 1) / quiz.total_questions) * 100;
  const activeSelection = selectedAnswers[question.question_id] || "";

  return (
    <div className="mx-auto max-w-4xl space-y-6 px-4 py-8 sm:px-6">
      {/* Header Metadata */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="secondary">{quiz.model_name}</Badge>
            <span className="text-xs text-muted-foreground">{quiz.document_name}</span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight">Interactive Quiz</h1>
        </div>

        <div className="text-right text-sm">
          <p className="font-medium text-foreground">
            Question {currentIndex + 1} of {quiz.total_questions}
          </p>
          <p className="text-xs text-muted-foreground">
            {answeredCount} of {quiz.total_questions} answered
          </p>
        </div>
      </div>

      <Progress value={progressValue} />

      <div className="grid gap-6 lg:grid-cols-[1fr_240px]">
        {/* Active Question Card */}
        <Card>
          <CardHeader className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-primary">
                Question {question.index}
              </span>
              <Badge variant="outline">{question.difficulty}</Badge>
            </div>
            <CardTitle className="text-xl font-semibold leading-relaxed">
              {question.question}
            </CardTitle>
          </CardHeader>

          <CardContent className="space-y-3">
            <div role="radiogroup" aria-label={`Options for question ${question.index}`} className="space-y-2.5">
              {question.options.map((option, idx) => {
                const isSelected = activeSelection === option;
                return (
                  <button
                    key={option}
                    type="button"
                    role="radio"
                    aria-checked={isSelected}
                    onClick={() =>
                      setSelectedAnswers((prev) => ({
                        ...prev,
                        [question.question_id]: option,
                      }))
                    }
                    className={cn(
                      "flex w-full items-center gap-3 rounded-xl border p-4 text-left text-sm transition-all",
                      isSelected
                        ? "border-primary bg-primary/10 font-medium text-foreground shadow-sm"
                        : "border-border bg-card text-foreground hover:border-primary/50 hover:bg-muted/40"
                    )}
                  >
                    <span
                      className={cn(
                        "flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-xs font-semibold",
                        isSelected
                          ? "bg-primary text-primary-foreground"
                          : "bg-secondary text-secondary-foreground"
                      )}
                    >
                      {OPTION_LETTERS[idx] ?? idx + 1}
                    </span>
                    <span className="flex-1 leading-snug">{option}</span>
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-5">
              <Button
                variant="outline"
                onClick={() => setCurrentIndex((idx) => Math.max(0, idx - 1))}
                disabled={currentIndex === 0}
                className="gap-1.5"
              >
                <ArrowLeft className="h-4 w-4" />
                Previous
              </Button>

              <div className="flex items-center gap-2">
                {currentIndex < quiz.total_questions - 1 ? (
                  <Button
                    onClick={() =>
                      setCurrentIndex((idx) => Math.min(quiz.total_questions - 1, idx + 1))
                    }
                    className="gap-1.5"
                  >
                    Next
                    <ArrowRight className="h-4 w-4" />
                  </Button>
                ) : (
                  <Button onClick={() => setConfirmOpen(true)} className="gap-1.5">
                    <Send className="h-4 w-4" />
                    Submit Quiz
                  </Button>
                )}
              </div>
            </div>
          </CardContent>
        </Card>

        {/* Navigator Sidebar */}
        <Card className="h-fit">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm font-semibold">Question Navigator</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid grid-cols-5 gap-2 lg:grid-cols-4">
              {quiz.questions.map((q, idx) => {
                const isAnswered = Boolean(selectedAnswers[q.question_id]);
                const isCurrent = idx === currentIndex;
                return (
                  <button
                    key={q.question_id}
                    type="button"
                    onClick={() => setCurrentIndex(idx)}
                    aria-label={`Go to question ${q.index}`}
                    className={cn(
                      "flex h-9 items-center justify-center rounded-lg border text-xs font-medium transition-colors",
                      isCurrent
                        ? "border-primary bg-primary text-primary-foreground"
                        : isAnswered
                        ? "border-emerald-300 bg-emerald-50 text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300"
                        : "border-border bg-card text-muted-foreground hover:bg-muted"
                    )}
                  >
                    {q.index}
                  </button>
                );
              })}
            </div>

            <div className="space-y-1.5 border-t border-border pt-3 text-xs text-muted-foreground">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                <span>Answered: {answeredCount}</span>
              </div>
              <div className="flex items-center gap-2">
                <Circle className="h-3.5 w-3.5 text-muted-foreground" />
                <span>Unanswered: {unansweredCount}</span>
              </div>
            </div>

            <Button
              variant="secondary"
              className="w-full gap-1.5"
              onClick={() => setConfirmOpen(true)}
            >
              <Send className="h-4 w-4" />
              Submit Quiz
            </Button>
          </CardContent>
        </Card>
      </div>

      <ConfirmDialog
        open={confirmOpen}
        title="Submit quiz for grading?"
        description={
          unansweredCount > 0
            ? `You have answered ${answeredCount} of ${quiz.total_questions} questions (${unansweredCount} unanswered). You cannot change your answers after submission.`
            : `You have answered all ${quiz.total_questions} questions. Ready to view your final score and explanations?`
        }
        confirmLabel="Confirm & Submit"
        isLoading={submitMutation.isPending}
        onCancel={() => setConfirmOpen(false)}
        onConfirm={() => submitMutation.mutate()}
      />
    </div>
  );
}
