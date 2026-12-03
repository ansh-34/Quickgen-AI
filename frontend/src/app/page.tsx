import Link from "next/link";
import {
  ArrowRight,
  BookOpen,
  CheckCircle2,
  Cpu,
  FileSpreadsheet,
  FileText,
  FileType2,
  Layers,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

const FEATURES = [
  {
    icon: Cpu,
    title: "Four Fine-Tuned Transformer Models",
    description:
      "Select FLAN-T5-base (default), T5-base, T5-small, or BART-base loaded on demand from verified local checkpoints.",
  },
  {
    icon: Layers,
    title: "Hybrid NLP & Sentence Selection",
    description:
      "Extracts salient concepts, noun phrases, named entities, and high-value passages across any educational subject.",
  },
  {
    icon: ShieldCheck,
    title: "Strict 4-Option MCQ Validation",
    description:
      "Builds three semantic distractors, shuffles options safely, and rejects inconsistent or ungrounded questions automatically.",
  },
  {
    icon: CheckCircle2,
    title: "Interactive Quiz & Instant Review",
    description:
      "Attempt timed-free quizzes without answer spoilers, then inspect scores, explanations, and supporting source text.",
  },
];

const STEPS = [
  {
    step: "01",
    title: "Upload Study Material",
    description: "Drop lecture slides, notes, or handouts in PDF, DOCX, PPTX, or TXT format.",
  },
  {
    step: "02",
    title: "Choose Model & Settings",
    description: "Use FLAN-T5-base or compare sibling Seq2Seq models, question count, and difficulty.",
  },
  {
    step: "03",
    title: "Attempt the Quiz",
    description: "Navigate questions cleanly, track answered progress, and submit with confirmation.",
  },
  {
    step: "04",
    title: "Review With Context",
    description: "Inspect detailed scores, correct answers, and grounded source-passage explanations.",
  },
];

const FORMATS = [
  {
    ext: "PDF",
    label: "Lecture Notes & Textbooks",
    detail: "Multi-page text extraction via PyMuPDF",
    icon: FileText,
  },
  {
    ext: "DOCX",
    label: "Word Study Guides",
    detail: "Heading-aware paragraph extraction",
    icon: FileType2,
  },
  {
    ext: "PPTX",
    label: "Slide Decks",
    detail: "Slide-by-slide title and bullet capture",
    icon: FileSpreadsheet,
  },
  {
    ext: "TXT",
    label: "Plain Text Summaries",
    detail: "Direct structured sentence analysis",
    icon: BookOpen,
  },
];

export default function LandingPage() {
  return (
    <div className="mx-auto max-w-6xl space-y-20 px-4 py-12 sm:px-6 sm:py-16">
      {/* Hero Section */}
      <section className="mx-auto max-w-3xl space-y-6 text-center">
        <Badge variant="secondary" className="gap-1.5 px-3 py-1 text-xs font-medium">
          <Sparkles className="h-3.5 w-3.5 text-primary" />
          Hybrid NLP + Fine-Tuned Transformer Pipeline
        </Badge>

        <h1 className="text-4xl font-bold tracking-tight text-foreground sm:text-5xl">
          Turn Study Documents Into Validated Practice Quizzes
        </h1>

        <p className="mx-auto max-w-2xl text-base leading-relaxed text-muted-foreground sm:text-lg">
          QuizGen AI enables students and educators to upload PDFs, Word documents, presentations,
          or text notes and automatically generate four-option multiple-choice questions grounded
          directly in source material.
        </p>

        <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
          <Link href="/generate">
            <Button size="lg" className="gap-2">
              Generate Quiz
              <ArrowRight className="h-4 w-4" />
            </Button>
          </Link>
          <a href="#how-it-works">
            <Button variant="outline" size="lg">
              How It Works
            </Button>
          </a>
        </div>
      </section>

      {/* Features Section */}
      <section className="space-y-6">
        <div className="space-y-2 text-center">
          <h2 className="text-2xl font-semibold tracking-tight sm:text-3xl">
            Built for Educational Accuracy
          </h2>
          <p className="text-sm text-muted-foreground sm:text-base">
            Domain-independent question generation paired with semantic distractor filtering.
          </p>
        </div>

        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {FEATURES.map((feature) => {
            const Icon = feature.icon;
            return (
              <Card key={feature.title} className="transition-shadow hover:shadow-md">
                <CardHeader className="space-y-3">
                  <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-primary/10 text-primary">
                    <Icon className="h-5 w-5" />
                  </div>
                  <CardTitle className="text-base leading-snug">{feature.title}</CardTitle>
                </CardHeader>
                <CardContent>
                  <CardDescription className="leading-relaxed">
                    {feature.description}
                  </CardDescription>
                </CardContent>
              </Card>
            );
          })}
        </div>
      </section>

      {/* How It Works Section */}
      <section id="how-it-works" className="space-y-6">
        <div className="space-y-2 text-center">
          <h2 className="text-2xl font-semibold tracking-tight sm:text-3xl">How It Works</h2>
          <p className="text-sm text-muted-foreground sm:text-base">
            From raw educational content to graded review in four clear steps.
          </p>
        </div>

        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {STEPS.map((item) => (
            <Card key={item.step}>
              <CardHeader className="pb-2">
                <span className="text-xs font-semibold uppercase tracking-wider text-primary">
                  Step {item.step}
                </span>
                <CardTitle className="text-base">{item.title}</CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-sm leading-relaxed text-muted-foreground">{item.description}</p>
              </CardContent>
            </Card>
          ))}
        </div>
      </section>

      {/* Supported Formats Section */}
      <section className="space-y-6">
        <div className="space-y-2 text-center">
          <h2 className="text-2xl font-semibold tracking-tight sm:text-3xl">
            Supported Document Formats
          </h2>
          <p className="text-sm text-muted-foreground sm:text-base">
            Upload materials across computer science, biology, physics, history, or business.
          </p>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {FORMATS.map((fmt) => {
            const Icon = fmt.icon;
            return (
              <Card key={fmt.ext} className="border-dashed">
                <CardContent className="flex items-start gap-3 p-5">
                  <div className="rounded-lg bg-secondary p-2.5 text-primary">
                    <Icon className="h-5 w-5" />
                  </div>
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-foreground">.{fmt.ext.toLowerCase()}</span>
                      <Badge variant="outline">{fmt.ext}</Badge>
                    </div>
                    <p className="text-sm font-medium text-foreground">{fmt.label}</p>
                    <p className="text-xs text-muted-foreground">{fmt.detail}</p>
                  </div>
                </CardContent>
              </Card>
            );
          })}
        </div>
      </section>
    </div>
  );
}
