import Link from "next/link";
import { BookOpenCheck } from "lucide-react";

export function Footer() {
  return (
    <footer className="border-t border-border bg-card/60">
      <div className="mx-auto flex max-w-6xl flex-col gap-4 px-4 py-8 text-sm text-muted-foreground sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <div className="flex items-center gap-2 text-foreground">
          <BookOpenCheck className="h-4 w-4 text-primary" />
          <span className="font-medium">QuizGen AI</span>
          <span className="text-muted-foreground">
            — Hybrid NLP &amp; Transformer-Based MCQ Generation
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-4">
          <span>Supported: PDF, DOCX, PPTX, TXT</span>
          <Link href="/generate" className="font-medium text-primary hover:underline">
            Start Generating
          </Link>
        </div>
      </div>
    </footer>
  );
}
