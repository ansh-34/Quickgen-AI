"use client";

import * as React from "react";
import { FileUp, FileText, Loader2, UploadCloud, X } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn, formatBytes } from "@/lib/utils";
import type { DocumentUploadResponse } from "@/types/api";

const ALLOWED_EXTENSIONS = [".pdf", ".docx", ".pptx", ".txt"];
const MAX_UPLOAD_MB = 15;
const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

interface DocumentDropzoneProps {
  uploadedDoc: DocumentUploadResponse | null;
  isUploading: boolean;
  uploadError: string | null;
  onFileSelected: (file: File) => void;
  onValidationError: (message: string) => void;
  onClearDocument: () => void;
}

export function validateClientFile(file: File): string | null {
  const lower = file.name.toLowerCase();
  const hasValidExt = ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext));
  if (!hasValidExt) {
    return `Unsupported file type. Please choose a PDF, DOCX, PPTX, or TXT file.`;
  }
  if (file.size === 0) {
    return "The selected file is empty (0 bytes).";
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return `File exceeds the ${MAX_UPLOAD_MB} MB limit (${formatBytes(file.size)} selected).`;
  }
  return null;
}

export function DocumentDropzone({
  uploadedDoc,
  isUploading,
  uploadError,
  onFileSelected,
  onValidationError,
  onClearDocument,
}: DocumentDropzoneProps) {
  const inputRef = React.useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = React.useState(false);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    const clientErr = validateClientFile(file);
    if (clientErr) {
      onValidationError(clientErr);
      return;
    }
    onFileSelected(file);
  };

  if (uploadedDoc) {
    return (
      <div className="space-y-4 rounded-xl border border-emerald-200 bg-emerald-50/60 p-5 dark:border-emerald-900/60 dark:bg-emerald-950/20">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <div className="rounded-lg bg-emerald-100 p-2.5 text-emerald-700 dark:bg-emerald-900/60 dark:text-emerald-300">
              <FileText className="h-5 w-5" />
            </div>
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <p className="font-semibold text-foreground">{uploadedDoc.filename}</p>
                <Badge variant="success">Extracted</Badge>
                <Badge variant="outline">{uploadedDoc.file_type.toUpperCase()}</Badge>
              </div>
              <p className="text-xs text-muted-foreground">
                {formatBytes(uploadedDoc.file_size_bytes)} · {uploadedDoc.word_count} words ·{" "}
                {uploadedDoc.sentence_count} sentences · Suggested limit:{" "}
                {uploadedDoc.suggested_max_questions} questions
              </p>
            </div>
          </div>

          <Button
            variant="ghost"
            size="sm"
            onClick={onClearDocument}
            aria-label="Remove uploaded document"
          >
            <X className="h-4 w-4" />
            Replace
          </Button>
        </div>

        {uploadedDoc.keywords_preview.length > 0 && (
          <div className="space-y-1.5">
            <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
              Extracted Key Concepts
            </p>
            <div className="flex flex-wrap gap-1.5">
              {uploadedDoc.keywords_preview.map((kw) => (
                <Badge key={kw} variant="secondary">
                  {kw}
                </Badge>
              ))}
            </div>
          </div>
        )}

        <div className="rounded-lg border border-border bg-card/80 p-3">
          <p className="mb-1 text-xs font-medium text-muted-foreground">Extracted Preview</p>
          <p className="line-clamp-3 text-xs leading-relaxed text-foreground">
            {uploadedDoc.extracted_preview}
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
        className={cn(
          "flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition-colors",
          isDragging
            ? "border-primary bg-primary/5"
            : "border-border bg-muted/30 hover:border-primary/60",
          isUploading && "pointer-events-none opacity-75"
        )}
      >
        <input
          ref={inputRef}
          type="file"
          data-testid="document-file-input"
          accept=".pdf,.docx,.pptx,.txt"
          className="hidden"
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />

        <div className="mb-3 rounded-full bg-primary/10 p-3 text-primary">
          {isUploading ? (
            <Loader2 className="h-6 w-6 animate-spin" />
          ) : (
            <UploadCloud className="h-6 w-6" />
          )}
        </div>

        <p className="text-sm font-medium text-foreground">
          {isUploading
            ? "Extracting and analyzing document..."
            : "Drag and drop your educational document here"}
        </p>
        <p className="mt-1 text-xs text-muted-foreground">
          Supports PDF, DOCX, PPTX, and TXT up to {MAX_UPLOAD_MB} MB
        </p>

        <Button
          variant="outline"
          size="sm"
          className="mt-4 gap-2"
          disabled={isUploading}
          onClick={() => inputRef.current?.click()}
        >
          <FileUp className="h-4 w-4" />
          Browse Files
        </Button>
      </div>

      {uploadError && (
        <div
          role="alert"
          className="rounded-lg border border-destructive/40 bg-destructive/10 px-4 py-2.5 text-sm text-destructive"
        >
          {uploadError}
        </div>
      )}
    </div>
  );
}
