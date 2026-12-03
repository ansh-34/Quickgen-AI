# QuizGen AI — Next.js Frontend

Responsive TypeScript web interface built with Next.js App Router, Tailwind CSS, shadcn/ui primitives, Axios, TanStack Query, React Hook Form, Zod, Lucide icons, and Sonner.

## Environment Variables (`frontend/.env.example`)

```env
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api/v1
```

Copy `frontend/.env.example` to `frontend/.env.local` if not already present.

## Windows PowerShell Setup & Run

```powershell
Set-Location frontend
npm install
npm run dev
```

Open `http://localhost:3000` in your browser while the FastAPI backend is running on `http://localhost:8000`.

## Routes

- `/` — Landing page (branding, workflow overview, features, supported document formats)
- `/generate` — Document drag-and-drop/browse upload, extraction preview, model selector (`FLAN-T5-base` default), question count & difficulty selector
- `/quiz/[quizId]` — Interactive quiz attempt with progress tracker, question navigator, answer-hidden options, and confirmation modal
- `/results/[quizId]` — Score summary, percentage, correct/incorrect/unanswered counts, per-question breakdown, and supporting context

## Verification

```powershell
Set-Location frontend
npm test
npx tsc --noEmit
npm run build
```
