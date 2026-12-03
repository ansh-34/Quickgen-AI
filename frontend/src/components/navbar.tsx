"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import { BookOpenCheck, Moon, Sun } from "lucide-react";

import { useTheme } from "@/components/providers";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { fetchHealth } from "@/lib/api-client";
import { cn } from "@/lib/utils";

export function Navbar() {
  const pathname = usePathname();
  const { theme, toggleTheme } = useTheme();

  const { data: health, isError } = useQuery({
    queryKey: ["backend-health"],
    queryFn: fetchHealth,
    retry: false,
    refetchInterval: 30_000,
  });

  return (
    <header className="sticky top-0 z-40 border-b border-border bg-card/85 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4 sm:px-6">
        <div className="flex items-center gap-6">
          <Link href="/" className="flex items-center gap-2.5 font-semibold tracking-tight">
            <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary text-primary-foreground shadow-sm">
              <BookOpenCheck className="h-5 w-5" />
            </span>
            <span className="text-lg text-foreground">QuizGen AI</span>
          </Link>

          <nav className="hidden items-center gap-1 sm:flex">
            <Link
              href="/"
              className={cn(
                "rounded-md px-3 py-1.5 text-sm font-medium transition-colors",
                pathname === "/"
                  ? "bg-secondary text-foreground"
                  : "text-muted-foreground hover:text-foreground"
              )}
            >
              Overview
            </Link>
            <Link
              href="/generate"
              className={cn(
                "rounded-md px-3 py-1.5 text-sm font-medium transition-colors",
                pathname === "/generate"
                  ? "bg-secondary text-foreground"
                  : "text-muted-foreground hover:text-foreground"
              )}
            >
              Generate Quiz
            </Link>
          </nav>
        </div>

        <div className="flex items-center gap-3">
          {health && !isError ? (
            <Badge variant="success" className="hidden sm:inline-flex">
              API Ready · {health.available_models_count} Models ({health.device.toUpperCase()})
            </Badge>
          ) : isError ? (
            <Badge variant="destructive" className="hidden sm:inline-flex">
              Backend Offline
            </Badge>
          ) : (
            <Badge variant="secondary" className="hidden sm:inline-flex">
              Checking API...
            </Badge>
          )}

          <Button
            variant="ghost"
            size="icon"
            onClick={toggleTheme}
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
          >
            {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </Button>

          <Link href="/generate">
            <Button size="sm">Generate Quiz</Button>
          </Link>
        </div>
      </div>
    </header>
  );
}
