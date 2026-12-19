// Small building blocks in the prototype's look. Written by hand with Tailwind (the shadcn/ui approach:
// plain components in the repo, no component library to install).

import { clsx, type ClassValue } from "clsx";
import { AlertTriangle, CircleAlert, Info, Loader2 } from "lucide-react";
import type { ButtonHTMLAttributes, ReactNode } from "react";
import { twMerge } from "tailwind-merge";
import { STATUS_LABEL } from "@/lib/format";
import type { LicenseClass } from "@/lib/types";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "default" | "danger" | "ghost";
  size?: "md" | "sm";
  busy?: boolean;
};

export function Button({ variant = "default", size = "md", busy, className, children, disabled, ...rest }: ButtonProps) {
  return (
    <button
      className={cn(
        "inline-flex items-center justify-center gap-2 rounded-lg border font-semibold transition-colors",
        "disabled:cursor-not-allowed disabled:opacity-50",
        size === "md" ? "min-h-11 px-4 py-2" : "min-h-9 px-3 py-1 text-sm",
        variant === "primary" && "border-acc bg-acc text-acc-ink hover:brightness-110",
        variant === "default" && "border-line bg-panel hover:border-mute",
        variant === "danger" && "border-bad bg-panel text-bad hover:bg-bad-bg",
        variant === "ghost" && "border-transparent bg-transparent hover:bg-unk-bg",
        className,
      )}
      disabled={disabled || busy}
      {...rest}
    >
      {busy && <Loader2 className="size-4 animate-spin" aria-hidden />}
      {children}
    </button>
  );
}

export function Card({ className, children, title, action }: { className?: string; children: ReactNode; title?: ReactNode; action?: ReactNode }) {
  return (
    <section className={cn("rounded-xl border border-line bg-panel p-[18px]", className)}>
      {(title || action) && (
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          {title && <h2 className="text-lg font-extrabold">{title}</h2>}
          {action}
        </div>
      )}
      {children}
    </section>
  );
}

const BADGE = {
  ok: "bg-ok-bg text-ok",
  warn: "bg-warn-bg text-brown",
  bad: "bg-bad-bg text-bad",
  unk: "bg-unk-bg text-mute",
  info: "bg-sea text-sea-ink",
  acc: "bg-acc text-acc-ink",
};

export function Badge({ tone = "unk", children, title }: { tone?: keyof typeof BADGE; children: ReactNode; title?: string }) {
  return (
    <span title={title} className={cn("inline-block rounded-md px-2 py-0.5 text-[13px] font-semibold whitespace-nowrap", BADGE[tone])}>
      {children}
    </span>
  );
}

const LICENSE: Record<LicenseClass, { tone: keyof typeof BADGE; label: string }> = {
  green: { tone: "ok", label: "Commercial-safe" },
  grey: { tone: "unk", label: "License unknown" },
  yellow: { tone: "warn", label: "Copyleft / custom terms" },
  red: { tone: "bad", label: "Non-commercial" },
};

export function LicenseBadge({ lic, text }: { lic: LicenseClass | null | undefined; text?: string }) {
  if (!lic) return <Badge>–</Badge>;
  const l = LICENSE[lic] ?? LICENSE.grey;
  return (
    <Badge tone={l.tone} title={text}>
      {text ? `${text} · ${l.label}` : l.label}
    </Badge>
  );
}

const STATUS_TONE: Record<string, keyof typeof BADGE> = {
  queued: "unk",
  running: "info",
  stopping: "warn",
  finished: "ok",
  stopped: "warn",
  failed: "bad",
  cancelled: "unk",
};

export function StatusBadge({ status }: { status: string }) {
  return (
    <Badge tone={STATUS_TONE[status] ?? "unk"}>
      {(status === "running" || status === "stopping") && (
        <span className="mr-1.5 inline-block size-2 animate-pulse rounded-full bg-current align-middle" aria-hidden />
      )}
      {STATUS_LABEL[status] ?? status}
    </Badge>
  );
}

export function ProgressBar({ value, className, label }: { value: number | null | undefined; className?: string; label?: string }) {
  const v = Math.max(0, Math.min(100, value ?? 0));
  return (
    <div
      className={cn("h-2.5 w-full overflow-hidden rounded-full bg-unk-bg", className)}
      role="progressbar"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(v)}
      aria-label={label ?? "Progress"}
    >
      <div className="h-full rounded-full bg-acc transition-[width] duration-500" style={{ width: `${v}%` }} />
    </div>
  );
}

export function Notice({ tone = "info", children }: { tone?: "info" | "warn" | "bad"; children: ReactNode }) {
  const Icon = tone === "bad" ? CircleAlert : tone === "warn" ? AlertTriangle : Info;
  return (
    <div
      className={cn(
        "flex gap-2.5 rounded-lg px-3 py-2.5 text-[15px]",
        tone === "info" && "bg-sea text-sea-ink",
        tone === "warn" && "bg-warn-bg text-brown",
        tone === "bad" && "bg-bad-bg text-bad",
      )}
      role={tone === "bad" ? "alert" : undefined}
    >
      <Icon className="mt-0.5 size-[18px] shrink-0" aria-hidden />
      <div className="min-w-0">{children}</div>
    </div>
  );
}

export function Stat({ value, label }: { value: ReactNode; label: ReactNode }) {
  return (
    <div className="rounded-[10px] bg-sea p-3.5 text-sea-ink">
      <b className="block text-[28px] leading-tight font-extrabold">{value}</b>
      <span className="text-sm">{label}</span>
    </div>
  );
}

export function PageHead({ title, sub, actions }: { title: string; sub?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="mb-[18px] flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 className="text-[clamp(28px,4vw,40px)] leading-tight font-extrabold">{title}</h1>
        {sub && <p className="mt-1.5 max-w-[65ch] text-mute">{sub}</p>}
      </div>
      {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
    </div>
  );
}

export const inputClass =
  "min-h-11 w-full rounded-lg border border-line bg-panel px-3 py-2 text-base outline-none focus-visible:border-acc";

export function Label({ htmlFor, children }: { htmlFor?: string; children: ReactNode }) {
  return (
    <label htmlFor={htmlFor} className="mb-1 block text-sm text-mute">
      {children}
    </label>
  );
}

export function Spinner({ label = "Loading" }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-mute">
      <Loader2 className="size-4 animate-spin" aria-hidden /> {label}…
    </span>
  );
}
