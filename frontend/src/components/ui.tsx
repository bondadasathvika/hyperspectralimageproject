import { useEffect, type ReactNode } from 'react'
import type { DatasetSummary, ResultSummary } from '../services/api'

export function PageHeader({ title, subtitle, actions }: { title: string; subtitle?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-3 border-b border-navy-700 pb-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-ink-1">{title}</h1>
        {subtitle && <p className="mt-1 max-w-3xl text-sm text-ink-2">{subtitle}</p>}
      </div>
      {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
    </div>
  )
}

export function Card({ title, children, actions, className = '' }: { title?: ReactNode; children: ReactNode; actions?: ReactNode; className?: string }) {
  return (
    <section className={`rounded-lg border border-navy-700 bg-navy-850 p-4 ${className}`}>
      {(title || actions) && (
        <div className="mb-3 flex items-center justify-between gap-2">
          {title && <h2 className="text-sm font-semibold text-ink-1">{title}</h2>}
          {actions}
        </div>
      )}
      {children}
    </section>
  )
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: ReactNode }) {
  return (
    <div className="rounded-md border border-navy-700 bg-navy-900 px-3 py-2">
      <div className="text-xs text-ink-3">{label}</div>
      <div className="mt-0.5 font-mono text-lg text-ink-1">{value}</div>
      {hint && <div className="text-xs text-ink-3">{hint}</div>}
    </div>
  )
}

type BtnKind = 'primary' | 'secondary' | 'danger' | 'ghost'
export function Button({ children, kind = 'secondary', disabled, onClick, type = 'button', title }:
  { children: ReactNode; kind?: BtnKind; disabled?: boolean; onClick?: () => void; type?: 'button' | 'submit'; title?: string }) {
  const k = {
    primary: 'bg-teal-accent text-navy-950 hover:brightness-110',
    secondary: 'border border-navy-600 bg-navy-800 text-ink-1 hover:bg-navy-700',
    danger: 'border border-red-800 bg-red-950/40 text-red-200 hover:bg-red-900/50',
    ghost: 'text-ink-2 hover:text-ink-1',
  }[kind]
  return (
    <button type={type} title={title} disabled={disabled} onClick={onClick}
      className={`rounded-md px-3 py-1.5 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${k}`}>
      {children}
    </button>
  )
}

export function Badge({ children, tone = 'neutral' }: { children: ReactNode; tone?: 'neutral' | 'teal' | 'warn' | 'bad' }) {
  const t = { neutral: 'bg-navy-700 text-ink-2', teal: 'bg-teal-900/60 text-teal-200', warn: 'bg-amber-900/50 text-amber-200', bad: 'bg-red-900/50 text-red-200' }[tone]
  return <span className={`inline-block rounded px-1.5 py-0.5 text-xs font-medium ${t}`}>{children}</span>
}

export function Notice({ children, tone = 'info' }: { children: ReactNode; tone?: 'info' | 'warn' | 'error' }) {
  const t = {
    info: 'border-sky-800/70 bg-sky-950/40 text-sky-100',
    warn: 'border-amber-700/70 bg-amber-950/40 text-amber-100',
    error: 'border-red-700/70 bg-red-950/50 text-red-100',
  }[tone]
  const icon = { info: 'ℹ', warn: '⚠', error: '✖' }[tone]
  return <div role={tone === 'error' ? 'alert' : undefined} className={`flex gap-2 rounded-md border px-3 py-2 text-sm ${t}`}><span aria-hidden>{icon}</span><div>{children}</div></div>
}

export function ErrorBox({ error }: { error: string | null | undefined }) {
  return error ? <Notice tone="error">{error}</Notice> : null
}

export function Spinner({ label = 'Loading…' }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 text-sm text-ink-2" role="status">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-navy-600 border-t-teal-accent" />
      {label}
    </div>
  )
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed border-navy-600 px-6 py-10 text-center">
      <div className="text-sm font-medium text-ink-1">{title}</div>
      {children && <div className="mt-2 text-sm text-ink-2">{children}</div>}
    </div>
  )
}

export function Progress({ value, label }: { value: number; label?: ReactNode }) {
  return (
    <div>
      <div className="mb-1 flex justify-between text-xs text-ink-2"><span>{label}</span><span className="font-mono">{value.toFixed(0)} %</span></div>
      <div className="h-2 overflow-hidden rounded bg-navy-700"><div className="h-full bg-teal-accent transition-all" style={{ width: `${Math.min(100, value)}%` }} /></div>
    </div>
  )
}

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <label className="flex flex-col gap-1 text-xs text-ink-2">
      <span>{label}</span>
      {children}
      {hint && <span className="text-[11px] text-ink-3">{hint}</span>}
    </label>
  )
}

export function DatasetSelect({ datasets, value, onChange, filter }:
  { datasets: DatasetSummary[] | null; value: string; onChange: (v: string) => void; filter?: (d: DatasetSummary) => boolean }) {
  const list = (datasets ?? []).filter(filter ?? (() => true))
  // Auto-select the most recent dataset when nothing (or a deleted id) is selected.
  useEffect(() => { if (datasets && list.length && !list.some((d) => d.id === value)) onChange(list[0].id) }, [datasets, value]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)} className="min-w-64">
      <option value="">— select dataset —</option>
      {list.map((d) => <option key={d.id} value={d.id}>{d.name} · {d.sensor} · {d.rows}×{d.cols}×{d.bands}</option>)}
    </select>
  )
}

export function ResultSelect({ results, value, onChange, type }:
  { results: ResultSummary[] | null; value: string; onChange: (v: string) => void; type?: 'unmixing' | 'indices' }) {
  const list = (results ?? []).filter((r) => !type || r.type === type)
  useEffect(() => { if (results && list.length && !list.some((r) => r.id === value)) onChange(list[0].id) }, [results, value]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)} className="min-w-72">
      <option value="">— select result —</option>
      {list.map((r) => <option key={r.id} value={r.id}>{r.type === 'indices' ? 'Indices' : r.model_name} · {r.dataset_name} · {r.created.slice(0, 16).replace('T', ' ')}</option>)}
    </select>
  )
}

/** Colour bar matching the backend's single-hue ramps. */
export const RAMPS = {
  blue: ['#0b1730', '#104281', '#256abf', '#3987e5', '#86b6ef', '#cde2fb'],
  orange: ['#1a0f08', '#6b2a0c', '#a8410f', '#d95926', '#f09a6c', '#fbd9c4'],
  gray: ['#000000', '#ffffff'],
}
export function ColorBar({ ramp, min, max, unit }: { ramp: keyof typeof RAMPS; min: string; max: string; unit?: string }) {
  return (
    <div className="flex items-center gap-2 text-xs text-ink-2">
      <span className="font-mono">{min}</span>
      <div className="h-2.5 w-40 rounded-sm" style={{ background: `linear-gradient(to right, ${RAMPS[ramp].join(',')})` }} />
      <span className="font-mono">{max}</span>
      {unit && <span>{unit}</span>}
    </div>
  )
}

export function DataTable({ head, rows }: { head: ReactNode[]; rows: ReactNode[][] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <thead><tr className="border-b border-navy-600 text-xs text-ink-3">{head.map((h, i) => <th key={i} className="px-2 py-1.5 font-medium">{h}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i} className="border-b border-navy-800 hover:bg-navy-800/60">{r.map((c, j) => <td key={j} className="px-2 py-1.5 font-mono text-ink-1">{c}</td>)}</tr>)}</tbody>
      </table>
    </div>
  )
}

export function KindBadge({ kind, platform }: { kind: string; platform: string }) {
  if (kind === 'benchmark') return <Badge tone="warn">Benchmark · airborne AVIRIS</Badge>
  if (platform === 'satellite') return <Badge tone="teal">Satellite</Badge>
  return <Badge>{kind}</Badge>
}
