// Thin fetch helpers for the FastAPI backend (proxied at /api in dev, same origin in prod).
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'

// Count of requests in flight; the top bar shows progress while it is above zero.
let pending = 0
const subs = new Set<() => void>()
const bump = (d: number) => { pending += d; subs.forEach((f) => f()) }
export const usePending = () => useSyncExternalStore((f) => { subs.add(f); return () => { subs.delete(f) } }, () => pending)

/** A failed API call, with the server's own reason (FastAPI `detail`) when it sent one. */
export class ApiError extends Error {
  status: number
  url: string
  constructor(status: number, message: string, url: string) { super(message); this.status = status; this.url = url }
}

async function reason(r: Response): Promise<string> {
  try {
    const j = await r.json()
    const d = j?.detail
    if (Array.isArray(d)) return d.map((x: unknown) => (typeof x === 'string' ? x : (x as { msg?: string }).msg ?? '')).join(' ')
    if (typeof d === 'string') return d
  } catch { /* not JSON */ }
  return r.status === 409 ? 'This page has no data yet.' : `The server answered ${r.status}.`
}

export async function getJSON<T>(url: string): Promise<T> {
  bump(1)
  try {
    const r = await fetch(url)
    if (!r.ok) throw new ApiError(r.status, await reason(r), url)
    return await r.json()
  } finally { bump(-1) }
}

export async function postJSON<T>(url: string, body?: unknown): Promise<T> {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!r.ok) throw new ApiError(r.status, await reason(r), url)
  return r.json()
}

// Pages fetched ahead of a navigation: the target page takes its data from here on first render, once.
const prefetched = new Map<string, unknown>()
export const prefetch = (url: string) => getJSON(url).then((d) => { prefetched.set(url, d) })
const take = <T,>(url: string): T | null => { const d = prefetched.get(url); prefetched.delete(url); return (d as T) ?? null }

/** Load JSON from `url`; reloads when the url changes. `setData` lets mutations replace it.
 *  When the first load fails, the error is thrown during render, so the page's error boundary (in Layout) shows the server's reason
 *  instead of a loading skeleton that never ends. A failed reload keeps the data already shown. */
export function useApi<T>(url: string) {
  const [data, setData] = useState<T | null>(() => take<T>(url))
  const [error, setError] = useState<Error | null>(null)
  const seeded = useRef(data !== null)
  const reload = useCallback(() => {
    getJSON<T>(url).then((d) => { setError(null); setData(d) }).catch((e) => setError(e instanceof Error ? e : new Error(String(e))))
  }, [url])
  if (error && data === null) throw error
  useEffect(() => {
    if (seeded.current) { seeded.current = false; return }
    reload()
  }, [reload])
  return { data, error, setData, reload }
}

export const fmt = (n: number, digits = 0) =>
  n.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })
