// Project registry shared by the home screen, the top bar and the sidebar.
import { useEffect, useSyncExternalStore } from 'react'

export type Stage = 'draft' | 'preparing' | 'scoring' | 'ready' | 'active'
export type Domain = 'dashcam' | 'cctv' | 'drone' | 'other'
export type Project = {
  id: string; name: string; desc: string; domain: Domain
  kind: 'bdd' | 'mock' | 'sim' | 'workspace'; error?: string; val_set?: number
  source: { kind: 'upload' | 's3' | 'later' | 'folder'; uri: string; recursive?: boolean }
  classes: string[]; test_set: number; round_budget: number; first_round: 'random' | 'hard'; night_floor: boolean
  stage: Stage; progress: number; round: number; archived: boolean; favourite: boolean
  created: string; updated: string
  select?: { budget: number }
  stats: { pool_total: number; available: number; labeled: number; best_model: { name: string; map: number } | null }
}
type State = { projects: Project[]; current: string | null; demo_id: string; mock_id: string; kept_folder?: string | null }

/** One place for the lifecycle: label, what is going on, and the step that ends it. */
export const STAGES: Record<Stage, { label: string; tone: 'gray' | 'orange' | 'blue' | 'teal' | 'green'; doing: string; next: string }> = {
  draft: { label: 'Draft', tone: 'gray', doing: 'No images yet', next: 'Import images' },
  preparing: { label: 'Preparing pool', tone: 'orange', doing: 'Dedupe, drop broken, hold out and label the test set', next: 'Finish preparing' },
  scoring: { label: 'Scoring', tone: 'blue', doing: 'Committee scores every image', next: 'Finish scoring' },
  ready: { label: 'Ready', tone: 'teal', doing: 'Pool scored, round 1 can start', next: 'Start round 1' },
  active: { label: 'Active', tone: 'green', doing: 'Selection rounds running', next: 'Open rounds' },
}
export const STAGE_ORDER: Stage[] = ['draft', 'preparing', 'scoring', 'ready', 'active']
export const stageIndex = (s: Stage) => STAGE_ORDER.indexOf(s)

export function stageLine(p: Project) {
  if (p.stage === 'active') return `Round ${p.round} · ${p.id === 'urban' ? 'in review' : 'in progress'}`
  if (p.stage === 'preparing' || p.stage === 'scoring') return `${STAGES[p.stage].label} · ${p.progress}%`
  return STAGES[p.stage].doing
}

export const DOMAINS: Record<Domain, string> = { dashcam: 'Dashcam', cctv: 'Fixed CCTV', drone: 'Drone', other: 'Other' }

/** Classes a COCO-trained committee can see directly (BDD names mapped to COCO). */
const COCO = new Set(['person', 'pedestrian', 'bicycle', 'car', 'motorcycle', 'bus', 'train', 'truck', 'traffic light', 'stop sign',
  'boat', 'airplane', 'dog', 'cat', 'horse', 'bird', 'backpack', 'umbrella', 'handbag', 'suitcase', 'bench', 'fire hydrant', 'parking meter'])
export const committeeSees = (c: string) => COCO.has(c.trim().toLowerCase())

export const fmtDate = (iso: string) => new Date(iso + 'T00:00:00').toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })

// ---------- store ----------
let state: State | null = null
let loading = false
const subs = new Set<() => void>()
const emit = () => subs.forEach((f) => f())

export async function loadProjects() {
  loading = true
  const r = await fetch('/api/projects')
  state = await r.json()
  loading = false
  emit()
}

/** POST to a project endpoint; throws Error(message) with the server's reason on 4xx. */
export async function send<T = State>(url: string, body?: unknown): Promise<T & State> {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body ?? {}) })
  const j = await r.json()
  if (!r.ok) throw new Error(Array.isArray(j.detail) ? j.detail.map((d: unknown) => (typeof d === 'string' ? d : (d as { msg: string }).msg)).join(' ') : String(j.detail))
  state = { projects: j.projects, current: j.current, demo_id: j.demo_id, mock_id: j.mock_id }
  emit()
  return j
}

/** Non-hook form of `hasData`, for code outside React (navigation prefetch). */
export const currentHasData = () => {
  const c = state?.projects.find((p) => p.id === state?.current)
  return !!c && (c.id === state?.demo_id || c.id === state?.mock_id)
}

export function useProjects() {
  const s = useSyncExternalStore((f) => { subs.add(f); return () => subs.delete(f) }, () => state)
  useEffect(() => { if (!state && !loading) loadProjects() }, [])
  const current = s?.projects.find((p) => p.id === s.current) ?? null
  return { state: s, projects: s?.projects ?? [], current, isDemo: !!current && current.id === s?.demo_id, isMock: !!current && current.id === s?.mock_id,
    hasData: !!current && (current.id === s?.demo_id || current.id === s?.mock_id) }
}
