import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { Navigate, Outlet, useLocation } from 'react-router-dom'
import { NavLink, useNavigate } from '../nav'
import { Menu, Toaster, toast } from './Dropdown'
import type { Entry } from './Dropdown'
import { useTheme } from '../theme'
import { usePending } from '../api'
import { useProjectActions } from './ProjectActions'
import { STAGES, loadProjects, stageIndex, useProjects } from '../projects'
import { usePipeline } from '../pages/Setup'
import { NotYet, PageBoundary } from './Empty'
import type { Project, Stage } from '../projects'
import {
  ChartColumn, Play, Users, ChevronDown, CircleHelp, FolderOpen, House, Images, ListFilter, Plug,
  ScanSearch, ScrollText, Search, Settings, Shapes, SlidersHorizontal, Tags, Moon, Sun, Star, Link2, Plus, Lock, LayoutGrid, Info } from 'lucide-react'

type Item = { to: string; label: string; icon: React.ComponentType<{ size?: number }>; count?: string; need?: Stage; only?: 'workspace'; not?: 'workspace' }

const PROJECT: Item[] = [
  { to: '/', label: 'Overview', icon: House },
  { to: '/pool', label: 'Image pool', icon: Images, count: '70k', need: 'preparing' },
  { to: '/pipeline', label: 'Run pipeline', icon: Play, only: 'workspace' },
  { to: '/committee', label: 'Model committee', icon: Users, need: 'ready' },
  { to: '/settings', label: 'Settings', icon: Settings },
]
const ROUND: Item[] = [
  { to: '/select', label: 'Selection', icon: SlidersHorizontal, need: 'active' },
  { to: '/concepts', label: 'Object concepts', icon: Shapes, need: 'active' },
  { to: '/review', label: 'Review', icon: ScanSearch, count: '10k', need: 'active' },
  { to: '/labeling', label: 'Labeling & export', icon: Tags, need: 'active' },
  { to: '/evaluate', label: 'Train & evaluate', icon: ChartColumn, need: 'active' },
]
/** For a folder project, the pipeline step each page needs. The sidebar locks and the page placeholder both read this, from the live
 *  pipeline state, so a tab opens the moment its step finishes. A "stale" step still has its files, so its pages stay open. */
export const NEEDS: Record<string, string> = {
  '/pool': 'ingest', '/committee': 'score', '/select': 'select', '/concepts': 'select', '/review': 'select', '/labeling': 'select', '/evaluate': 'labels',
}
type PStage = { key: string; label: string; state: string; why?: string }
const ready = (s?: PStage) => !!s && (s.state === 'done' || s.state === 'stale')
/** The unmet step of a folder-project page, or null when the page can open. Steps that are themselves running count as unmet. */
export function missing(path: string, stages: PStage[] | undefined): PStage | null {
  const key = NEEDS[path]
  if (!key || !stages) return null
  const s = stages.find((x) => x.key === key)
  return ready(s) ? null : s ?? null
}

const PLATFORM: Item[] = [
  { to: '/integrations', label: 'Labeling integrations', icon: Plug },
  { to: '/runs', label: 'Run log', icon: ScrollText },
]
/** Browser tab title of each page: "HardPick | <page>", named as in the sidebar. */
const TITLES: Record<string, string> = {
  ...Object.fromEntries([...PROJECT, ...ROUND, ...PLATFORM].map((i) => [i.to, i.label])),
  '/projects': 'Projects', '/projects/new': 'New project',
}

function NavGroup({ items, project, demo, stages }: { items: Item[]; project: Project | null; demo: boolean; stages?: PStage[] }) {
  const at = project ? stageIndex(project.stage) : -1
  const folder = project?.kind === 'workspace' && !!stages
  return (
    <>
      {items.filter((i) => (!i.only || project?.kind === i.only) && !(i.not && project?.kind === i.not)).map(({ to, label, icon: Icon, count, need }) => {
        const miss = folder ? missing(to, stages) : null
        if (folder ? !!miss : need && stageIndex(need) > at) {
          const why = folder ? `Needs “${miss!.label}”${miss!.state === 'running' || miss!.state === 'queued' ? ' (running now)' : ''} on Run pipeline` : `Unlocks at “${STAGES[need!].label}”`
          return (
            <span key={to} className="nav-item locked" aria-disabled="true" title={why}>
              <Icon size={16} />{label}<Lock size={13} className="count" aria-label={why} />
            </span>
          )
        }
        return (
          <NavLink key={to} to={to} end={to === '/'} className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}>
            <Icon size={16} />
            {label}
            {count && demo && <span className="count">{count}</span>}
          </NavLink>
        )
      })}
    </>
  )
}

const STATUS: Record<Stage, [string, string]> = {
  draft: ['No images yet', 'gray'], preparing: ['Preparing pool', 'orange'], scoring: ['Scoring', 'blue'], ready: ['Ready for round 1', 'teal'], active: ['Committee ready', ''],
}

/** Thin bar along the top edge: creeps forward while requests are in flight, then completes and fades. */
function TopProgress() {
  const busy = usePending() > 0
  const [w, setW] = useState(0)
  const [show, setShow] = useState(false)
  useEffect(() => {
    if (busy) {
      setShow(true); setW(8)
      const t = setInterval(() => setW((x) => x + (90 - x) * 0.12), 120)
      return () => clearInterval(t)
    }
    setW(100)
    const t = setTimeout(() => { setShow(false); setW(0) }, 260)
    return () => clearTimeout(t)
  }, [busy])
  return <div className="top-progress" role="progressbar" aria-label="Loading page" aria-hidden={!show} style={{ width: `${w}%`, opacity: show ? 1 : 0 }} />
}

export default function Layout({ home = false }: { home?: boolean }) {
  const { state, projects, current, hasData } = useProjects()
  const acts = useProjectActions()
  const { pathname } = useLocation()
  // New page, new reading position: always start at the top (the browser would otherwise keep the old scroll offset).
  useLayoutEffect(() => { if ('scrollRestoration' in history) history.scrollRestoration = 'manual'; window.scrollTo({ top: 0, left: 0, behavior: 'instant' as ScrollBehavior }) }, [pathname])
  useEffect(() => { const page = TITLES[pathname.replace(/\/+$/, '') || '/']; document.title = page ? `HardPick | ${page}` : 'HardPick' }, [pathname])
  const search = useRef<HTMLInputElement>(null)
  const { theme, toggle } = useTheme()
  const nav = useNavigate()

  const live = projects.filter((p) => !p.archived)
  const project: Entry[] = [
    { heading: 'Projects' },
    ...live.slice(0, 6).map((p): Entry => ({
      key: `p-${p.id}`, label: p.name, checked: p.id === current?.id,
      hint: p.stage === 'active' ? `round ${p.round}` : STAGES[p.stage].label.toLowerCase(),
      onSelect: () => { if (p.id !== current?.id) acts.open(p) },
    })),
    { key: 'all', label: 'All projects', icon: <LayoutGrid size={16} />, hint: `${projects.length}`, onSelect: () => nav('/projects') },
    { sep: true },
    ...(current ? acts.entries(current, { withOpen: false }).filter((e) => !('key' in e) || e.key !== 'tab') : []),
    { key: 'link', label: 'Copy link', icon: <Link2 size={16} />, shortcut: 'mod+l', onSelect: () => { navigator.clipboard?.writeText(window.location.href); toast('Link copied') } },
    { sep: true },
    { key: 'new', label: 'New project', icon: <Plus size={16} />, onSelect: () => nav('/projects/new') },
    { key: 'openfolder', label: 'Open project folder…', icon: <FolderOpen size={16} />, onSelect: () => nav('/projects?open=folder') },
  ]
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (e.key === '/' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName)) { e.preventDefault(); search.current?.focus() }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const pl = usePipeline(!home && current?.kind === 'workspace' ? current.id : null)
  // When a pipeline step changes state, the project card (stage, list size) changes too: reload it so the sidebar follows without a page reload.
  const sig = pl ? pl.stages.map((s) => `${s.key}:${s.state}`).join() : ''
  const lastSig = useRef(sig)
  useEffect(() => { if (sig && lastSig.current && sig !== lastSig.current) loadProjects(); lastSig.current = sig }, [sig])
  if (!home && state && !current) return <Navigate to="/projects" replace />
  const running = pl?.stages.find((x) => x.state === 'running') ?? pl?.stages.find((x) => x.state === 'queued')
  const [statusText, statusTone] = !current ? ['', '']
    : running ? [`${running.label}${running.job?.progress?.total ? ` · ${Math.round((running.job.progress.done / running.job.progress.total) * 100)}%` : ''}`, 'blue']
    : current.kind === 'workspace' && pl ? folderStatus(pl.stages)
    : STATUS[current.stage]
  const active = current?.stage === 'active'

  return (
    <div className="shell">
      <TopProgress />
      <header className="topbar">
        <NavLink to="/projects" className="logo" aria-label="HardPick, all projects">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" aria-hidden="true">
            <rect x="3" y="3" width="18" height="18" rx="3" /><path d="M8 15l3-3 2 2 3-4" />
          </svg>
        </NavLink>
        <span className="sep">/</span>
        {home
          ? <span className="crumb">Projects</span>
          : <Menu label="Project menu" entries={project} minWidth={260}><FolderOpen size={15} /> {current?.name ?? '…'} {current?.favourite && <Star size={13} fill="currentColor" style={{ color: 'var(--orange)' }} />}{current?.archived && <span className="tag">Archived</span>}<ChevronDown size={15} /></Menu>}
        <div style={{ marginLeft: 'auto', display: 'flex', gap: 10, alignItems: 'center' }}>
          {!home && current && <span className="status-pill"><span className={`dot ${statusTone}`} /> {statusText}{!running && current.kind !== 'workspace' && (current.stage === 'preparing' || current.stage === 'scoring') && ` · ${current.progress}%`}</span>}
          <button type="button" className="icon-btn" onClick={toggle} aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'} title={theme === 'dark' ? 'Light mode' : 'Dark mode'}>{theme === 'dark' ? <Sun size={17} /> : <Moon size={17} />}</button>
          <button type="button" className="icon-btn" aria-label="Help"><CircleHelp size={17} /></button>
        </div>
      </header>

      <div className="body">
        {!home && <nav className="sidebar" aria-label="Main navigation">
          <label className="search">
            <Search size={15} aria-hidden="true" />
            <input ref={search} type="search" placeholder="Search images, concepts…" aria-label="Search" />
            <span className="kbd" aria-hidden="true">/</span>
          </label>
          <div className="nav-label">Project</div>
          <NavGroup items={PROJECT} project={current} demo={hasData} stages={pl?.stages} />
          <div className="nav-label">Selection</div>
          <span className="chip-select round-select is-disabled" aria-disabled="true"><span style={{ display: 'flex', gap: 8, alignItems: 'center' }}><ListFilter size={15} /> {hasData ? '10,000 images per list' : active ? (current!.select?.budget ? `${current!.select.budget.toLocaleString('en-US')} images per list` : `Round ${current!.round}`) : current?.kind === 'workspace' ? 'No lists yet' : 'No rounds yet'}</span></span>
          <NavGroup items={ROUND} project={current} demo={hasData} stages={pl?.stages} />
          <div className="nav-label">Platform</div>
          <NavGroup items={PLATFORM} project={current} demo={hasData} />

        </nav>}

        <main className="main">
          {!home && current && !hasData && current.kind !== 'workspace' && pathname !== '/' && (
            <div className="callout info" style={{ display: 'flex', gap: 10 }}><Info size={16} style={{ flex: 'none', marginTop: 2 }} />
              <span>This page shows sample data from <strong>Urban dashcam</strong>. In the prototype only that project has data behind every page.</span></div>
          )}
          {(() => {
            const miss = current?.kind === 'workspace' && pl ? missing(pathname, pl.stages) : null
            const page = [...PROJECT, ...ROUND].find((i) => i.to === pathname)?.label ?? 'This page'
            // A folder project's step states are still on their way: do not mount a page that may need a step not run yet,
            // or it asks the server for data that is not there (409s in the console) before the placeholder replaces it.
            if (!home && NEEDS[pathname] && (!current || (current.kind === 'workspace' && !pl))) return null
            return miss
              ? <NotYet page={page} label={miss.label} state={miss.state} why={miss.why} busy={running?.label} />
              : <PageBoundary key={`${current?.id}:${pathname}`} retry={sig} workspace={current?.kind === 'workspace'}><Outlet /></PageBoundary>
          })()}
        </main>
        {acts.dialogs}
        <Toaster />
      </div>
    </div>
  )
}

/** A folder project's status, named after the furthest pipeline step it has finished (the BDD stage names do not fit it). */
function folderStatus(stages: { key: string; state: string }[]): [string, string] {
  const done = (k: string) => stages.some((s) => s.key === k && s.state === 'done')
  const failed = stages.find((s) => s.state === 'failed' || s.state === 'interrupted')
  if (failed) return ['A step failed', 'orange']
  if (done('evaluate')) return ['Evaluated', '']
  if (done('train')) return ['Trained · not evaluated', 'blue']
  if (done('labels')) return ['Labeled · not trained', 'blue']
  if (done('select')) return ['Lists ready · not labeled', 'blue']
  if (done('score')) return ['Scored · no lists yet', 'blue']
  if (done('ingest')) return ['Imported · not scored yet', 'gray']
  return ['Importing', 'gray']
}
