import { useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { Link, useNavigate } from '../nav'
import { Car, Cctv, Drone, Camera, Ellipsis, FolderOpen, FolderPlus, Plus, Search, Star, Info } from 'lucide-react'
import FolderPicker from '../components/FolderPicker'
import { toast } from '../components/Dropdown'
import { fmt } from '../api'
import { Loading, PageHead, Seg, Tile } from '../components/ui'
import type { Tone } from '../components/ui'
import { Menu, Select } from '../components/Dropdown'
import { useProjectActions } from '../components/ProjectActions'
import { DOMAINS, STAGES, STAGE_ORDER, fmtDate, send, stageIndex, stageLine, useProjects } from '../projects'
import type { Domain, Project, Stage } from '../projects'

const DOMAIN_ICON: Record<Domain, [React.ReactNode, Tone]> = {
  dashcam: [<Car size={18} />, 'blue'], cctv: [<Cctv size={18} />, 'teal'], drone: [<Drone size={18} />, 'pink'], other: [<Camera size={18} />, 'orange'],
}
type Sort = 'updated' | 'name' | 'created'

export default function Home() {
  const { state, projects, current } = useProjects()
  const { entries, open, dialogs } = useProjectActions()
  const nav = useNavigate()
  const [q, setQ] = useState('')
  const [view, setView] = useState<'live' | 'archived'>('live')
  const [stage, setStage] = useState<Stage | null>(null)
  const [sort, setSort] = useState<Sort>('updated')
  const [params, setParams] = useSearchParams()
  const [pickState, setPickState] = useState(false)
  const picking = pickState || params.get('open') === 'folder'  // the project menu links here with ?open=folder
  const setPicking = (v: boolean) => { setPickState(v); if (!v && params.get('open')) setParams({}, { replace: true }) }
  /** A project folder made here or copied from another computer (it holds hardpick-project.json) joins the library. */
  const openFolder = async (path: string) => {
    setPicking(false)
    try {
      const r = await send<{ project: Project }>('/api/projects/open-folder', { path })
      toast(`Opened ${r.project.name}`)
      nav('/')
    } catch (e) { toast((e as Error).message) }
  }

  const live = projects.filter((p) => !p.archived)
  const shown = useMemo(() => {
    const list = projects
      .filter((p) => (view === 'archived' ? p.archived : !p.archived))
      .filter((p) => view === 'archived' || !stage || p.stage === stage)
      .filter((p) => !q || `${p.name} ${p.desc}`.toLowerCase().includes(q.toLowerCase()))
    const by = { updated: (a: Project, b: Project) => b.updated.localeCompare(a.updated), created: (a: Project, b: Project) => b.created.localeCompare(a.created), name: (a: Project, b: Project) => a.name.localeCompare(b.name) }[sort]
    return [...list].sort((a, b) => Number(b.favourite) - Number(a.favourite) || by(a, b))
  }, [projects, view, stage, q, sort])

  if (!state) return <Loading />
  const archivedCount = projects.length - live.length

  return (
    <>
      <PageHead
        eyebrow="Local workspace"
        title="Projects"
        desc="A project is one kind of camera data with its own image pool, locked test set, committee and selection rounds. More footage from the same cameras goes into the existing project."
      />

      <section className="card" aria-label="Projects by stage">
        <div className="card-head" style={{ marginBottom: 12 }}>
          <h2>Lifecycle</h2>
          <span className="small muted">Every project moves left to right. Click a stage to filter.</span>
        </div>
        <div className="lifecycle">
          {STAGE_ORDER.map((s, i) => {
            const n = live.filter((p) => p.stage === s).length
            return (
              <button key={s} type="button" className={`lc-step ${stage === s ? 'on' : ''}`} aria-pressed={stage === s}
                onClick={() => { setView('live'); setStage(stage === s ? null : s) }}>
                <span className="lc-top"><span className={`dot ${STAGES[s].tone}`} /><span className="lc-name">{i + 1} · {STAGES[s].label}</span><span className="lc-n">{n}</span></span>
                <span className="lc-doing">{STAGES[s].doing}</span>
              </button>
            )
          })}
        </div>
      </section>

      <div className="toolbar">
        <label className="search" style={{ margin: 0, flex: '1 1 240px', maxWidth: 360 }}>
          <Search size={15} aria-hidden="true" />
          <input type="search" placeholder="Search projects" aria-label="Search projects" value={q} onChange={(e) => setQ(e.target.value)} />
        </label>
        <Seg fixed label="Show" value={view} onChange={(v) => { setView(v); setStage(null) }} options={[['live', `In use · ${live.length}`], ['archived', `Archived · ${archivedCount}`]]} />
        {stage && <button type="button" className="pill gray filter-chip" onClick={() => setStage(null)} aria-label={`Clear filter ${STAGES[stage].label}`}>{STAGES[stage].label} ✕</button>}
        <span style={{ marginLeft: 'auto', display: 'flex', gap: 8, alignItems: 'center' }}>
          <Select srLabel="Sort projects" compact value={sort} onChange={setSort} width={190} options={[
            { value: 'updated', label: 'Last updated' }, { value: 'created', label: 'Date created' }, { value: 'name', label: 'Name A–Z' },
          ]} />
          <button type="button" className="btn" onClick={() => setPicking(true)} title="A project folder made by HardPick, here or on another computer"><FolderOpen size={16} /> Open project folder</button>
          <button type="button" className="btn primary" onClick={() => nav('/projects/new')}><Plus size={16} /> New project</button>
        </span>
        {picking && <FolderPicker title="Open a project folder" images={false} onClose={() => setPicking(false)} onPick={openFolder} />}
      </div>

      <div className="grid g3 projects">
        {shown.map((p) => (
          <ProjectCard key={p.id} p={p} isCurrent={p.id === current?.id} menu={entries(p)} onOpen={() => open(p)}
            onFav={() => send(`/api/projects/${p.id}/update`, { favourite: !p.favourite })} />
        ))}
        {view === 'live' && !stage && !q && (
          <Link to="/projects/new" className="pcard new">
            <Tile tone="blue"><FolderPlus size={18} /></Tile>
            <strong>New project</strong>
            <span className="small muted">For new cameras, scenes or classes. Five short steps.</span>
          </Link>
        )}
      </div>
      {shown.length === 0 && (
        <div className="empty"><span className="muted">{view === 'archived' ? 'No archived projects.' : 'No projects match these filters.'}</span>
          <button type="button" className="btn" onClick={() => { setQ(''); setStage(null); setView('live') }}>Clear filters</button></div>
      )}

      <div className="callout info" style={{ display: 'flex', gap: 10 }}>
        <Info size={16} style={{ flex: 'none', marginTop: 2 }} />
        <span><strong>New project or more images?</strong> Same cameras and scenes with more footage → <em>Import images</em> in that project, so its rounds and test set stay comparable.
          Different cameras, scenes or classes → a new project with its own test set.</span>
      </div>
      {dialogs}
    </>
  )
}

function ProjectCard({ p, isCurrent, menu, onOpen, onFav }: { p: Project; isCurrent: boolean; menu: ReturnType<ReturnType<typeof useProjectActions>['entries']>; onOpen: () => void; onFav: () => void }) {
  const [icon, tone] = DOMAIN_ICON[p.domain]
  const st = STAGES[p.stage]
  const idx = stageIndex(p.stage)
  const s = p.stats
  return (
    <article className={`pcard ${p.archived ? 'archived' : ''}`}>
      <div className="pc-head">
        <Tile tone={tone}>{icon}</Tile>
        <div style={{ minWidth: 0, flex: 1 }}>
          <button type="button" className="pc-name" onClick={onOpen}>{p.name}</button>
          <div className="small muted pc-desc">{DOMAINS[p.domain]}{p.desc ? ` · ${p.desc}` : ''}</div>
        </div>
        <button type="button" className={`icon-btn ghost ${p.favourite ? 'fav' : ''}`} onClick={onFav} aria-pressed={p.favourite} aria-label={p.favourite ? `Remove ${p.name} from favourites` : `Add ${p.name} to favourites`}>
          <Star size={16} fill={p.favourite ? 'currentColor' : 'none'} />
        </button>
        <Menu label={`Actions for ${p.name}`} className="icon-btn ghost" entries={menu} align="end" minWidth={230}><Ellipsis size={16} /></Menu>
      </div>

      <div className="pc-stage">
        <span className={`pill ${p.archived ? 'gray' : st.tone}`}>{p.archived ? 'Archived' : st.label}</span>
        <span className="small muted">{stageLine(p)}</span>
        {isCurrent && <span className="tag" style={{ marginLeft: 'auto' }}>Open now</span>}
      </div>
      <div className="pc-track" aria-label={`Stage ${idx + 1} of 5: ${st.label}`}>
        {STAGE_ORDER.map((x, i) => (
          <span key={x} className={i < idx ? 'done' : i === idx ? (p.stage === 'active' ? 'done' : 'now') : ''}
            style={i === idx && (p.stage === 'preparing' || p.stage === 'scoring') ? { ['--pct' as string]: `${p.progress}%` } : undefined} />
        ))}
      </div>

      <dl className="pc-stats">
        <div><dt>Pool</dt><dd>{s.pool_total ? fmt(s.pool_total) : '—'}</dd></div>
        <div><dt>Labeled</dt><dd>{s.labeled ? fmt(s.labeled) : '—'}</dd></div>
        <div><dt>Best model</dt><dd>{s.best_model ? <>{s.best_model.name} · {fmt(s.best_model.map, 1)}</> : '—'}</dd></div>
      </dl>

      <div className="pc-foot">
        <span className="small muted">Updated {fmtDate(p.updated)}</span>
        <button type="button" className="btn sm" style={{ marginLeft: 'auto' }} onClick={onOpen}>{p.archived ? 'View' : p.stage === 'active' ? 'Open' : 'Continue setup'}</button>
      </div>
    </article>
  )
}
