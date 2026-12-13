// Run pipeline as a node canvas: one node per step, wired by what each needs, with live progress and a live log underneath.
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { X, Ban, ChartColumn, ChevronDown, ChevronUp, Copy, Cpu, FolderOpen, Gauge, ListChecks, Lock, Minus, MoreHorizontal, Network, Play, Plus, RotateCw, ScanSearch, Scan, Square, Tags, Users } from 'lucide-react'
import { fmt, getJSON } from '../api'
import { Loading } from '../components/ui'
import { Menu, toast } from '../components/Dropdown'
import { useProjects } from '../projects'
import { useNavigate } from '../nav'

type Metrics = { img_per_s?: number; peak_vram_gb?: number | null; n_images?: number; batch_size?: number }
type Job = { id: string; stage: string; state: string; progress: { done: number; total: number; message: string }; queued_at: number; started_at: number | null; finished_at: number | null; error: string | null; position: number | null; attempt: number; metrics?: Metrics }
type Row = {
  key: string; label: string; desc: string; where: string; needs: string[]; state: string; why: string; available: boolean; job: Job | null; can_run: boolean; env: string
  facts: [string, string][]; options?: { budget?: { min: number; max: number; default: number; pool: number }; train?: TrainOpts; committee?: CommitteeOpts } | null
}
type CommitteeOpts = { members: { key: string; label: string; kind: string; state: 'done' | 'kept' | 'running' | 'waiting' }[]; kept: string[] }
type TrainOpts = { min: number; max: number; default: number; arms: string[]; epochs_done: Record<string, number>; has_models: boolean; val: [number, number] }
type Chain = { active: boolean; until: string; plan: string[]; done: string[]; current: string | null; reason: string | null; started_at: number; finished_at: number | null }
type Hist = { id: string; stage: string; state: string; queued_at: number; started_at: number | null; finished_at: number | null; error: string | null }
type Data = { stages: Row[]; busy: boolean; chain: Chain | null; history: Hist[] }

const TONE: Record<string, string> = { done: 'green', running: 'blue', queued: 'orange', ready: 'teal', stale: 'orange', failed: 'red', cancelled: 'gray', interrupted: 'red', locked: 'gray', unavailable: 'gray' }
const LABEL: Record<string, string> = { done: 'Done', running: 'Running', queued: 'Queued', ready: 'Ready', stale: 'Out of date', failed: 'Failed', cancelled: 'Cancelled', interrupted: 'Interrupted', locked: 'Locked', unavailable: 'Not built yet' }
const ICON: Record<string, React.ComponentType<{ size?: number }>> = { ingest: FolderOpen, committee: ScanSearch, score: Gauge, embed: Network, select: ListChecks, labels: Tags, train: Cpu, evaluate: ChartColumn }
const iconOf = (k: string) => ICON[k] ?? Scan
const COL: Record<string, number> = { ingest: 0, committee: 1, score: 2, embed: 3, select: 4, labels: 5, train: 6, evaluate: 7 }
const W = 330, GX = 100, GY = 26, PAD = 70, ANCHOR = 25, PER_ROW = 4, GROW = 110  // steps wrap after PER_ROW, the next row starts on the left
const placeOf = (k: string) => { const c = COL[k] ?? 0; return { row: Math.floor(c / PER_ROW), col: c % PER_ROW } }
const LAST = Math.max(...Object.values(COL))
const EDGE: Record<string, string> = { done: 'var(--green)', running: 'var(--blue)', queued: 'var(--orange)', failed: 'var(--red)', interrupted: 'var(--red)' }

const moved = { current: false } // set while a drag on the canvas is in progress, so the click that ends it does not select a node
/** What the main button of a node says. Training is the one step that is run in pieces, so its wording follows what is on disk. */
function actionLabel(s: Row): string {
  const rerun = ['done', 'stale', 'failed', 'cancelled', 'interrupted'].includes(s.state)
  if (s.key === 'train') {
    const e = Object.values(s.options?.train?.epochs_done ?? {})
    const some = e.some((n) => n > 0)
    if (s.state === 'done') return 'Train more'
    if (some && e.some((n) => n === 0)) return 'Train the new ones' // a method was added after the others were trained
    if (some) return 'Resume'
    return rerun ? 'Train again' : 'Train'
  }
  if (s.key === 'committee' && (s.options?.committee?.kept.length ?? 0) > 0) return 'Resume'
  return rerun ? 'Run again' : 'Run'
}
/** Old job records from before the committee was one step still show in the history under their own name. */
const OLD_STEP: Record<string, string> = { predict_c1_frcnn: 'Faster R-CNN predicts (old, single model)', predict_c2_yolox: 'YOLOX-m predicts (old, single model)', predict_c3_dfine: 'D-FINE-M predicts (old, single model)' }
const MEMBER_TONE: Record<string, string> = { done: 'green', kept: 'green', running: 'blue', waiting: 'gray' }
const MEMBER_TEXT: Record<string, string> = { done: 'Done', kept: 'Kept', running: 'Running', waiting: 'Waiting' }

/** The three committee members inside the one committee node: they run in turn, as one run, and are never run alone. */
function Members({ c, state }: { c: CommitteeOpts; state: string }) {
  const stopped = ['failed', 'cancelled', 'interrupted'].includes(state)
  return (
    <Sec>
      {c.members.map((m, i) => (
        <div key={m.key} className="pl-kv" style={{ alignItems: 'center' }}>
          <span>{i + 1}. {m.label} <span className="muted">· {m.kind}</span></span>
          <span className={`pill ${MEMBER_TONE[m.state] ?? 'gray'}`}>{stopped && m.state === 'waiting' ? 'Not run' : MEMBER_TEXT[m.state] ?? m.state}</span>
        </div>
      ))}
      {stopped && c.kept.length > 0 && <div className="pl-note">Resume keeps the {c.kept.length === 1 ? 'model' : `${c.kept.length} models`} this run already finished (same images, same settings) and runs the rest. The new predictions are used only when all three are done.</div>}
    </Sec>
  )
}
const secs = (a: number | null, b: number | null) => (a && b ? Math.max(0, b - a) : null)
const dur = (s: number | null) => (s === null ? '–' : s < 90 ? `${s.toFixed(s < 10 ? 1 : 0)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`)
const clock = (t: number | null) => (t ? new Date(t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : '–')
const day = (t: number | null) => (t ? new Date(t * 1000).toLocaleDateString([], { day: 'numeric', month: 'short' }) : '')

/** The log keeps every progress line; the dock shows the last one as a status line, and hides our own bookkeeping lines. */
const isProgress = (l: string) => l.startsWith('@@progress ')
const isHidden = (l: string) => isProgress(l) || l.startsWith('@@metrics ')
const lineTone = (l: string) => (/(^error:|\bERROR\b|Traceback|Exception|\bFailed\b)/.test(l) ? 'var(--red)' : /\bWARNING\b|warn/i.test(l) ? 'var(--orange)' : l.startsWith('[runner]') ? 'var(--muted)' : undefined)

function Sec({ children }: { children: React.ReactNode }) {
  return <div className="pl-sec">{children}</div>
}
function KV({ k, v, strong }: { k: string; v: React.ReactNode; strong?: boolean }) {
  return <div className="pl-kv"><span>{k}</span><span style={strong ? { fontWeight: 600 } : undefined}>{v}</span></div>
}

type NodeProps = {
  row: Row; selected: boolean; now: number; chainBusy: boolean
  onSelect: () => void; onRun: (extra?: Record<string, unknown>) => void; onCancel: () => void; onOpenLabels: () => void; onOpenCommittee: () => void; onLog: () => void; measure: (el: HTMLElement | null) => void
}

function Node({ row: s, selected, now, chainBusy, onSelect, onRun, onCancel, onOpenLabels, onOpenCommittee, onLog, measure }: NodeProps) {
  const j = s.job
  const running = s.state === 'running', queued = s.state === 'queued'
  const active = running || queued
  const pct = j && j.progress.total ? Math.min(100, Math.round((j.progress.done / j.progress.total) * 100)) : 0
  const el = j && j.started_at ? secs(j.started_at, j.finished_at ?? now) : null
  const eta = running && j && j.progress.total > 0 && j.progress.done > 0 && el ? (el * (j.progress.total - j.progress.done)) / j.progress.done : null
  const Icon = iconOf(s.key)
  const rerun = ['done', 'stale', 'failed', 'cancelled', 'interrupted'].includes(s.state)
  const labels = s.key === 'labels'
  const scored = s.key === 'score' && (s.state === 'done' || s.state === 'stale')  // the Model committee page reads the scores this step writes
  const message = j?.progress.message?.replace(/^\d{4}-\d\d-\d\d [\d:]+ \| \w+\s+\| [\w.]+ \| /, '')

  return (
    <div ref={measure} className={`pl-node ${s.state} ${selected ? 'sel' : ''}`} data-node={s.key} onClick={() => { if (!moved.current) onSelect() }}>
      {s.key === 'ingest' && <span className="pl-start">Start</span>}
      {COL[s.key] !== 0 && <span className={`pl-handle in${placeOf(s.key).col === 0 ? ' top' : ''}`} aria-hidden="true" />}
      {COL[s.key] !== LAST && <span className={`pl-handle out${placeOf(s.key).col === PER_ROW - 1 ? ' bottom' : ''}`} aria-hidden="true" />}
      <div className="pl-head">
        <span className="pl-ico"><Icon size={16} /></span>
        <strong>{s.label}</strong>
        <span className={`pill ${TONE[s.state] ?? 'gray'}`} style={{ marginLeft: 'auto' }}>{LABEL[s.state] ?? s.state}</span>
        <span>
          <Menu label={`${s.label} menu`} className="pl-more" align="end" minWidth={190} entries={[
            ...(labels ? [{ key: 'open', label: 'Open labeling page', icon: <Tags size={15} />, onSelect: onOpenLabels, disabled: !s.can_run }] : s.available ? [{ key: 'run', label: actionLabel(s), icon: rerun ? <RotateCw size={15} /> : <Play size={15} />, onSelect: () => onRun(), disabled: !s.can_run || chainBusy }] : []),
            ...(scored ? [{ key: 'committee', label: 'Open Model committee', icon: <Users size={15} />, onSelect: onOpenCommittee }] : []),
            ...(s.key === 'committee' && (s.options?.committee?.kept.length ?? 0) > 0 && !active ? [{ key: 'fresh', label: 'Start over (all three models)', icon: <RotateCw size={15} />, onSelect: () => onRun({ fresh: true }), disabled: !s.can_run || chainBusy }] : []),
            ...(active && j ? [{ key: 'cancel', label: 'Cancel this job', icon: <Ban size={15} />, onSelect: onCancel }] : []),
            ...(j ? [{ key: 'log', label: 'Show log', icon: <Scan size={15} />, onSelect: onLog }, { key: 'copy', label: 'Copy job id', icon: <Copy size={15} />, onSelect: () => { navigator.clipboard?.writeText(j.id); toast('Job id copied') } }] : []),
          ]}><MoreHorizontal size={16} /></Menu>
        </span>
      </div>
      <p className="pl-desc">{s.desc}</p>
      {s.options?.committee && <Members c={s.options.committee} state={s.state} />}

      {running && j && (
        <Sec>
          <div className="pl-prog"><span className="pl-pulse" />{message || 'Working'}</div>
          <div className="bar-track" aria-label={`${pct}% done`}><div className="bar-fill" style={{ width: `${pct}%`, background: 'var(--c-blue)' }} /></div>
          <div className="pl-kv"><span>{j.progress.total ? `${fmt(j.progress.done)} of ${fmt(j.progress.total)} · ${pct}%` : 'Starting'}</span><span>{dur(el)}{eta ? ` · about ${dur(eta)} left` : ''}</span></div>
          {j.attempt > 1 && <div className="pl-note">Second attempt with a smaller batch (the first ran out of GPU memory).</div>}
        </Sec>
      )}
      {queued && <Sec><div className="pl-prog">Waiting for the current job{j?.position ? ` · place ${j.position}` : ''}</div></Sec>}

      {(s.state === 'failed' || s.state === 'interrupted') && s.why && <div className="pl-err">{s.why.length > 110 ? s.why.slice(0, 110) + '…' : s.why}</div>}
      {s.state === 'stale' && <div className="pl-warn">Out of date: an earlier step changed.</div>}
      {(s.state === 'locked' || s.state === 'unavailable') && s.why && <div className="pl-lock"><Lock size={12} />{s.why.length > 70 ? s.why.slice(0, 70) + '…' : s.why}</div>}

      <div className="pl-foot">
        {active && j && <button type="button" className="btn sm" onClick={onCancel}>{s.key === 'train' ? <><Square size={12} /> Stop</> : <><Ban size={13} /> Cancel</>}</button>}
        {!active && labels && <button type="button" className={`btn sm ${s.state === 'done' ? '' : 'primary'}`} disabled={!s.can_run} onClick={onOpenLabels}><Tags size={13} /> Open labeling</button>}
        {!active && !labels && s.available && <button type="button" className={`btn sm ${s.can_run && !rerun ? 'primary' : ''}`} disabled={!s.can_run || chainBusy} onClick={() => onRun()} title={chainBusy ? 'A run of several steps is in progress' : undefined}>
          {rerun ? <><RotateCw size={13} /> {actionLabel(s)}</> : <><Play size={13} /> {actionLabel(s)}</>}</button>}
        {!active && scored && <button type="button" className="btn sm" onClick={(e) => { e.stopPropagation(); onOpenCommittee() }}><Users size={13} /> View difficulty</button>}

      </div>
    </div>
  )
}


function Detail({ row: s, budget, setBudget, epochs, setEpochs, onReset, onClose }: { row: Row; budget: string; setBudget: (v: string) => void; epochs: string; setEpochs: (v: string) => void; onReset: () => void; onClose: () => void }) {
  const [sure, setSure] = useState(false)
  const tr = s.options?.train
  const j = s.job
  const ob = s.options?.budget
  const Icon = iconOf(s.key)
  const active = s.state === 'running' || s.state === 'queued'
  return (
    <aside className="pl-detail" aria-label={`${s.label} details`}>
      <div className="pl-head" style={{ padding: 0 }}>
        <span className="pl-ico"><Icon size={16} /></span><strong>{s.label}</strong>
        <span className={`pill ${TONE[s.state] ?? 'gray'}`}>{LABEL[s.state] ?? s.state}</span>
        <button type="button" className="icon-btn" style={{ width: 28, height: 28, marginLeft: 'auto' }} onClick={onClose} aria-label="Close details"><X size={14} /></button>
      </div>
      <p className="pl-desc" style={{ padding: 0 }}>{s.desc}</p>
      <Sec>
        <KV k="Runs on" v={s.where} />
        {s.env && <KV k="Setup" v={s.env} />}
        <KV k="Needs" v={s.needs.length ? s.needs.join(', ') : 'a folder of pictures'} />
      </Sec>
      {s.key === 'committee' && (
        <Sec><div className="pl-note">The three models run as one block. The score that follows first calibrates their confidences against each other, then measures how much they disagree on each picture, so the three sets of predictions are only comparable when they come from the same run. You cannot run one model, or two, on its own; a stopped or failed run can be resumed (the models it finished are kept) or started over.</div></Sec>
      )}
      {s.facts.length > 0 && <Sec>{s.facts.map(([k, v]) => <KV key={k} k={k} v={v} />)}</Sec>}
      {ob && !active && (
        <Sec>
          <label className="pl-kv" style={{ alignItems: 'center' }}><span>Images to label</span>
            <input className="field" type="number" style={{ width: 96, height: 28, textAlign: 'right' }} min={ob.min} max={ob.max} placeholder={String(ob.default)} value={budget} onChange={(e) => setBudget(e.target.value)} aria-label="Images to label" />
          </label>
          <div className="pl-note">Between {ob.min} and {fmt(ob.max)}: at most half of the {fmt(ob.pool)} pool pictures. Empty means {ob.default}.</div>
        </Sec>
      )}
      {tr && !active && (
        <Sec>
          <label className="pl-kv" style={{ alignItems: 'center' }}><span>Epochs per model (total)</span>
            <input className="field" type="number" style={{ width: 80, height: 28, textAlign: 'right' }} min={tr.min} max={tr.max} placeholder={String(tr.default)} value={epochs} onChange={(e) => setEpochs(e.target.value)} aria-label="Epochs per model" />
          </label>
          {tr.arms.map((a) => <KV key={a} k={a} v={`${tr.epochs_done[a] ?? 0} epoch${(tr.epochs_done[a] ?? 0) === 1 ? '' : 's'} done`} />)}
          <div className="pl-note">The number is the total each model should reach. A model that already has that many is left alone, so "2" after a stop at 1 trains one more epoch, and the same number again does nothing. Stop saves every finished epoch; the one in progress is lost. Keep the same number for every model when you compare them: the box starts at the furthest one, so a method added later catches up.</div>
        </Sec>
      )}
      {tr && !active && tr.has_models && (
        <Sec>
          <div className="pl-note">Starting over removes the trained models and their evaluation (the labels stay). It is also needed before changing the labels or the chosen images.</div>
          {sure ? <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}><button type="button" className="btn sm" style={{ flex: '1 1 auto' }} onClick={() => { setSure(false); onReset() }}>Yes, remove the models</button><button type="button" className="btn sm" style={{ flex: '1 1 auto' }} onClick={() => setSure(false)}>Keep them</button></div>
            : <button type="button" className="btn sm" onClick={() => setSure(true)}>Remove trained models…</button>}
        </Sec>
      )}
      {s.key === 'evaluate' && s.state !== 'locked' && (
        <Sec><div className="pl-note">Every model is measured on the locked test images, and each method is compared with the random one. A comparison is only fair when both have the same number of epochs; the result says so.</div></Sec>
      )}
      {j && !active && (
        <Sec>
          <KV k="Last run" v={`${clock(j.started_at)} ${day(j.started_at)}`} />
          <KV k="Took" v={dur(secs(j.started_at, j.finished_at))} />
          {j.attempt > 1 && <KV k="Attempts" v={`${j.attempt} (smaller batch after running out of GPU memory)`} />}
          <KV k="Job" v={<code style={{ fontSize: 11.5 }}>{j.id}</code>} />
        </Sec>
      )}
      {(s.state === 'failed' || s.state === 'interrupted') && s.why && <div className="pl-err">{s.why}</div>}
      {s.state === 'stale' && s.why && <div className="pl-warn">{s.why}</div>}
      {(s.state === 'locked' || s.state === 'unavailable') && s.why && <div className="pl-lock"><Lock size={12} />{s.why}</div>}
    </aside>
  )
}

export default function Pipeline() {
  const { current } = useProjects()
  const nav = useNavigate()
  const pid = current?.id
  const [data, setData] = useState<Data | null>(null)
  const [now, setNow] = useState(Date.now() / 1000)
  const [budget, setBudget] = useState('')
  const [epochs, setEpochs] = useState('')
  const [sel, setSel] = useState<string | null>(null)
  const [logJob, setLogJob] = useState<string | null>(null)
  const [tab, setTab] = useState<'log' | 'history'>('log')
  const [dock, setDock] = useState(false)
  const [follow, setFollow] = useState(true)
  const [lines, setLines] = useState<string[]>([])
  const [logState, setLogState] = useState<{ state: string; msg: string }>({ state: '', msg: '' })
  const [heights, setHeights] = useState<Record<string, number>>({})
  const [view, setView] = useState({ x: 0, y: 0, k: 1 })
  const [fitted, setFitted] = useState(false)
  const wrap = useRef<HTMLDivElement>(null)
  const pan = useRef<{ x: number; y: number; vx: number; vy: number } | null>(null)
  const logBox = useRef<HTMLDivElement>(null)
  const offset = useRef(0)
  const userPicked = useRef(false)

  const active = !!data?.stages.some((s) => s.state === 'running' || s.state === 'queued')
  const chain = data?.chain ?? null
  const chainBusy = !!chain?.active

  const load = useCallback(() => {
    if (!pid || current?.kind !== 'workspace') return  // demo projects have no pipeline: nothing to ask for
    getJSON<Data>(`/api/projects/${pid}/stages`).then(setData).catch(() => undefined)
  }, [pid, current?.kind])
  useEffect(() => { setData(null); setFitted(false); setSel(null); setLogJob(null); userPicked.current = false; load() }, [pid]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const t = window.setInterval(() => { setNow(Date.now() / 1000); load() }, active || chainBusy ? 800 : 4000)
    return () => window.clearInterval(t)
  }, [active, chainBusy, load])

  // follow the work: the node that is running becomes the selected one, unless the user picked another
  const runningKey = data?.stages.find((s) => s.state === 'running')?.key
  useEffect(() => { if (runningKey) setDock(true) }, [runningKey])
  useEffect(() => { if (runningKey && !userPicked.current) { setSel(runningKey) } }, [runningKey])
  const selRow = data?.stages.find((s) => s.key === sel) ?? null
  const shownJob = logJob ?? selRow?.job?.id ?? null
  const shownState = data?.stages.flatMap((s) => (s.job ? [s.job] : [])).find((j) => j.id === shownJob)?.state ?? data?.history.find((h) => h.id === shownJob)?.state ?? ''

  // live log: the first call reads the whole log, then only what was added
  useEffect(() => { offset.current = 0; setLines([]); setLogState({ state: '', msg: '' }) }, [shownJob])
  useEffect(() => {
    if (!shownJob) return
    let stopped = false
    const pull = () => getJSON<{ lines: string[]; offset: number; state: string; progress: { done: number; total: number; message: string } }>(`/api/jobs/${shownJob}/log?offset=${offset.current}`).then((r) => {
      if (stopped) return
      if (r.offset < offset.current) setLines([])
      offset.current = r.offset
      if (r.lines.length) setLines((old) => [...old, ...r.lines.filter((l) => !isHidden(l))].slice(-3000))
      const last = [...r.lines].reverse().find(isProgress)
      setLogState((o) => ({ state: r.state, msg: last ? last.replace(/^@@progress (\d+) (\d+) ?/, (_m, a, b) => `${a}/${b} `) : o.msg }))
    }).catch(() => undefined)
    pull()
    const t = window.setInterval(pull, shownState === 'running' || shownState === 'queued' ? 700 : 2500)
    return () => { stopped = true; window.clearInterval(t) }
  }, [shownJob, shownState])
  useEffect(() => { if (follow && logBox.current) logBox.current.scrollTop = logBox.current.scrollHeight }, [lines, follow, dock, tab])

  // layout of the nodes
  const rows = data?.stages ?? []
  const layout = useMemo(() => {
    // steps in order, PER_ROW to a row; a row starts below the tallest step of the row above (the wire turns in the gap)
    const cells = new Map<string, Row[]>()
    rows.forEach((r) => { const { row, col } = placeOf(r.key); const id = `${row}:${col}`; cells.set(id, [...(cells.get(id) ?? []), r]) })
    const h = (k: string) => heights[k] ?? 300
    const nRows = Math.max(0, ...rows.map((r) => placeOf(r.key).row)) + 1
    const rowH = Array.from({ length: nRows }, (_, i) => Math.max(200, ...[...cells].filter(([id]) => id.startsWith(`${i}:`))
      .map(([, rs]) => rs.reduce((a, r) => a + h(r.key), 0) + GY * (rs.length - 1))))
    const rowY = rowH.map((_, i) => PAD + rowH.slice(0, i).reduce((a, x) => a + x + GROW, 0))
    const pos: Record<string, { x: number; y: number }> = {}
    cells.forEach((rs, id) => {
      const [row, col] = id.split(':').map(Number)
      let y = rowY[row]  // every step of a row starts on the same line, so neighbours are joined by straight wires
      rs.forEach((r) => { pos[r.key] = { x: PAD + col * (W + GX), y }; y += h(r.key) + GY })
    })
    const nCols = Math.min(PER_ROW, Math.max(0, ...rows.map((r) => COL[r.key] ?? 0)) + 1)
    return { pos, rowY, rowH, width: PAD * 2 + nCols * W + (nCols - 1) * GX, height: rowY[nRows - 1] + rowH[nRows - 1] + PAD }
  }, [rows, heights])

  const fit = useCallback(() => {
    const el = wrap.current
    if (!el || !layout.width) return
    const k = Math.min(el.clientWidth / layout.width, el.clientHeight / layout.height, 1)
    setView({ k, x: (el.clientWidth - layout.width * k) / 2, y: Math.max(8, (el.clientHeight - layout.height * k) / 2) })
  }, [layout.width, layout.height])
  // open readable (not squeezed to fit): centre the step that matters now, and let the user pan or press Fit for the whole picture
  const focus = useCallback((key?: string) => {
    const el = wrap.current
    if (!el || !rows.length) return
    const row = rows.find((r) => r.key === key) ?? rows.find((r) => r.state === 'running') ?? rows.find((r) => r.available && r.state !== 'done') ?? [...rows].reverse().find((r) => r.available) ?? rows[0]
    const at = layout.pos[row.key]
    if (!at) return
    const k = Math.min(1, Math.max(0.5, el.clientHeight / (layout.height * 0.62)), el.clientWidth / (W * 1.5))
    const h = heights[row.key] ?? 300
    setView({ k, x: el.clientWidth / 2 - (at.x + W / 2) * k, y: h * k > el.clientHeight - 24 ? 12 - at.y * k : Math.min(8, Math.max(el.clientHeight - layout.height * k - 8, el.clientHeight / 2 - (at.y + h / 2) * k)) })
  }, [rows, layout, heights])
  // the log opening or closing changes the canvas height, and a new step starting is the news: keep the step in view
  const focusRef = useRef(focus)
  focusRef.current = focus
  useEffect(() => { if (fitted && !pan.current) window.setTimeout(() => focusRef.current(runningKey ?? sel ?? undefined), 60) }, [dock, runningKey, sel === null]) // eslint-disable-line react-hooks/exhaustive-deps
  useLayoutEffect(() => {
    if (!fitted && data && Object.keys(heights).length >= rows.length) { focus(); setFitted(true) }
  }, [fitted, data, heights, rows.length, focus])

  const measure = useCallback((key: string) => (el: HTMLElement | null) => {
    if (!el) return
    const h = el.offsetHeight
    setHeights((o) => (Math.abs((o[key] ?? 0) - h) > 1 ? { ...o, [key]: h } : o))
  }, [])
  // nodes change height as their content changes (progress bar, facts): keep measuring
  useEffect(() => {
    const root = wrap.current
    if (!root || typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver((es) => {
      setHeights((o) => {
        let next = o
        es.forEach((e) => {
          const key = (e.target as HTMLElement).dataset.node
          if (key && Math.abs((o[key] ?? 0) - (e.target as HTMLElement).offsetHeight) > 1) next = { ...next, [key]: (e.target as HTMLElement).offsetHeight }
        })
        return next
      })
    })
    root.querySelectorAll('[data-node]').forEach((n) => ro.observe(n))
    return () => ro.disconnect()
  }, [rows.length, fitted])

  // pan and zoom
  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const r = el.getBoundingClientRect()
      const cx = e.clientX - r.left, cy = e.clientY - r.top
      setView((v) => {
        const k = Math.min(1.6, Math.max(0.12, v.k * Math.exp(-e.deltaY * 0.0015)))
        return { k, x: cx - ((cx - v.x) * k) / v.k, y: cy - ((cy - v.y) * k) / v.k }
      })
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [data === null])
  const zoom = (f: number) => setView((v) => {
    const el = wrap.current
    const cx = (el?.clientWidth ?? 0) / 2, cy = (el?.clientHeight ?? 0) / 2
    const k = Math.min(1.6, Math.max(0.12, v.k * f))
    return { k, x: cx - ((cx - v.x) * k) / v.k, y: cy - ((cy - v.y) * k) / v.k }
  })

  const post = async (url: string, body?: unknown) => {
    const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body ?? {}) })
    if (!r.ok) { const j = await r.json().catch(() => ({})); toast(Array.isArray(j.detail) ? j.detail.join(' ') : String(j.detail ?? 'Not allowed now')) }
    load()
    return r.ok
  }
  const run = (key: string, extra: Record<string, unknown> = {}) => {
    userPicked.current = false
    const params = key === 'select' && budget ? { budget: Number(budget) } : key === 'train' ? { epochs: Number(epochs || data?.stages.find((r) => r.key === 'train')?.options?.train?.default || 1) } : {}
    return post(`/api/projects/${pid}/stages/${key}/run`, { params: { ...params, ...extra } })
  }
  const resetModels = async () => { const r = await fetch(`/api/projects/${pid}/models/reset`, { method: 'POST' }); if (!r.ok) { const j = await r.json().catch(() => ({})); toast(Array.isArray(j.detail) ? j.detail.join(' ') : 'Could not remove the models') } else toast('Trained models removed'); load() }
  const cancel = async (id: string) => { const r = await fetch(`/api/jobs/${id}/cancel`, { method: 'POST' }); if (!r.ok) toast('This job already finished.'); load() }
  const runAll = () => { userPicked.current = false; return post(`/api/projects/${pid}/chain/run`, { until: 'select', params: budget ? { select: { budget: Number(budget) } } : {} }) }
  const stopAll = () => post(`/api/projects/${pid}/chain/cancel`)

  // left-button drag anywhere on the canvas pans it (also when it starts on a node); buttons, inputs and menus keep working
  const startPan = (e: React.PointerEvent) => {
    if (e.button !== 0 || (e.target as HTMLElement).closest('button, input, a, label, select, [role="menu"], .pl-zoom')) return
    e.preventDefault()
    const start = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y }
    moved.current = false
    userPicked.current = false
    pan.current = { ...start }
    const move = (m: PointerEvent) => {
      if (Math.abs(m.clientX - start.x) + Math.abs(m.clientY - start.y) > 4) moved.current = true
      setView((v) => ({ ...v, x: start.vx + m.clientX - start.x, y: start.vy + m.clientY - start.y }))
    }
    const up = () => {
      pan.current = null
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', up)
      window.removeEventListener('pointercancel', up)
      window.setTimeout(() => { moved.current = false }, 0)  // after the click that follows pointerup
    }
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', up)
    window.addEventListener('pointercancel', up)
  }

  if (!current || !pid) return <Loading />
  if (current.kind !== 'workspace') return <div className="callout info">This project has no pipeline to run.</div>
  if (!data) return <Loading />

  const todo = rows.filter((s) => ['ready', 'stale', 'failed', 'cancelled', 'interrupted'].includes(s.state) && s.key !== 'ingest' && !['labels', 'train', 'evaluate'].includes(s.key))
  const upTo = ['committee', 'score', 'embed', 'select']
  const incomplete = rows.filter((s) => upTo.includes(s.key) && s.state !== 'done')
  const doneCount = rows.filter((s) => s.state === 'done').length
  const planIdx = chain ? Math.min(chain.done.length + 1, chain.plan.length) : 0
  const curLabel = chain?.current ? rows.find((r) => r.key === chain.current)?.label : null
  const fmtLines = (ls: string[]) => ls
  const copyLog = () => { navigator.clipboard?.writeText(lines.join('\n')); toast('Log copied') }

  return (
    <div className="pl-page">
      <div className="pl-top">
        <div style={{ minWidth: 0 }}>
          <div className="pl-title">Run pipeline</div>
          <div className="small muted" style={{ display: 'flex', gap: 14, alignItems: 'center', flexWrap: 'wrap' }}>
            <span>{current.name} · {doneCount} of {rows.filter((r) => r.available).length} steps done · {data.busy ? 'a job is running' : 'idle'}</span>
        <div className="pl-legend" aria-hidden="true">
          {[['done', 'Done'], ['running', 'Running'], ['ready', 'Ready'], ['locked', 'Locked']].map(([k, l]) => <span key={k}><i className={`pl-dot ${k}`} />{l}</span>)}
        </div>
          </div>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginLeft: 'auto' }}>
          {chainBusy
            ? <><span className="small" style={{ whiteSpace: 'nowrap' }}>Step {planIdx} of {chain!.plan.length}{curLabel ? ` · ${curLabel}` : ''}</span><button type="button" className="btn sm" onClick={stopAll}><Square size={12} /> Stop</button></>
            : <button type="button" className="btn sm primary" disabled={incomplete.length === 0 || !todo.length || data.busy} onClick={runAll} title="Runs every step that is not up to date, in order, up to Select images"><Play size={13} /> Run all up to Select</button>}
        </div>
      </div>
      {chain && !chain.active && chain.reason && <div className={`pl-banner ${chain.reason === 'Stopped by you.' ? '' : 'bad'}`}>{chain.reason}</div>}
      {chain && !chain.active && !chain.reason && chain.done.length > 0 && <div className="pl-banner ok">Finished: {chain.done.length} step{chain.done.length === 1 ? '' : 's'} run.</div>}

      <div className="pl-mid">
      <div ref={wrap} className="pl-canvas" onPointerDown={startPan}>
        <div className="pl-world" style={{ width: layout.width, height: layout.height, transform: `translate(${view.x}px, ${view.y}px) scale(${view.k})` }}>
          <svg className="pl-edges" width={layout.width} height={layout.height} aria-hidden="true">
            {rows.flatMap((r) => r.needs.map((d) => {
              const a = layout.pos[d], b = layout.pos[r.key]
              // only the chain between neighbouring steps is drawn: a longer need (score for select) is implied by the chain
              if (!a || !b || (COL[r.key] ?? 0) - (COL[d] ?? 0) !== 1) return null
              const pa = placeOf(d), pb = placeOf(r.key)
              let path: string
              if (pa.row === pb.row) {
                const x1 = a.x + W, y1 = a.y + ANCHOR, x2 = b.x, y2 = b.y + ANCHOR, dx = Math.max(40, (x2 - x1) * 0.5)
                path = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`
              } else {  // row break: down from the last step, back along the gap, down into the first step of the next row
                const x1 = a.x + W / 2, y1 = a.y + (heights[d] ?? 300), x2 = b.x + W / 2, y2 = b.y, r0 = 18
                const ym = layout.rowY[pb.row] - GROW / 2
                path = `M ${x1} ${y1} L ${x1} ${ym - r0} Q ${x1} ${ym} ${x1 - r0} ${ym} L ${x2 + r0} ${ym} Q ${x2} ${ym} ${x2} ${ym + r0} L ${x2} ${y2}`
              }
              const src = rows.find((q) => q.key === d)!
              const st = r.state === 'running' || r.state === 'queued' ? r.state : src.state === 'done' ? 'done' : src.state
              const col = EDGE[st] ?? 'var(--dash)'
              const live = r.state === 'running'
              return <path key={`${d}-${r.key}`} d={path} fill="none" stroke={col} strokeWidth={live ? 3 : 2.5} strokeLinecap="round" className={live ? 'pl-flow' : undefined} strokeDasharray={live ? '8 7' : st === 'done' ? undefined : '2 7'} />
            }))}
          </svg>
          {rows.map((r) => (
            <div key={r.key} className="pl-slot" style={{ left: layout.pos[r.key]?.x ?? 0, top: layout.pos[r.key]?.y ?? 0, width: W }}>
              <Node row={r} selected={sel === r.key} now={now} chainBusy={chainBusy} measure={measure(r.key)}
                onSelect={() => { userPicked.current = true; setSel(r.key); setLogJob(null); setTab('log') }}
                onRun={(extra) => run(r.key, extra)} onCancel={() => r.job && cancel(r.job.id)} onOpenLabels={() => nav('/labeling')} onOpenCommittee={() => nav('/committee')}
                onLog={() => { userPicked.current = true; setSel(r.key); setLogJob(null); setTab('log'); setDock(true) }} />
            </div>
          ))}
        </div>
        <div className="pl-zoom" onPointerDown={(e) => e.stopPropagation()}>
          <button type="button" onClick={() => zoom(1 / 1.2)} aria-label="Zoom out"><Minus size={14} /></button>
          <span>{Math.round(view.k * 100)}%</span>
          <button type="button" onClick={() => zoom(1.2)} aria-label="Zoom in"><Plus size={14} /></button>
          <button type="button" onClick={() => { userPicked.current = false; focus(sel ?? undefined) }} className="txt" title="Centre the selected step">Focus</button>
          <button type="button" onClick={fit} className="txt" title="Show every step">Fit</button>
        </div>
      </div>
      {selRow && <Detail row={selRow} budget={budget} setBudget={setBudget} epochs={epochs} setEpochs={setEpochs} onReset={resetModels} onClose={() => { userPicked.current = true; setSel(null); setLogJob(null) }} />}
      </div>

      <section className={`pl-dock ${dock ? '' : 'min'}`} aria-label="Live log">
        <div className="pl-dock-head">
          <div className="seg" role="tablist" aria-label="Log view">
            <button type="button" role="tab" aria-pressed={tab === 'log'} onClick={() => { setTab('log'); setDock(true) }}>Log{selRow ? ` · ${selRow.label}` : ''}</button>
            <button type="button" role="tab" aria-pressed={tab === 'history'} onClick={() => { setTab('history'); setDock(true) }}>History</button>
          </div>
          {tab === 'log' && shownJob && <span className="small muted" style={{ display: 'flex', gap: 8, alignItems: 'center' }}><code style={{ fontSize: 11.5 }}>{shownJob}</code><span className={`pill ${TONE[shownState] ?? 'gray'}`}>{LABEL[shownState] ?? shownState}</span>{(shownState === 'running') && <span className="pl-live"><i />live</span>}</span>}
          {tab === 'log' && logState.msg && (shownState === 'running') && <span className="small pl-statusline">{logState.msg}</span>}
          <div style={{ marginLeft: 'auto', display: 'flex', gap: 8, alignItems: 'center' }}>
            {tab === 'log' && <label style={{ display: 'flex', gap: 7, alignItems: 'center', cursor: 'pointer', fontSize: 13, fontWeight: 500 }}><input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> Follow</label>}
            {tab === 'log' && <button type="button" className="btn sm" onClick={copyLog} disabled={!lines.length}><Copy size={13} /> Copy</button>}
            <button type="button" className="icon-btn" style={{ width: 30, height: 30 }} onClick={() => setDock(!dock)} aria-label={dock ? 'Collapse log' : 'Expand log'}>{dock ? <ChevronDown size={15} /> : <ChevronUp size={15} />}</button>
          </div>
        </div>
        {dock && tab === 'log' && (
          <div ref={logBox} className="pl-log" onScroll={(e) => { const t = e.currentTarget; if (t.scrollHeight - t.scrollTop - t.clientHeight > 40 && follow && shownState !== 'running') setFollow(false) }}>
            {!shownJob && <div className="muted">Pick a step to see its log. Steps that have never run have none.</div>}
            {shownJob && !lines.length && <div className="muted">{shownState === 'queued' ? 'Waiting for its turn…' : 'No output yet.'}</div>}
            {fmtLines(lines).map((l, i) => <div key={i} style={{ color: lineTone(l) }}>{l}</div>)}
          </div>
        )}
        {dock && tab === 'history' && (
          <div className="pl-log" style={{ padding: 0 }}>
            {data.history.length === 0 ? <div className="muted" style={{ padding: 12 }}>No jobs yet.</div> : (
              <table className="table small" style={{ margin: 0 }}>
                <thead><tr><th>Step</th><th>State</th><th>Started</th><th>Took</th><th>Note</th></tr></thead>
                <tbody>
                  {data.history.map((h) => (
                    <tr key={h.id} style={{ cursor: 'pointer' }} onClick={() => { userPicked.current = true; setSel(h.stage); setLogJob(h.id); setTab('log') }}>
                      <td>{rows.find((r) => r.key === h.stage)?.label ?? OLD_STEP[h.stage] ?? h.stage}</td>
                      <td><span className={`pill ${TONE[h.state] ?? 'gray'}`}>{LABEL[h.state] ?? h.state}</span></td>
                      <td>{clock(h.started_at ?? h.queued_at)}</td><td>{dur(secs(h.started_at, h.finished_at))}</td>
                      <td className="muted" style={{ maxWidth: 420, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{h.error ?? ''}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}
      </section>
    </div>
  )
}
