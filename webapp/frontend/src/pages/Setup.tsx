// Overview for a project that is not the demo one: where it is in the lifecycle and the one thing to do next.
import { useEffect, useState } from 'react'
import { useNavigate } from '../nav'
import { ArrowRight, Check, Eye, EyeOff, Info, Lock, TriangleAlert } from 'lucide-react'
import { fmt, getJSON } from '../api'
import { Card, PageHead } from '../components/ui'
import { toast } from '../components/Dropdown'
import { DOMAINS, STAGES, STAGE_ORDER, committeeSees, fmtDate, loadProjects, send, stageIndex } from '../projects'
import type { Project, Stage } from '../projects'

const DETAIL: Record<Stage, (p: Project) => string> = {
  draft: () => 'Upload a folder or connect a bucket. Nothing else can run until the project has images.',
  preparing: (p) => `Grouping near-duplicate frames, dropping broken files, holding out ${fmt(p.test_set)} test images and sending them to labelers.`,
  scoring: (p) => `Three COCO detectors score ${p.stats.available ? fmt(p.stats.available) : 'all'} images on the original and a flipped copy.`,
  ready: (p) => `The pool is scored. Round 1 takes ${fmt(p.round_budget)} ${p.first_round === 'random' ? 'random' : 'of the hardest'} images.`,
  active: (p) => `Round ${p.round} is running.`,
}
const ACTION: Record<Stage, string> = {
  draft: 'Import images', preparing: 'Simulate: finish preparing', scoring: 'Simulate: finish scoring', ready: 'Start round 1', active: 'Open selection',
}

export default function Setup({ p }: { p: Project }) {
  return p.kind === 'workspace' ? <FolderSetup p={p} /> : <SimSetup p={p} />
}

type Ingest = {
  state: 'none' | 'running' | 'done' | 'error'; done: number; total: number; message?: string
  summary?: { counts: { U: number; V: number; T: number; excluded: number }; found: number; near_duplicate_groups: number; needs_letterbox: number; dark_pct: number; images_per_s: number; duration_s: number; frame: number[]; split_sha256: Record<string, string> } | null
}

type PStage = { key: string; label: string; state: 'locked' | 'ready' | 'running' | 'queued' | 'done' | 'stale' | 'failed' | 'cancelled' | 'unavailable'; why?: string; can_run: boolean; facts: [string, string][]; job?: { progress?: { done: number; total: number; message?: string } } | null }
type PipeState = { stages: PStage[]; busy: boolean }

// One line per step of the pipeline, in the order of the Run pipeline page, with the page where its result is shown.
const STEP_PAGE: Record<string, string> = { ingest: '/pool', score: '/committee', select: '/select', labels: '/labeling', train: '/evaluate', evaluate: '/evaluate' }
const STATE_TEXT: Record<string, string> = { locked: 'Locked', ready: 'Ready', running: 'Running', queued: 'Queued', done: 'Done', stale: 'Out of date', failed: 'Failed', cancelled: 'Stopped', unavailable: 'Not available' }
const STATE_CLASS: Record<string, string> = { done: 'green', running: 'blue', queued: 'blue', ready: 'green', stale: 'orange', failed: 'orange', cancelled: 'orange', locked: 'gray', unavailable: 'gray' }

export function PipelineProgress({ pl }: { pl: PipeState }) {
  const nav = useNavigate()
  const done = pl.stages.filter((x) => x.state === 'done').length
  const live = pl.stages.find((x) => x.state === 'running' || x.state === 'queued')
  const next = live ?? pl.stages.find((x) => x.state === 'failed' || x.state === 'cancelled' || x.state === 'stale') ?? pl.stages.find((x) => x.state === 'ready')
  const allDone = done === pl.stages.length
  const rows: PStage[] = pl.stages
  const nextText = allDone ? 'Every step is done. The results are on the Train & evaluate page.'
    : live ? `${live.label} is ${live.state === 'queued' ? 'queued' : 'running'}${live.job?.progress?.total ? ` (${live.job.progress.done} of ${live.job.progress.total})` : ''}.`
    : next ? `Next: ${next.label}${next.state === 'ready' ? '' : ` (${STATE_TEXT[next.state].toLowerCase()})`}.`
    : 'Nothing is ready to run. Open Run pipeline to see what each step waits for.'
  return (
    <Card title="Pipeline progress" action={<span className="small muted">{done} of {pl.stages.length} steps done</span>}>
      <div className="bar-track" style={{ maxWidth: 360, marginBottom: 12 }} aria-label={`${done} of ${pl.stages.length} steps done`}><div className="bar-fill" style={{ width: `${Math.round(done / pl.stages.length * 100)}%`, background: allDone ? 'var(--c-green)' : 'var(--c-blue)' }} /></div>
      <dl className="kv">
        {rows.map((x) => (
          <div key={x.key}>
            <dt>{x.label}</dt>
            <dd style={{ display: 'flex', gap: 10, justifyContent: 'flex-end', alignItems: 'baseline', flexWrap: 'wrap' }}>
              <span className="small muted">{x.state === 'done' || x.state === 'stale' ? x.facts.slice(0, 2).map(([k, v]) => `${k}: ${v}`).join(' · ') : x.state === 'locked' ? x.why ?? '' : ''}</span>
              <span className={`pill ${STATE_CLASS[x.state]}`}>{STATE_TEXT[x.state]}</span>
            </dd>
          </div>
        ))}
      </dl>
      <p className="note" style={{ margin: '12px 0 0', display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
        <span><Info size={12} /> {nextText}</span>
        <button type="button" className="btn sm" onClick={() => nav('/pipeline')}>Open Run pipeline <ArrowRight size={13} /></button>
        {done > 1 && <button type="button" className="btn sm" onClick={() => nav(STEP_PAGE[[...pl.stages].reverse().find((x) => x.state === 'done' && STEP_PAGE[x.key])?.key ?? 'ingest'])}>Open latest result</button>}
      </p>
    </Card>
  )
}

/** The stages of a folder project, refreshed while a job runs. Pass null for a project without a pipeline. */
export function usePipeline(pid: string | null) {
  const [pl, setPl] = useState<PipeState | null>(null)
  const poll = () => { if (pid) getJSON<PipeState>(`/api/projects/${pid}/stages`).then(setPl).catch(() => undefined) }
  useEffect(() => {
    poll()
    const t = setInterval(poll, pl?.busy ? 2000 : 6000)
    return () => clearInterval(t)
  }, [pid, pl?.busy]) // eslint-disable-line react-hooks/exhaustive-deps
  return pl
}

/** A project on a real folder: shows the real import (no simulated buttons). */
function FolderSetup({ p }: { p: Project }) {
  const nav = useNavigate()
  const [st, setSt] = useState<Ingest | null>(null)
  const [busy, setBusy] = useState(false)
  const poll = () => getJSON<Ingest>(`/api/projects/${p.id}/ingest`).then(setSt).catch(() => undefined)
  useEffect(() => {
    poll()
    const t = setInterval(() => { if (!st || st.state === 'running') poll() }, 1000)
    return () => clearInterval(t)
  }, [p.id, st?.state]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (st?.state === 'done' && p.stage === 'preparing') loadProjects() }, [st?.state]) // eslint-disable-line react-hooks/exhaustive-deps
  const again = async () => {
    setBusy(true)
    try {
      const r = await fetch(`/api/projects/${p.id}/ingest`, { method: 'POST' })
      if (!r.ok) throw new Error('Cannot import again: ' + ((await r.json()).detail ?? r.status))
      setSt(await r.json()); await loadProjects()
    } catch (e) { toast((e as Error).message) } finally { setBusy(false) }
  }
  const pl = usePipeline(p.id)
  const run = st?.state === 'running'
  const pct = st && st.total ? Math.round((st.done / st.total) * 100) : 0
  const sum = st?.summary
  return (
    <>
      <PageHead eyebrow={`${DOMAINS[p.domain]} · created ${fmtDate(p.created)}`} title={p.name} desc={p.desc || 'Images are read from the folder below and never changed.'}
        actions={st?.state === 'done' && <button type="button" className="btn primary" onClick={() => nav('/pool')}>Open image pool <ArrowRight size={15} /></button>} />
      <Card title="Step 1: import the folder" action={<span className="small muted">{p.source.uri}</span>}>
        {run && <>
          <div className="small">{st?.message ?? 'Starting'}… {fmt(st?.done ?? 0)} of {st?.total ? fmt(st.total) : '…'} images</div>
          <div className="bar-track" style={{ marginTop: 8, maxWidth: 360 }} aria-label={`${pct}% done`}><div className="bar-fill" style={{ width: `${pct}%`, background: 'var(--c-blue)' }} /></div>
        </>}
        {st?.state === 'error' && (
          <div className="callout warn" style={{ display: 'flex', gap: 10, alignItems: 'center' }}><TriangleAlert size={16} style={{ flex: 'none' }} />
            <span style={{ flex: 1 }}>{st.message}</span>
            <button type="button" className="btn sm" disabled={busy} onClick={again}>Import again</button></div>
        )}
        {st?.state === 'done' && sum && (
          <>
            <dl className="kv">
              <div><dt>Found</dt><dd>{fmt(sum.found)} images in {Math.round(sum.duration_s * 10) / 10} s ({fmt(sum.images_per_s)} per second)</dd></div>
              <div><dt>Pool / validation / test</dt><dd>{fmt(sum.counts.U)} / {fmt(sum.counts.V)} / {fmt(sum.counts.T)}</dd></div>
              <div><dt>Left out</dt><dd>{fmt(sum.counts.excluded)} (broken or identical files)</dd></div>
              <div><dt>Near-duplicate groups</dt><dd>{fmt(sum.near_duplicate_groups)}, kept on the same side of every split</dd></div>
              <div><dt>Fitted to {sum.frame[0]}×{sum.frame[1]}</dt><dd>{fmt(sum.needs_letterbox)} images need padding; the originals are not changed</dd></div>
              <div><dt>Split fingerprint</dt><dd><code>{sum.split_sha256.T.slice(0, 12)}</code> (test list, SHA-256)</dd></div>
            </dl>
          </>
        )}
      </Card>
      {st?.state === 'done' && pl && <PipelineProgress pl={pl} />}
      <div className="row">
        <Card style={{ flex: '1 1 320px' }} title={`Classes · ${p.classes.length}`}>
          <div className="class-chips" style={{ marginTop: 0 }}>{p.classes.map((c) => <span key={c} className={`class-chip ${committeeSees(c) ? '' : 'unseen'}`}>{committeeSees(c) ? <Eye size={13} /> : <EyeOff size={13} />}{c}</span>)}</div>
        </Card>
      </div>
    </>
  )
}

function SimSetup({ p }: { p: Project }) {
  const nav = useNavigate()
  const idx = stageIndex(p.stage)
  const unseen = p.classes.filter((c) => !committeeSees(c))

  const act = async () => {
    if (p.stage === 'active') { nav('/select'); return }
    try {
      await send(`/api/projects/${p.id}/advance`, p.stage === 'draft' ? { images: 18_240 } : {})
      toast(p.stage === 'draft' ? '18,240 images imported (simulated)' : `${STAGES[STAGE_ORDER[idx + 1]].label}`)
    } catch (e) { toast((e as Error).message) }
  }

  return (
    <>
      <PageHead eyebrow={`${DOMAINS[p.domain]} · created ${fmtDate(p.created)}`} title={p.name} desc={p.desc || 'No description.'}
        actions={!p.archived && <button type="button" className="btn primary" onClick={act}>{ACTION[p.stage]} <ArrowRight size={15} /></button>} />

      {p.archived && <div className="callout warn" style={{ display: 'flex', gap: 10 }}><Lock size={16} style={{ flex: 'none', marginTop: 2 }} />This project is archived and read only. Restore it from the Projects page to continue.</div>}

      <Card title="Setup progress" action={<span className="small muted">Pages in the sidebar unlock as each stage finishes</span>}>
        <ol className="setup-track">
          {STAGE_ORDER.map((s, i) => {
            const state = i < idx || p.stage === 'active' ? 'done' : i === idx ? 'now' : 'todo'
            return (
              <li key={s} className={state}>
                <span className="st-n">{state === 'done' ? <Check size={14} /> : i + 1}</span>
                <div>
                  <strong>{STAGES[s].label}</strong>
                  <div className="small muted">{state === 'now' ? DETAIL[s](p) : STAGES[s].doing}</div>
                  {state === 'now' && (s === 'preparing' || s === 'scoring') && (
                    <div className="bar-track" style={{ marginTop: 8, maxWidth: 260 }} aria-label={`${p.progress}% done`}><div className="bar-fill" style={{ width: `${p.progress}%`, background: 'var(--c-blue)' }} /></div>
                  )}
                </div>
              </li>
            )
          })}
        </ol>
        {(p.stage === 'preparing' || p.stage === 'scoring') && (
          <p className="note" style={{ margin: '12px 0 0' }}>In the real app this step finishes on its own and you get a notification. The prototype has a button to skip ahead.</p>
        )}
      </Card>

      <div className="row">
        <Card style={{ flex: '1 1 320px' }} title="Images">
          <dl className="kv">
            <div><dt>Source</dt><dd>{p.source.kind === 's3' ? p.source.uri : p.source.kind === 'upload' ? 'Uploaded folder' : 'Not added yet'}</dd></div>
            <div><dt>In pool</dt><dd>{p.stats.pool_total ? fmt(p.stats.pool_total) : '—'}</dd></div>
            <div><dt>Selectable</dt><dd>{p.stats.available ? fmt(p.stats.available) : '—'}</dd></div>
            <div><dt>Test set</dt><dd>{fmt(p.test_set)} images · locked</dd></div>
          </dl>
        </Card>
        {p.kind === 'workspace' ? (
          <Card style={{ flex: '1 1 320px' }} title="Selection">
            <dl className="kv">
              <div><dt>Images per list</dt><dd>{p.select?.budget ? fmt(p.select.budget) : `${fmt(p.round_budget)} (planned)`}</dd></div>
              <div><dt>Lists</dt><dd>{p.select?.budget ? 'built' : 'not built yet'}</dd></div>
            </dl>
          </Card>
        ) : (
          <Card style={{ flex: '1 1 320px' }} title="Rounds">
            <dl className="kv">
              <div><dt>Images per round</dt><dd>{fmt(p.round_budget)}</dd></div>
              <div><dt>Round 1</dt><dd>{p.first_round === 'random' ? 'Random baseline' : 'Hard-first'}</dd></div>
              <div><dt>Night floor</dt><dd>{p.night_floor ? '≥ 30% per round' : 'Off'}</dd></div>
              <div><dt>Rounds done</dt><dd>{p.stage === 'active' ? p.round : 0}</dd></div>
            </dl>
          </Card>
        )}
        <Card style={{ flex: '1 1 320px' }} title={`Classes · ${p.classes.length}`}>
          <div className="class-chips" style={{ marginTop: 0 }}>
            {p.classes.map((c) => <span key={c} className={`class-chip ${committeeSees(c) ? '' : 'unseen'}`}>{committeeSees(c) ? <Eye size={13} /> : <EyeOff size={13} />}{c}</span>)}
          </div>
          {unseen.length > 0 && <p className="note" style={{ margin: '10px 0 0' }}><Info size={12} /> {unseen.length} not in COCO: the committee cannot score {unseen.length > 1 ? 'them' : 'it'} directly.</p>}
        </Card>
      </div>
    </>
  )
}
