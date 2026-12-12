import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { useSearchParams } from 'react-router-dom'
import {
  Archive, CircleAlert, CircleCheck, Cpu, Database, FileText, Folder, FolderTree, Gauge, HardDrive, Info, Layers, MemoryStick,
  MonitorCog, Package, RefreshCw, ShieldCheck, Split, Star, Tag, Zap, Boxes, Download, X,
} from 'lucide-react'
import { postJSON, useApi } from '../api'
import { Loading, Seg, Switch } from '../components/ui'
import { toast } from '../components/Dropdown'
import { loadProjects, send, useProjects } from '../projects'
import type { Project } from '../projects'

// ---------------------------------------------------------------------------------------------- data
type Gpu = { index: number; name: string; vram_gb: number | null; driver?: string; compute?: string }
type Machine = {
  light: {
    probed_at: number; os: { name: string; version: string; release: string; non_ascii_home: boolean }
    cpu: { model: string; cores: number }; ram_gb: number | null; ram_free_gb: number | null
    gpus: Gpu[]; gpu_note: string; disks: { path: string; free_gb: number; total_gb: number }[]; apple_silicon: boolean
  }
  deep?: { ok: boolean; error?: string; ran_at: number; torch?: string; torch_cuda?: string | null; cuda?: boolean; cuda_error?: string; mps?: boolean; picked?: string; tflops_fp32?: number; tflops_fp16?: number }
  decision: { device: string; how: string; train_allowed: boolean; train_why: string; reasons: string[]; warnings: string[] }
  settings: { device: string; allow_cpu_training: boolean }
  data_dir: string
  models: { id: string; name: string; role: string; size_mb: number; license: string; redistributable: string; present: boolean; path: string | null }[]
  app: { version: string; code: { git?: string; git_dirty?: boolean }; layout_version: number; project_schema: number; library: string; workspaces: string; demo: boolean }
}

const TABS = [['project', 'Project'], ['computer', 'Computer'], ['models', 'Model weights'], ['about', 'About']] as const
type TabKey = typeof TABS[number][0]

const ago = (t: number) => {
  const s = Math.max(0, Date.now() / 1000 - t)
  return s < 90 ? 'just now' : s < 5400 ? `${Math.round(s / 60)} minutes ago` : s < 129600 ? `${Math.round(s / 3600)} hours ago` : `${Math.round(s / 86400)} days ago`
}
const devName = (d: string) => (d.startsWith('cuda') ? 'NVIDIA GPU' : d === 'mps' ? 'Apple GPU' : 'Processor (CPU)')

// ---------------------------------------------------------------------------------------------- layout pieces
/** One settings block: what it is on the left, its fields in a card on the right. */
/** A switch with its name and an optional hint beside it; the whole row toggles it. */
function SwitchRow({ checked, onChange, title, hint }: { checked: boolean; onChange: () => void; title: string; hint?: string }) {
  return (
    <label className="switch-row" style={{ alignItems: 'center', cursor: 'pointer' }}>
      <Switch checked={checked} onChange={onChange} label={title} />
      <span><strong style={{ fontWeight: 500 }}>{title}</strong>{hint && <span className="small muted" style={{ display: 'block', marginTop: 2 }}>{hint}</span>}</span>
    </label>
  )
}

function Section({ icon, title, desc, children }: { icon: ReactNode; title: string; desc: ReactNode; children: ReactNode }) {
  return (
    <section className="set-row">
      <div className="set-side">
        <h2>{icon}{title}</h2>
        <p>{desc}</p>
      </div>
      <div className="set-card">{children}</div>
    </section>
  )
}

/** A labelled value. With `children` it is an editable control; otherwise a read-only box with an icon. */
function Field({ label, hint, icon, value, children }: { label: ReactNode; hint?: ReactNode; icon?: ReactNode; value?: ReactNode; children?: ReactNode }) {
  return (
    <div className="set-field">
      <span className="set-label">{label}</span>
      {hint && <span className="set-hint">{hint}</span>}
      {children ?? <div className="set-value">{icon}<span>{value}</span></div>}
    </div>
  )
}

// ---------------------------------------------------------------------------------------------- page
export default function Settings() {
  const [params, setParams] = useSearchParams()
  const tab = (TABS.find(([k]) => k === params.get('tab'))?.[0] ?? 'project') as TabKey
  const m = useApi<Machine>('/api/machine')
  const { current } = useProjects()
  return (
    <>
      <header className="set-head">
        <h1>Settings</h1>
        <nav className="set-tabs" role="tablist" aria-label="Settings sections">
          {TABS.map(([k, label]) => (
            <button key={k} type="button" role="tab" aria-selected={tab === k} className={tab === k ? 'on' : ''}
              onClick={() => setParams(k === 'project' ? {} : { tab: k }, { replace: true })}>{label}</button>
          ))}
        </nav>
      </header>
      {tab === 'project' && (current ? <ProjectTab p={current} /> : <Loading />)}
      {tab !== 'project' && (!m.data ? <Loading /> : tab === 'computer' ? <ComputerTab m={m.data} set={m.setData} /> : tab === 'models' ? <ModelsTab m={m.data} /> : <AboutTab m={m.data} />)}
    </>
  )
}

// ---------------------------------------------------------------------------------------------- project
function ProjectTab({ p }: { p: Project }) {
  const [name, setName] = useState(p.name)
  const [desc, setDesc] = useState(p.desc)
  const [saving, setSaving] = useState(false)
  useEffect(() => { setName(p.name); setDesc(p.desc) }, [p.id, p.name, p.desc])
  const folder = p.kind === 'workspace'
  const dirty = name.trim() !== p.name || desc.trim() !== p.desc
  const save = async () => {
    setSaving(true)
    try { await send(`/api/projects/${p.id}/update`, { name, desc }); toast('Project saved') } catch (e) { toast((e as Error).message) } finally { setSaving(false) }
  }
  const flag = async (k: 'favourite' | 'archived') => {
    try { await send(`/api/projects/${p.id}/update`, { [k]: !p[k] }) } catch (e) { toast((e as Error).message) }
  }
  const ing = (p as Project & { ingest?: { test_frac: number; val_frac: number; seed: number }; workspace?: string }).ingest
  const ws = (p as Project & { workspace?: string }).workspace
  return (
    <>
      <Section icon={<FileText size={15} />} title="Project details" desc="The name and description shown in the project list and the top bar.">
        <Field label="Project name">
          <input className="field" value={name} onChange={(e) => setName(e.target.value)} maxLength={60} aria-label="Project name" />
        </Field>
        <Field label={<>Description <span className="muted">(optional)</span></>}>
          <textarea className="field" rows={3} value={desc} onChange={(e) => setDesc(e.target.value)} maxLength={120} aria-label="Description" />
        </Field>
        <div style={{ display: 'flex', gap: 8 }}>
          <button type="button" className="btn primary" disabled={!dirty || !name.trim() || saving} onClick={save}>{saving ? 'Saving…' : 'Save changes'}</button>
          {dirty && <button type="button" className="btn" onClick={() => { setName(p.name); setDesc(p.desc) }}>Discard</button>}
        </div>
      </Section>

      <Section icon={<Folder size={15} />} title="Image source" desc={folder ? 'Where the images come from. HardPick reads them in place and never changes or copies them.' : 'This project has no image folder of its own.'}>
        <Field label="Source" icon={<Folder size={15} />} value={p.source.uri || (p.kind === 'bdd' ? 'BDD100K (research copy on this computer)' : 'None (sample project)')} />
        {folder && <Field label="Subfolders" icon={<FolderTree size={15} />} value={p.source.recursive === false ? 'Top folder only' : 'Included'} />}
        <Field label="Images found" icon={<Layers size={15} />} value={p.stats.pool_total ? `${p.stats.pool_total.toLocaleString('en-US')} (${p.stats.available.toLocaleString('en-US')} in the pool)` : 'Not imported yet'} />
        {folder && ws && <Field label="Project folder" hint="Its settings, scores, lists and models. Copy this folder to move the project to another computer." icon={<HardDrive size={15} />} value={ws} />}
      </Section>

      <Section icon={<Tag size={15} />} title="Classes" desc="The object classes the labels use. They are fixed once the pool is scored, so every list and model uses the same classes.">
        <div className="set-chips">{p.classes.map((c) => <span key={c} className="tag">{c}</span>)}</div>
      </Section>

      <Section icon={<Split size={15} />} title="Data splits" desc="Images held out before anything is selected: the test images measure the models, the validation images pick their best epoch. Locked after import.">
        {folder && ing ? (
          <>
            <Field label="Test share" icon={<Split size={15} />} value={`${Math.round(ing.test_frac * 100)}% · ${p.test_set ? `${p.test_set.toLocaleString('en-US')} images` : 'after import'}`} />
            <Field label="Validation share" icon={<Split size={15} />} value={`${Math.round(ing.val_frac * 100)}% · ${p.val_set ? `${p.val_set.toLocaleString('en-US')} images` : 'after import'}`} />
            <Field label="Random seed" icon={<Split size={15} />} value={String(ing.seed)} />
          </>
        ) : <Field label="Test set" icon={<Split size={15} />} value={`${p.test_set.toLocaleString('en-US')} images`} />}
      </Section>

      <Section icon={<Star size={15} />} title="Organisation" desc="How the project appears in the project list.">
        <SwitchRow checked={p.favourite} onChange={() => flag('favourite')} title="Favourite" hint="Shown first in the project list." />
        <SwitchRow checked={p.archived} onChange={() => flag('archived')} title="Archived" hint="Read only, and hidden from the main list." />
      </Section>
    </>
  )
}

// ---------------------------------------------------------------------------------------------- computer
function ComputerTab({ m, set }: { m: Machine; set: (d: Machine) => void }) {
  const [busy, setBusy] = useState<'' | 'probe' | 'refresh'>('')
  const { light: hw, deep, decision: dec, settings: st } = m
  const gpu = hw.gpus[0]
  const act = async (kind: 'probe' | 'refresh') => {
    setBusy(kind)
    try {
      set(kind === 'probe' ? await postJSON<Machine>('/api/machine/probe') : await (await fetch('/api/machine?refresh=true')).json())
    } catch (e) { toast((e as Error).message) } finally { setBusy('') }
  }
  const save = async (patch: Partial<Machine['settings']>) => {
    try { set(await postJSON<Machine>('/api/machine/settings', patch)); loadProjects() } catch (e) { toast((e as Error).message) }
  }
  const choices: [string, string][] = [['auto', 'Automatic'], ...(gpu ? [['cuda:0', 'NVIDIA GPU'] as [string, string]] : []), ...(hw.apple_silicon ? [['mps', 'Apple GPU'] as [string, string]] : []), ['cpu', 'Processor']]
  return (
    <>
      <p className="set-note"><Info size={14} /> These settings belong to this computer, not to a project. A project copied to another computer uses that computer's settings.</p>

      <Section icon={<Zap size={15} />} title="Device for jobs" desc="What the committee, embeddings and training run on. The choice applies to the next job; a running job keeps its device.">
        <Field label="Jobs run on" icon={dec.device === 'cpu' ? <Cpu size={15} /> : <Zap size={15} />} value={<><strong>{devName(dec.device)}</strong> · {dec.how}</>} />
        <Field label="Device">
          <Seg label="Device for jobs" value={st.device} options={choices} onChange={(v) => save({ device: v })} />
        </Field>
        <Field label="Training" icon={dec.train_allowed ? <CircleCheck size={15} color="var(--green)" /> : <CircleAlert size={15} color="var(--warn-icon)" />}
          value={dec.train_allowed ? 'Allowed on this computer' : dec.train_why} />
        {dec.device === 'cpu' && (
          <SwitchRow checked={st.allow_cpu_training} onChange={() => save({ allow_cpu_training: !st.allow_cpu_training })}
            title="Allow training on the processor" hint="Very slow: hours, even for a small list." />
        )}
        {[...dec.reasons, ...dec.warnings].map((r) => <span key={r} className="set-hint">• {r}</span>)}
      </Section>

      <RuntimesSection />

      <Section icon={<MonitorCog size={15} />} title="Graphics card" desc="Found with nvidia-smi, without loading PyTorch.">
        {hw.gpus.length ? hw.gpus.map((g) => (
          <Field key={g.index} label={g.name} icon={<MonitorCog size={15} />} value={`${g.vram_gb ?? '?'} GB video memory · driver ${g.driver} · compute ${g.compute}`} />
        )) : <Field label="GPU" icon={<MonitorCog size={15} />} value={hw.apple_silicon ? 'Apple Silicon: the GPU is part of the chip' : `No NVIDIA GPU found. ${hw.gpu_note}`} />}
      </Section>

      <Section icon={<MemoryStick size={15} />} title="Processor and memory" desc="Large folders need more memory while they are imported and scored.">
        <Field label="Processor" icon={<Cpu size={15} />} value={`${hw.cpu.model} · ${hw.cpu.cores} threads`} />
        <Field label="Memory" icon={<MemoryStick size={15} />} value={`${hw.ram_gb ?? '?'} GB${hw.ram_free_gb != null ? ` · ${hw.ram_free_gb} GB free now` : ''}`} />
        <Field label="System" icon={<MonitorCog size={15} />} value={`${hw.os.name} ${hw.os.release} (${hw.os.version})`} />
      </Section>

      <Section icon={<HardDrive size={15} />} title="Disk space" desc="Free space where projects and HardPick's own data are kept.">
        {hw.disks.map((d) => <Field key={d.path} label={d.path} icon={<HardDrive size={15} />} value={`${d.free_gb} GB free of ${d.total_gb} GB`} />)}
        <div><button type="button" className="btn" onClick={() => act('refresh')} disabled={!!busy}><RefreshCw size={15} className={busy === 'refresh' ? 'spin' : ''} /> Look again</button>
          <span className="set-hint" style={{ marginLeft: 10 }}>Last looked {ago(hw.probed_at)}</span></div>
      </Section>

      <Section icon={<Gauge size={15} />} title="PyTorch check" desc="Runs a small calculation on the device in the environment the models use: shows whether driver and PyTorch really work together, and how fast the device is. 5 to 20 seconds.">
        {deep && (deep.ok ? (
          <>
            <Field label="PyTorch" icon={<Package size={15} />} value={`${deep.torch}${deep.torch_cuda ? ` · CUDA ${deep.torch_cuda}` : ' · no CUDA'}`} />
            <Field label="NVIDIA GPU usable" icon={deep.cuda ? <CircleCheck size={15} color="var(--green)" /> : <CircleAlert size={15} color="var(--warn-icon)" />} value={deep.cuda ? 'Yes' : `No${deep.cuda_error ? `: ${deep.cuda_error}` : ''}`} />
            <Field label={`Speed on ${deep.picked}`} icon={<Gauge size={15} />} value={`${deep.tflops_fp32} TFLOPS (fp32)${deep.tflops_fp16 ? ` · ${deep.tflops_fp16} TFLOPS (fp16)` : ''}`} />
          </>
        ) : <div className="callout warn">The check failed: {deep.error}</div>)}
        <div><button type="button" className="btn primary" onClick={() => act('probe')} disabled={!!busy}>
          {busy === 'probe' ? <><RefreshCw size={15} className="spin" /> Checking…</> : deep ? 'Check again' : 'Check with PyTorch'}
        </button>{deep && <span className="set-hint" style={{ marginLeft: 10 }}>Last run {ago(deep.ran_at)}</span>}</div>
      </Section>
    </>
  )
}

// ---------------------------------------------------------------------------------------------- runtimes
type RtJob = { id: string; state: string; progress: { done: number; total: number; message: string }; error?: string; error_code?: string }
type Runtime = { id: string; kind: 'core' | 'ml'; label: string; accelerator: string | null; size_gb: number | null; state: 'not_installed' | 'partial' | 'verified' | 'outdated'
  path: string; lock: string; lock_ready: boolean; info: { python?: string; torch?: string; installed_at?: string } | null; job: RtJob | null }
type Runtimes = { root: string; uv: string | null; preferred_ml: string; runtimes: Runtime[]; roles: Record<string, string> }
const RT_STATE: Record<Runtime['state'], [string, string]> = { not_installed: ['Not installed', 'gray'], partial: ['Not finished', 'orange'], verified: ['Ready', 'green'], outdated: ['Update available', 'blue'] }
const ROLE: Record<string, string> = { core: 'Scoring and selection', webapp: 'This app', torchvision: 'Faster R-CNN, DINOv2', yolox: 'YOLOX-m', dfine: 'D-FINE-M', rfdetr: 'RF-DETR training' }

/** The Python runtimes jobs run in: one for the app and CPU steps, one with PyTorch for this computer. */
function RuntimesSection() {
  const r = useApi<Runtimes>('/api/runtimes')
  const busy = r.data?.runtimes.some((x) => x.job && ['queued', 'running'].includes(x.job.state))
  useEffect(() => { if (!busy) return; const t = setInterval(r.reload, 1500); return () => clearInterval(t) }, [busy, r.reload])
  const act = async (url: string) => { try { r.setData(await postJSON<Runtimes>(url)) } catch (e) { toast((e as Error).message) } }
  if (!r.data) return <Section icon={<Boxes size={15} />} title="Runtimes" desc=""><Loading /></Section>
  const d = r.data
  const shown = d.runtimes.filter((x) => x.kind === 'core' || x.id === d.preferred_ml || x.state !== 'not_installed')
  return (
    <Section icon={<Boxes size={15} />} title="Runtimes" desc={<>The Python environments jobs run in. They are installed once, from a list of exact package versions checked by hash, into {d.root}. Until a runtime is ready, jobs keep using the development environments.</>}>
      {shown.map((x) => {
        const j = x.job, running = !!j && ['queued', 'running'].includes(j.state)
        const pct = j?.progress.total ? Math.round((100 * j.progress.done) / j.progress.total) : 0
        const [label, tone] = RT_STATE[x.state]
        return (
          <div key={x.id} className="set-field">
            <span className="set-label" style={{ display: 'flex', gap: 8, alignItems: 'center' }}>{x.label} <span className="muted">· {x.id}{x.size_gb ? ` · about ${x.size_gb} GB` : ''}</span>
              <span className={`pill ${tone}`} style={{ marginLeft: 'auto' }}>{running ? (j!.state === 'queued' ? 'Queued' : `Installing · ${pct}%`) : label}</span></span>
            <div className="set-value" style={{ flexDirection: 'column', alignItems: 'stretch', gap: 8 }}>
              {x.info?.python && <span>Python {x.info.python}{x.info.torch ? ` · PyTorch ${x.info.torch}` : ''} · {x.path}</span>}
              {running && <>
                <div className="bar-track"><div className="bar-fill" style={{ width: `${pct}%`, background: 'var(--blue)' }} /></div>
                <span className="set-hint">{j!.progress.message || 'Starting'}</span>
              </>}
              {!running && j && j.state !== 'done' && <span style={{ color: 'var(--red)' }}>The last install {j.state === 'cancelled' ? 'was stopped' : 'failed'}{j.error ? `: ${j.error}` : ''}. Installing again continues where it stopped.</span>}
              {!x.lock_ready && <span className="set-hint">Its package list ({x.lock}) has not been made yet, so it cannot be installed from here.</span>}
              <div style={{ display: 'flex', gap: 8 }}>
                {running
                  ? <button type="button" className="btn" onClick={() => act(`/api/runtimes/jobs/${j!.id}/cancel`)}><X size={15} /> Stop</button>
                  : x.state !== 'verified' && <button type="button" className="btn primary" disabled={!x.lock_ready || !d.uv || !!busy} onClick={() => act(`/api/runtimes/${x.id}/install`)}>
                      <Download size={15} /> {x.state === 'outdated' ? 'Update' : x.state === 'partial' ? 'Continue install' : 'Install'}</button>}
              </div>
            </div>
          </div>
        )
      })}
      <Field label="Used by each step" hint="Each step uses its runtime once it is ready; until then, the development environment of the same name." icon={<Boxes size={15} />}
        value={Object.entries(d.roles).map(([k, v]) => `${ROLE[k] ?? k}: ${v}`).join(' · ')} />
      {!d.uv && <div className="callout warn">uv was not found, so runtimes cannot be installed here.</div>}
    </Section>
  )
}

// ---------------------------------------------------------------------------------------------- models
function ModelsTab({ m }: { m: Machine }) {
  const groups: [string, string, string][] = [['committee', 'Committee', 'The three detectors that score every image. Pretrained on COCO; no labels of yours are used.'],
    ['embeddings', 'Embeddings', 'Turns images and objects into vectors, to keep the chosen images varied.'],
    ['downstream', 'Training', 'The model trained on the list you label and on its random control.']]
  return (
    <>
      <p className="set-note"><ShieldCheck size={14} /> Every file comes from its official source and is used only when its SHA-256 matches the catalog. A missing file is downloaded the first time a step needs it.</p>
      {groups.map(([role, title, desc]) => (
        <Section key={role} icon={<Package size={15} />} title={title} desc={desc}>
          {m.models.filter((x) => x.role === role).map((x) => (
            <Field key={x.id} label={<>{x.name} <span className="muted">· {x.size_mb} MB</span></>}
              hint={<>{x.license}{x.redistributable === 'no' && <span className="tag" style={{ marginLeft: 6 }}>terms to check</span>}</>}
              icon={x.present ? <CircleCheck size={15} color="var(--green)" /> : <CircleAlert size={15} color="var(--muted)" />}
              value={x.present ? <span title={x.path ?? ''}>Verified · {x.path}</span> : 'Not downloaded yet'} />
          ))}
        </Section>
      ))}
    </>
  )
}

// ---------------------------------------------------------------------------------------------- about
function AboutTab({ m }: { m: Machine }) {
  const a = m.app
  return (
    <>
      <Section icon={<Info size={15} />} title="Version" desc="Recorded in every step's manifest, so a result can be traced to the code that made it.">
        <Field label="HardPick" icon={<Info size={15} />} value={a.version} />
        <Field label="Code" icon={<FileText size={15} />} value={a.code.git ? `${a.code.git}${a.code.git_dirty ? ' (with uncommitted changes)' : ''}` : 'unknown'} />
        <Field label="Data layout" hint="A project folder made by a newer HardPick opens read only." icon={<Layers size={15} />} value={`project folder version ${a.layout_version} · project file version ${a.project_schema}`} />
      </Section>
      <Section icon={<Database size={15} />} title="Where things are kept" desc="Projects keep their own data in their folders. The library is only the list of known projects.">
        <Field label="Project library" icon={<Database size={15} />} value={a.library} />
        <Field label="Default folder for new projects" icon={<Folder size={15} />} value={a.workspaces} />
        <Field label="This computer's data" hint="Hardware profile, device choice, model weights." icon={<HardDrive size={15} />} value={m.data_dir} />
      </Section>
      <Section icon={<Archive size={15} />} title="Demo projects" desc="The BDD100K demo and the simulated project. A build for other people can leave them out (HARDPICK_DEMO=0).">
        <Field label="Demo projects" icon={<Archive size={15} />} value={a.demo ? 'Shown' : 'Left out'} />
      </Section>
    </>
  )
}
