import { Link, useNavigate } from '../nav'
import { ArrowRight, Boxes, CircleAlert, CircleCheck, Cpu, Images, Info, Layers, LoaderCircle, Play, ShieldCheck, TriangleAlert } from 'lucide-react'
import { useApi, fmt } from '../api'
import { Bars, Card, Loading, PageHead, Tile } from '../components/ui'
import type { Tone } from '../components/ui'
import { useProjects } from '../projects'
import Setup, { PipelineProgress, usePipeline } from './Setup'

type Exp = { id: string; name: string; images: number; boxes: number; map: number | null; seeds: number; night: number; delta: number; badge: string; list?: string; trained?: boolean }
type Hist = { hist: number[]; max: number; cut_bin: number; cut: number; k?: number }
type Arm = { name: string; list: string; map: number; ap50: number; epochs: number | null }
type Next = { key: string; title: string; text: string; action: string; link: string }
type Data = {
  kind?: 'project'; budget?: number | null
  project: { pool_total: number; available: number; test_set: number; val_set: number; models: number; models_total?: number; gpu_hours: number; lists: number; best: { name: string; map: number } }
  experiments: Exp[]
  alerts: { level: 'warn' | 'info'; text: string; link: string; link_text: string }[]
  hist: Hist | null
  next?: Next; result?: { methods: (Arm & { delta: number; fair: boolean })[]; control: Arm; n_test: number; n_boxes: number } | null; epochs?: number; scored?: boolean; labelled?: boolean
}

export default function Overview() {
  const { state, current, hasData } = useProjects()
  // A folder project gets this overview as soon as its folder is imported; before that (draft, import running) it shows the import page.
  const imported = current?.kind === 'workspace' && (current.stage === 'scoring' || current.stage === 'ready' || current.stage === 'active')
  if (state && current && !hasData && !imported) return <Setup p={current} />
  return <Results />
}

function Results() {
  const { current } = useProjects()
  const mine = current?.kind === 'workspace'
  const pl = usePipeline(mine ? current.id : null)
  // Refetch when a pipeline step finishes, so the figures follow the run without a reload.
  const doneKey = pl ? pl.stages.map((s) => s.state).join() : ''
  const { data } = useApi<Data>(`/api/project${mine ? `?v=${encodeURIComponent(doneKey)}` : ''}`)
  const { state, isMock } = useProjects()
  if (!data || !state) return <Loading />
  return data.kind === 'project' ? <ProjectView data={data} name={current?.name ?? ''} pl={pl} /> : <DemoView data={data} isMock={isMock} />
}

function gpuText(h: number) {
  if (h >= 1) return <>{fmt(h, 1)} <span>hours</span></>
  const m = Math.max(1, Math.round(h * 60))
  return <>{m} <span>{m === 1 ? 'minute' : 'minutes'}</span></>
}

function Stat({ tone, icon, label, value, sub }: { tone: Tone; icon: React.ReactNode; label: string; value: React.ReactNode; sub?: React.ReactNode }) {
  return (
    <div className="stat"><Tile tone={tone}>{icon}</Tile>
      <div><div className="label">{label}</div><div className="value">{value}</div>{sub && <div className="small muted" style={{ marginTop: 2 }}>{sub}</div>}</div>
    </div>
  )
}

function Difficulty({ h, empty }: { h: Hist | null; empty: string }) {
  return (
    <Card style={{ flex: '1 1 440px' }} title="Difficulty distribution" action={h ? <Link to="/committee" className="small">View committee</Link> : undefined}>
      {!h ? <p className="note" style={{ margin: 0 }}>{empty}</p> : <>
        <Bars
          label="Bar chart: number of pool images by committee difficulty"
          values={h.hist}
          colors={h.hist.map((_, i) => (i >= h.cut_bin ? 'var(--c-orange)' : 'var(--c-neutral)'))}
          tips={h.hist.map((v, i) => `Difficulty ${fmt((i / 20) * h.max, 2)}–${fmt(((i + 1) / 20) * h.max, 2)} · ${fmt(v)} images`)}
        />
        <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 6 }} className="small muted"><span>0 · the three models agree</span><span>{fmt(h.max, 1)}+ · strong disagreement</span></div>
        <div className="legend" style={{ marginTop: 10 }}>
          <span><i className="sw" style={{ background: 'var(--c-orange)' }} />{fmt(h.k ?? 10000)} hardest images (difficulty ≥ {fmt(h.cut, 2)})</span>
          <span><i className="sw" style={{ background: 'var(--c-neutral)' }} />Rest</span>
        </div>
      </>}
    </Card>
  )
}

function Methods({ rows, title, note, link, demo }: { rows: Exp[]; title: string; note: string; link: string; demo: boolean }) {
  return (
    <Card style={{ flex: '1 1 440px' }} title={title} action={<Link to={link} className="small">View all</Link>}>
      <div className="scroll-x">
        <table className="table" style={{ minWidth: 460 }}>
          <thead><tr><th>Method</th><th className="r">Boxes</th><th className="r">Test mAP</th><th className="r">vs random</th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id}>
                <td><Link to={`/review?list=${r.list ?? `${r.id === 'rnd' ? 'rnd-s0' : r.id}_10000`}`} style={{ color: 'var(--text)', fontWeight: 600 }}>{r.name}</Link>
                  <span className="tag" style={{ display: 'table', marginTop: 4 }}>{r.badge} · {r.trained === false ? 'not trained' : `${r.seeds} seed${r.seeds === 1 ? '' : 's'}`}</span></td>
                <td className="r" style={{ whiteSpace: 'nowrap' }}>{fmt(r.boxes / 1000, 1)}k</td>
                <td className="r" style={{ fontWeight: 600 }}>{r.map == null ? '—' : fmt(r.map, 2)}</td>
                <td className="r" style={{ color: demo && r.delta >= 0.5 ? 'var(--green-ink)' : 'var(--muted)' }}>{r.id === 'rnd' || r.map == null ? '—' : `${r.delta >= 0 ? '+' : '−'}${fmt(Math.abs(r.delta), 2)}`}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="note" style={{ marginTop: 10 }}>{note}</div>
    </Card>
  )
}

function Attention({ alerts }: { alerts: Data['alerts'] }) {
  if (!alerts.length) return null
  return (
    <Card title="Needs attention">
      <div className="grid g3" style={{ gap: 16 }}>
        {alerts.map((a) => (
          <div key={a.text} style={{ display: 'flex', gap: 10, fontSize: 13.5 }}>
            {a.level === 'warn' ? <TriangleAlert size={17} color="var(--warn-icon)" style={{ flex: 'none', marginTop: 2 }} aria-label="Warning" /> : <Info size={17} color="var(--blue)" style={{ flex: 'none', marginTop: 2 }} aria-label="Tip" />}
            <span>{a.text} <Link to={a.link}>{a.link_text}</Link></span>
          </div>
        ))}
      </div>
    </Card>
  )
}

/** A folder project: what to do next, what exists so far, and the measured result once there is one. Every block says plainly when it is still empty. */
function ProjectView({ data, name, pl }: { data: Data; name: string; pl: ReturnType<typeof usePipeline> }) {
  const nav = useNavigate()
  const p = data.project
  const nx = data.next!
  const res = data.result
  const total = p.pool_total + p.val_set + p.test_set
  const done = pl ? pl.stages.filter((s) => s.state === 'done').length : 0
  const icon = nx.key === 'running' ? <LoaderCircle size={20} className="spin" /> : nx.key === 'done' ? <CircleCheck size={20} color="var(--green-ink)" /> : nx.key === 'failed' ? <CircleAlert size={20} color="var(--warn-icon)" /> : <ArrowRight size={20} />

  return (
    <>
      <PageHead title={name}
        desc={`${fmt(total)} images from your folder. ${pl ? `${done} of ${pl.stages.length} pipeline steps done. ` : ''}Every figure on this page comes from this project's own run.`}
        actions={<>
          <button type="button" className="btn" onClick={() => nav('/pipeline')}><Play size={16} /> Run pipeline</button>
          {p.lists > 0 && <button type="button" className="btn" onClick={() => nav('/review')}><Images size={16} /> Review a list</button>}
        </>}
      />

      <section className={`card next-step ${nx.key}`} aria-label="Next step" style={{ display: 'flex', gap: 14, alignItems: 'center', flexWrap: 'wrap' }}>
        <span style={{ flex: 'none', display: 'grid', placeItems: 'center' }}>{icon}</span>
        <div style={{ flex: '1 1 320px' }}>
          <div className="small muted" style={{ fontWeight: 600 }}>{nx.key === 'done' ? 'Status' : 'Next step'}</div>
          <div style={{ fontWeight: 650, fontSize: 16 }}>{nx.title}</div>
          <div className="small muted">{nx.text}</div>
        </div>
        <button type="button" className={`btn ${nx.key === 'running' ? '' : 'primary'}`} onClick={() => nav(nx.link)}>{nx.action} <ArrowRight size={15} /></button>
      </section>

      <section className="card stats" aria-label="Key figures">
        <Stat tone="green" icon={<Images size={18} />} label="Images" value={<>{fmt(total)} <span>in the folder</span></>} sub={`${fmt(p.pool_total)} pool · ${fmt(p.val_set)} validation · ${fmt(p.test_set)} test`} />
        <Stat tone="blue" icon={<Layers size={18} />} label="Selection" value={p.lists ? <>{fmt(data.budget ?? 0)} <span>images per list</span></> : <span>not yet</span>}
          sub={p.lists ? `${p.lists} locked lists` : data.scored ? 'pool scored, lists not built' : 'needs the committee scores'} />
        <Stat tone="orange" icon={<Boxes size={18} />} label="Models trained" value={p.models ? <>{p.models} <span>of {p.models_total ?? 2}</span></> : <span>none yet</span>}
          sub={p.models ? `${data.epochs} epoch${data.epochs === 1 ? '' : 's'} each · RF-DETR-M` : data.labelled ? 'labels imported, ready to train' : 'needs labels for a list'} />
        <Stat tone="pink" icon={<Cpu size={18} />} label="GPU time used" value={p.gpu_hours > 0 ? gpuText(p.gpu_hours) : <span>none yet</span>} sub="committee, embeddings and training" />
      </section>

      <div className="row">
        <Card style={{ flex: '1 1 440px' }} title="Result on the test images" action={res ? <Link to="/evaluate" className="small">Details</Link> : undefined}>
          {!res ? (
            <p className="note" style={{ margin: 0 }}>
              Not measured yet. The result compares the model trained on each method's list with the one trained on a random list of the same size, on the {fmt(p.test_set)} locked test images.
              {' '}{nx.key !== 'done' && nx.key !== 'running' && nx.key !== 'failed' ? `Still to do: ${nx.title.charAt(0).toLowerCase()}${nx.title.slice(1)}.` : ''}
            </p>
          ) : <>
            <table className="table">
              <thead><tr><th>Model trained on</th><th className="r">mAP</th><th className="r">vs random</th><th className="r">Epochs</th></tr></thead>
              <tbody>
                {[...res.methods, res.control].map((a, i) => {
                  const m = i < res.methods.length ? res.methods[i] : null
                  return (
                    <tr key={a.list}><td><strong>{a.name}</strong> {m ? (res.methods.length > 1 && i === 0 ? <span className="tag">highest</span> : null) : <span className="tag">control</span>}<div className="small muted"><code>{a.list}</code></div></td>
                      <td className="r" style={{ fontWeight: 600 }}>{fmt(a.map, 2)}</td>
                      <td className="r">{m ? <>{m.delta >= 0 ? '+' : '−'}{fmt(Math.abs(m.delta), 2)}{m.fair ? '' : ' *'}</> : '—'}</td><td className="r">{a.epochs ?? '—'}</td></tr>
                  )
                })}
              </tbody>
            </table>
            {res.methods.some((m) => !m.fair) && <div className="small muted" style={{ marginTop: 6 }}>* trained for a different number of epochs than the random model: not a fair comparison.</div>}
            <div className="note" style={{ marginTop: 8 }}>One training run per list on {fmt(res.n_test)} test images ({fmt(res.n_boxes)} boxes): a gap of a few points can come from training luck alone, so this does not show that choosing helped or hurt.</div>
          </>}
        </Card>
        <Difficulty h={data.hist} empty="Appears once the committee has scored the pool: each image gets a difficulty from how much the three detectors disagree." />
      </div>

      {data.experiments.length > 0 && (
        <Methods rows={data.experiments} demo={false} link="/select" title={`Selection methods at ${fmt(data.budget ?? 0)} images`}
          note={`Only the lists you trained have a test mAP (one run each, ${fmt(p.test_set)} test images). The others are locked and can be labeled and trained the same way.`} />
      )}

      {pl && <PipelineProgress pl={pl} />}
      <Attention alerts={data.alerts} />
    </>
  )
}

/** The BDD100K demo (and the simulated project): the experiment's figures, results and caveats. */
function DemoView({ data, isMock }: { data: Data; isMock: boolean }) {
  const nav = useNavigate()
  const p = data.project
  return (
    <>
      <PageHead
        title="Selection center"
        desc={isMock ? 'Simulated project: 70,000 unlabeled dashcam images, three selection rounds, M1 to M3. Numbers and images are placeholders, except the method comparison, which comes from the BDD100K experiments.' : 'BDD100K demo: 70,000 unlabeled dashcam images, scored by a committee of three detectors, with 13 ways of choosing which 10,000 to label. All figures are real experiment results.'}
        actions={<>
          <button type="button" className="btn primary" onClick={() => nav('/select')}><Layers size={16} /> Compare methods</button>
          <button type="button" className="btn" onClick={() => nav('/review')}><Images size={16} /> Review a list</button>
        </>}
      />
      <section className="card stats" aria-label="Key figures">
        <Stat tone="green" icon={<Images size={18} />} label="Pool images" value={<>{fmt(p.pool_total)} <span>unlabeled</span></>} />
        <Stat tone="blue" icon={<ShieldCheck size={18} />} label="Test set" value={<>{fmt(p.test_set)} <span>held out</span></>} />
        <Stat tone="pink" icon={<Cpu size={18} />} label="GPU time used" value={gpuText(p.gpu_hours)} />
        <Stat tone="orange" icon={<Boxes size={18} />} label="Models trained" value={<>{fmt(p.models)} <span>· {p.lists} locked lists</span></>} />
      </section>
      <div className="row">
        <Difficulty h={data.hist} empty="" />
        <Methods rows={data.experiments} demo link="/evaluate" title="Selection methods at 10,000 images"
          note="Methods ranked by test mAP. Gains under 0.5 are inside the pre-registered noise margin; exploratory methods are not confirmed." />
      </div>
      <Attention alerts={data.alerts} />
    </>
  )
}
