import { useEffect, useState } from 'react'
import { useNavigate } from '../nav'
import { ArrowRight, Eye, Lock } from 'lucide-react'
import { postJSON, useApi, fmt } from '../api'
import { Card, Loading, PageHead } from '../components/ui'

type Method = { id: string; name: string; badge: string; tone: string; map: number | null; seeds: number; desc: string; gt: number; night: number; list: string; params: string[] }
type Data = { project?: boolean; budget?: number; methods: Method[]; budgets: number[]; budget_curve: { budget: number; random: number; hard: number }[]; pool: { available: number; gt: number; night: number }
  change?: { can: boolean; why: string; min: number; max: number } }
type Fc = { available: boolean; boxes: number; gt: number; night: number; list: string; sha: string; map: number | null; seeds: number; cost: number | null; rare: { name: string; ratio: number }[] }

const BLUE = 'var(--c-blue)', ORANGE = 'var(--c-orange)'

function BudgetCurve({ rows }: { rows: Data['budget_curve'] }) {
  const [hover, setHover] = useState<string | null>(null)
  const lo = 22, hi = 29.5, H = 120
  const y = (v: number) => ((v - lo) / (hi - lo)) * H
  return (
    <div>
      <div role="img" aria-label={rows.map((r) => `${fmt(r.budget)} images: random ${fmt(r.random, 2)}, hard then diverse ${fmt(r.hard, 2)}`).join('; ')}
        style={{ display: 'grid', gridTemplateColumns: `repeat(${rows.length}, minmax(0, 1fr))`, gap: 20, position: 'relative' }}>
        {rows.map((r) => {
          const d = r.hard - r.random
          return (
            <div key={r.budget}>
              <div style={{ display: 'flex', alignItems: 'flex-end', gap: 2, height: H, borderBottom: '1px solid var(--axis)', position: 'relative' }}>
                {([['random', r.random, BLUE, 'Random'], ['hard', r.hard, ORANGE, 'Hard, then diverse']] as const).map(([k, v, c, name]) => {
                  const id = `${r.budget}-${k}`
                  return (
                    <div key={k} onMouseEnter={() => setHover(id)} onMouseLeave={() => setHover(null)} style={{ flex: 1, height: '100%', display: 'flex', alignItems: 'flex-end', position: 'relative' }}>
                      <div style={{ width: '100%', height: y(v), background: c, borderRadius: '4px 4px 0 0', opacity: hover && hover !== id ? 0.7 : 1, filter: hover === id ? 'brightness(0.92) saturate(1.15)' : undefined }} />
                      <span style={{ position: 'absolute', left: 0, right: 0, bottom: y(v) + 3, textAlign: 'center', fontSize: 11.5, fontWeight: 600, color: 'var(--text-2)', fontVariantNumeric: 'tabular-nums' }}>{fmt(v, 2)}</span>
                      {hover === id && <div className="chart-tip" style={{ left: '50%', top: H - y(v) - 18 }}>{name} · {fmt(v, 2)}</div>}
                    </div>
                  )
                })}
              </div>
              <div style={{ marginTop: 6, fontSize: 13 }}><strong>{fmt(r.budget)} images</strong> · <span style={{ fontWeight: 600, color: d >= 0 ? 'var(--green-ink)' : 'var(--orange-ink)' }}>{d >= 0 ? '+' : '−'}{fmt(Math.abs(d), 2)}</span></div>
            </div>
          )
        })}
      </div>
      <div className="legend" style={{ marginTop: 8 }}><span><i className="sw" style={{ background: BLUE }} />Random</span><span><i className="sw" style={{ background: ORANGE }} />Hard, then diverse</span><span className="muted">mAP axis starts at 22</span></div>
    </div>
  )
}

/** A folder project has exactly one list size at a time (selecting again replaces every list), so it is shown as a fact, not as a choice,
 *  together with whether it can still be changed and where. */
function ProjectBudget({ budget, pool, change, onChange }: { budget: number; pool: number; change?: Data['change']; onChange: () => void }) {
  const share = pool ? Math.round((budget / pool) * 100) : 0
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 10, flexWrap: 'wrap' }}>
        <span style={{ fontSize: 26, fontWeight: 700, letterSpacing: '-0.01em' }}>{fmt(budget)}</span>
        <span>images per list</span>
        <span className="small muted">· {share}% of the {fmt(pool)}-image pool</span>
      </div>
      <div className="small muted">Every method below picked this many images, and the random control lists have the same size, so the lists compare fairly.</div>
      {change && (change.can ? (
        <div className="inset" style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
          <span className="small" style={{ flex: '1 1 260px' }}>To use another size ({fmt(change.min)} to {fmt(change.max)} images), select again on the Run pipeline page. Every list is rebuilt at the new size.</span>
          <button type="button" className="btn sm" onClick={onChange}>Change on Run pipeline <ArrowRight size={14} /></button>
        </div>
      ) : (
        <div className="inset small" style={{ display: 'flex', gap: 8, alignItems: 'flex-start' }}><Lock size={14} style={{ flex: 'none', marginTop: 2 }} /><span>{change.why || 'The size can no longer be changed.'}</span></div>
      ))}
    </div>
  )
}

export default function Select() {
  const [budget, setBudget] = useState(10000)
  const { data } = useApi<Data>(`/api/methods?budget=${budget}`)
  const [method, setMethod] = useState('obj-cmt')
  const [price, setPrice] = useState(0)
  const [fc, setFc] = useState<Fc | null>(null)
  const nav = useNavigate()

  useEffect(() => {
    if (data?.project && data.budget && data.budget !== budget) setBudget(data.budget)
  }, [data, budget])
  useEffect(() => {
    if (data && !data.methods.some((m) => m.id === method)) setMethod(data.methods[0]?.id ?? 'rnd')
  }, [data, method])
  useEffect(() => {
    postJSON<Fc>('/api/selection/forecast', { method, budget, price }).then(setFc)
  }, [method, budget, price])

  if (!data) return <Loading />
  const cur = data.methods.find((m) => m.id === method) ?? data.methods[0]
  const prj = !!data.project

  return (
    <>
      <PageHead eyebrow="Step 3" title="Selection methods"
        desc={<>Selects from the <strong style={{ color: 'var(--text)' }}>{fmt(data.pool.available)} pool images</strong> (the validation and test sets are held out). {prj ? 'Every list is locked with a SHA-256 hash, so the labelers get exactly the list you reviewed.' : 'Every list was locked with a SHA-256 hash before any model was trained, so the comparison is reproducible.'}</>} />

      <div className="row">
        <div style={{ flex: '3 1 560px', minWidth: 0, display: 'flex', flexDirection: 'column', gap: 16 }}>
          <Card title="1. Labeling budget">
            {prj ? <ProjectBudget budget={data.budget ?? budget} pool={data.pool.available} change={data.change} onChange={() => nav('/pipeline')} /> : <>
            <div className="seg" role="group" aria-label="Budget">
              {data.budgets.map((b) => <button key={b} type="button" aria-pressed={b === budget} onClick={() => setBudget(b)}>{fmt(b)} images</button>)}
            </div>
            <div style={{ marginTop: 18, paddingTop: 14, borderTop: '1px solid var(--line-soft)' }}>
              <div style={{ fontWeight: 600 }}>How much does hard-first selection help at each budget?</div>
              <div className="note" style={{ marginBottom: 12 }}>BDD100K, test-set mAP, one training run per point (seed 0)</div>
              <BudgetCurve rows={data.budget_curve} />
            </div>
            </>}
          </Card>

          <Card title="2. Selection method" action={prj ? undefined : <span className="small muted">mAP: BDD100K, {fmt(budget)} images, RF-DETR-M, 7,943 test images</span>}>
            {prj && <p className="small muted" style={{ margin: '0 0 12px' }}>Every method below has already built its list. Click one to see its numbers and its images; the list you label is chosen on the Labeling page.</p>}
            <div className="grid g2">
              {data.methods.map((m) => (
                <button key={m.id} type="button" className="method" aria-pressed={m.id === method} onClick={() => setMethod(m.id)}>
                  <span style={{ display: 'flex', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                    <strong style={{ fontSize: 14.5 }}>{m.name}</strong>
                    <span className={`pill ${m.tone}`}>{m.badge}</span>
                  </span>
                  <span className="small muted" style={{ lineHeight: 1.5 }}>{m.desc}</span>
                  {prj ? <span className="small" style={{ fontWeight: 500, marginTop: 2 }}>{fmt(m.gt, 1)} objects / image · {fmt(m.night, 1)}% dark</span> : <span className="small" style={{ fontWeight: 500, marginTop: 2 }}>
                    {m.map ? <>Test mAP {fmt(m.map, 2)} · {m.seeds} seed{m.seeds === 1 ? '' : 's'}</> : 'Not trained'}
                  </span>}
                </button>
              ))}
            </div>
            <div className="note" style={{ marginTop: 10 }}>{prj ? 'Methods that need a trained model to be judged (all of them, here) are compared on the Evaluate page once a model is trained on each list.' : 'Only methods whose lists were computed at this budget are shown. Differences under 0.5 mAP are within the pre-registered noise margin (δ).'}</div>
            <details className="adv" style={{ marginTop: 12 }}>
              <summary>How it works · {cur.name}</summary>
              <ul style={{ margin: '8px 0 0', paddingLeft: 18, lineHeight: 1.7, fontSize: 13, color: 'var(--text-2)' }}>{cur.params.map((p) => <li key={p}>{p}</li>)}</ul>
            </details>
          </Card>

          <Card title="3. Constraints (fixed in these experiments)">
            <label className="check"><input type="checkbox" checked disabled /> At most 1 image per near-duplicate group (perceptual hash distance ≤ 4)</label>
            <label className="check"><input type="checkbox" checked disabled /> Selection never reads ground-truth labels of the pool</label>
          </Card>
        </div>

        <aside className="card" style={{ flex: '2 1 340px', display: 'flex', flexDirection: 'column', gap: 16, position: 'sticky', top: 10 }} aria-label="Locked list">
          <div>
            <h2 style={{ fontSize: 15, fontWeight: 600 }}>Locked list</h2>
            <div className="small muted">{cur.name} · {fmt(budget)} images</div>
          </div>
          {fc && !fc.available && <div className="callout warn">This method was not run at {fmt(budget)} images. Pick another budget or method.</div>}
          {fc && fc.available && <>
            <div className="grid g2">
              <div><div className="small muted">{prj ? 'Objects the models agree on' : 'Ground-truth boxes'}</div><div className="num" style={{ fontSize: 22 }}>{fmt(fc.boxes)}</div></div>
              <div><div className="small muted">{prj ? 'Objects / image' : 'Boxes / image'}</div><div className="num" style={{ fontSize: 22 }}>{fmt(fc.gt, 1)}</div><div className="small muted">pool: {fmt(data.pool.gt, 1)}</div></div>
              <div><div className="small muted">{prj ? 'Dark images' : 'Night images'}</div><div className="num" style={{ fontSize: 22 }}>{fmt(fc.night, 1)}%</div><div className="small muted">pool: {fmt(data.pool.night, 1)}%</div></div>
              <div><div className="small muted">Labeling cost</div><div className="num" style={{ fontSize: 22 }}>{fc.cost ? `${fmt(fc.cost / 1e6, 1)}M` : '—'}</div>{fc.cost ? <div className="small muted">VND</div> : null}</div>
            </div>
            <label className="field-label">Labeling price per {prj ? 'object' : 'box'} (VND)
              <input className="field" type="number" min={0} placeholder="[PRICE]" onChange={(e) => setPrice(Number(e.target.value) || 0)} />
            </label>
            <div>
              <div style={{ fontWeight: 600, marginBottom: 8 }}>{prj ? 'Objects' : 'Boxes'} vs a random list of the same size</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
                {fc.rare.map((r) => (
                  <div key={r.name}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13 }}><span>{r.name}</span><strong>×{fmt(r.ratio, 1)}</strong></div>
                    <div className="bar-track" style={{ marginTop: 4 }}><div className="bar-fill" style={{ width: `${Math.min(r.ratio / 4.5, 1) * 100}%`, background: ORANGE }} /></div>
                  </div>
                ))}
              </div>
            </div>
            <div className="small muted">SHA-256 <code>{fc.sha}…</code> · list <code>{fc.list}</code></div>
          </>}
          <p className="note" style={{ margin: 0 }}>Hard images tend to be crowded and cost more to label, so a fair comparison counts boxes as well as images. {prj ? 'Your folder has no labels yet, so counts here are objects the three models agree on (a lower bound of what labelers will draw).' : 'Box counts here are the BDD100K ground truth of the selected images.'}</p>
          <button type="button" className="btn primary block" style={{ height: 42 }} disabled={!fc?.available} onClick={() => fc && nav(`/review?list=${fc.list}`)}><Eye size={15} /> View the selected images</button>
        </aside>
      </div>
    </>
  )
}
