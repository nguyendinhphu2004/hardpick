import { useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { Link } from '../nav'
import { useApi, fmt } from '../api'
import { Card, Loading, PageHead, Seg, Switch } from '../components/ui'
import { Select } from '../components/Dropdown'
import { useProjects } from '../projects'
import ProjectEvaluate from './ProjectEvaluate'

type M = { id: string; name: string; badge: string; map: number; seeds: number; ap50: number; delta: number | null; ci: [number, number] | null; exploratory: boolean }
type Data = {
  methods: M[]; selected: string; slices: [string, number, number][] | null; classes: [string, number, number][] | null
  curve: { budget: number; random: number; hard: number }[]; night_below: string[]; n_rnd_seeds: number
  test?: { delta: number; ci: [number, number]; p_holm: number | null; p: number; verdict: string | null; exploratory: boolean } | null
  no_train?: { map: number; rnd: number; delta: number; ci: [number, number]; p_holm: number | null; verdict: string } | null
  q6?: { budget: number; rows: { metric: string; hard: number; random: number; delta: number; ci: [number, number]; p: number }[] }[]
  h23?: { id: string; a: string; b: string; delta: number; ci: [number, number]; p_holm: number; verdict: string }[]
}
const VERDICT: Record<string, string> = { 'tốt hơn': 'Better than random', 'kém hơn': 'Worse than random', 'không phân biệt được': 'Not distinguishable' }
const ci = (c: [number, number]) => `[${sgn(c[0])}, ${sgn(c[1])}]`
const sgn = (d: number) => `${d >= 0 ? '+' : '−'}${fmt(Math.abs(d), 2)}`

function BddEvaluate() {
  const [sp] = useSearchParams()
  const [method, setMethod] = useState(sp.get('method') ?? 'obj-cmt')
  const [view, setView] = useState<'slice' | 'class'>('slice')
  const [hover, setHover] = useState<string | null>(null)
  const [noTrain, setNoTrain] = useState(false)
  const [budget, setBudget] = useState('2500')
  const { data } = useApi<Data>(`/api/evaluate?method=${method}`)
  if (!data) return <Loading />
  const sel = data.methods.find((m) => m.id === data.selected)!
  const rnd = data.methods.find((m) => m.id === 'rnd')!
  const nt = noTrain ? data.no_train : null
  const rows = view === 'slice' ? (data.slices && nt ? data.slices.map((r, i) => (i === 0 ? ['Whole test set (9 classes)', nt.rnd, nt.map] as [string, number, number] : r)) : data.slices) : data.classes
  const shown = nt ? { map: nt.map, delta: nt.delta, ci: nt.ci } : { map: sel.map, delta: sel.delta, ci: sel.ci }
  const verdict = nt ? nt.verdict : data.test?.verdict
  const q6 = data.q6?.find((b) => String(b.budget) === budget)
  const ranked = [...data.methods].sort((a, b) => b.map - a.map)

  return (
    <>
      <PageHead eyebrow="Step 6" title="Train & evaluate"
        desc="Each selection list trains the same model (RF-DETR-M from COCO weights, 20 epochs, identical settings) and is measured once on the same 7,943 held-out test images. Confidence intervals come from a paired bootstrap over test images." />

      <div className="grid g3">
        <section className="card">
          <div className="small muted">Random · 10,000 images · {data.n_rnd_seeds} seeds</div>
          <div className="num" style={{ fontSize: 30, marginTop: 4 }}>{fmt(rnd.map, 2)}</div>
          <div className="small muted">mAP@[.5:.95] · AP50 {fmt(rnd.ap50, 1)}</div>
        </section>
        <section className="card" style={{ borderColor: 'var(--black)' }}>
          <div className="small muted">{sel.name} · 10,000 images · {sel.seeds} seed{sel.seeds === 1 ? '' : 's'}</div>
          <div className="num" style={{ fontSize: 30, marginTop: 4 }}>{fmt(shown.map, 2)}
            {shown.delta !== null && <span style={{ fontSize: 15, color: shown.delta >= 0.5 ? 'var(--green-ink)' : 'var(--muted)', marginLeft: 8 }}>{sgn(shown.delta)}</span>}
          </div>
          <div className="small muted">{shown.ci ? `95% CI of the gain: ${ci(shown.ci)}` : `mAP@[.5:.95] · AP50 ${fmt(sel.ap50, 1)}`}{nt ? ' · 9 classes' : ''}</div>
          {verdict && <div className="small" style={{ marginTop: 4, fontWeight: 600 }}>{VERDICT[verdict] ?? verdict}{data.test?.exploratory ? ' · exploratory, not confirmed' : ''}</div>}
        </section>
        <section className="card">
          <div className="small muted">Reading the gain</div>
          <div style={{ marginTop: 6, fontSize: 13.5, lineHeight: 1.55 }}>Gains below <strong>0.5 mAP</strong> are within the noise margin fixed before the experiments. Random varies by about 0.15 mAP between seeds.</div>
        </section>
      </div>

      <div className="row">
        <Card style={{ flex: '3 1 560px' }} title={<div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}><Select srLabel="Method" value={method} onChange={(v) => setMethod(String(v))} options={ranked.filter((m) => m.id !== 'rnd').map((m) => ({ value: m.id, label: m.name, hint: fmt(m.map, 2) }))} /><span style={{ fontWeight: 600 }}>vs Random</span></div>}
          action={<div style={{ display: 'flex', gap: 14, alignItems: 'center' }}>
            {data.no_train && <label style={{ display: 'flex', gap: 8, alignItems: 'center', fontSize: 12.5 }} title="The train class has 13 boxes in the test set, so its AP is very noisy. This is a check added after seeing the results, not the pre-registered measure."><Switch label="Without the train class" checked={noTrain} onChange={() => setNoTrain(!noTrain)} /><span className="muted">Without train class</span></label>}
            <Seg label="View" value={view} onChange={setView} options={[['slice', 'By slice'], ['class', 'By class']]} />
          </div>}>
          {rows ? (
            <div className="scroll-x">
              <table className="table" style={{ minWidth: 520 }}>
                <thead><tr><th>{view === 'slice' ? 'Slice' : 'Class'}</th><th className="r">Random</th><th className="r">{sel.name}</th><th className="r">Gain</th><th style={{ width: '32%' }}>0 → +6 points</th></tr></thead>
                <tbody>
                  {rows.map(([name, a, b]) => {
                    const d = b - a
                    return (
                      <tr key={name} onMouseEnter={() => setHover(name)} onMouseLeave={() => setHover(null)} style={{ background: hover === name ? 'var(--soft)' : undefined }}>
                        <td>{name}</td><td className="r">{fmt(a, 1)}</td><td className="r" style={{ fontWeight: 600 }}>{fmt(b, 1)}</td>
                        <td className="r" style={{ fontWeight: 600, color: d >= 1 ? 'var(--green-ink)' : d >= 0 ? 'var(--muted)' : 'var(--orange-ink)' }}>{d >= 0 ? '+' : '−'}{fmt(Math.abs(d), 1)}</td>
                        <td><div className="bar-track" style={{ height: 8 }}><div className="bar-fill" style={{ width: `${(Math.min(Math.max(d, 0), 6) / 6) * 100}%`, background: d >= 1 ? 'var(--c-blue)' : 'var(--c-orange)' }} /></div></td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          ) : <div className="empty"><span className="muted">{view === 'slice' ? 'Slice results (night, rain, crowded, rare) are not computed for this method yet: its bootstrap analysis is pending.' : 'No per-class results for this method.'}</span></div>}
          <div className="legend" style={{ marginTop: 10 }}>
            <span><i className="sw" style={{ background: 'var(--c-blue)' }} />gain ≥ 1 point</span>
            <span><i className="sw" style={{ background: 'var(--c-orange)' }} />gain &lt; 1 point or negative</span>
            {view === 'class' && <span className="muted">Train has 13 boxes in the test set: its AP is unreliable.</span>}
          </div>
        </Card>

        <aside style={{ flex: '2 1 340px', minWidth: 0, display: 'flex', flexDirection: 'column', gap: 16 }}>
          <Card title="What the results say">
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12, fontSize: 13.5, lineHeight: 1.55 }}>
              {data.night_below.length > 0 && <div><strong>Night is the weak spot.</strong> {data.night_below.join(', ')} score below random on night images (Q5), and their lists hold far fewer night images than the pool. <Link to="/pool">Pool</Link></div>}
              <div><strong>Budget matters.</strong> At {fmt(data.curve[0]?.budget ?? 2500)} images, hard-then-diverse beat random by {fmt((data.curve[0]?.hard ?? 0) - (data.curve[0]?.random ?? 0), 2)} mAP; at 10,000 the gap is {fmt((data.curve[2]?.hard ?? 0) - (data.curve[2]?.random ?? 0), 2)}. <Link to="/select">Budget curve</Link></div>
              <div><strong>Riders and traffic signs</strong> are invisible to the committee, so they are only selected indirectly. <Link to="/committee">Class mapping</Link></div>
            </div>
          </Card>
          {data.h23 && data.h23.length > 0 && (
            <Card title="Pre-registered tests (10,000 images)">
              <table className="table" style={{ fontSize: 13 }}>
                <thead><tr><th>Test</th><th className="r">Gain [95% CI]</th><th>Verdict</th></tr></thead>
                <tbody>
                  {data.h23.map((h) => (
                    <tr key={h.id}><td>{h.id}: {h.a} vs {h.b}</td><td className="r">{sgn(h.delta)} {ci(h.ci)}</td><td>{VERDICT[h.verdict] ?? h.verdict}</td></tr>
                  ))}
                </tbody>
              </table>
              <div className="note" style={{ marginTop: 8 }}>A gain counts only if it is at least 0.5 mAP, its interval excludes 0, and it holds after multiple-test correction.</div>
            </Card>
          )}
          <Card title="All methods at 10,000 images">
            <table className="table" style={{ fontSize: 13 }}>
              <thead><tr><th>Method</th><th className="r">mAP</th><th className="r">vs random</th></tr></thead>
              <tbody>
                {ranked.map((m) => (
                  <tr key={m.id} style={{ fontWeight: m.id === data.selected ? 600 : 400 }}>
                    <td>{m.name}<span className="small muted"> · {m.seeds} seed{m.seeds === 1 ? '' : 's'}{m.exploratory ? ' · exploratory' : ''}</span></td>
                    <td className="r">{fmt(m.map, 2)}</td>
                    <td className="r" style={{ color: m.delta !== null && m.delta >= 0.5 ? 'var(--green-ink)' : 'var(--muted)' }}>{m.delta === null ? '—' : sgn(m.delta)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="note" style={{ marginTop: 8 }}>Real numbers on 7,943 test images. Exploratory methods were added after the main results were known and are not confirmed, even when the interval excludes 0.</div>
          </Card>
        </aside>
      </div>

      {data.q6 && data.q6.length > 0 && (
        <Card title="Hard-then-diverse vs random by budget" action={<Seg label="Budget" value={budget} onChange={setBudget} options={data.q6.map((b) => [String(b.budget), b.budget.toLocaleString('en-US')] as [string, string])} />}>
          {q6 && (
            <div className="scroll-x">
              <table className="table" style={{ minWidth: 520 }}>
                <thead><tr><th>Metric</th><th className="r">Random</th><th className="r">Hard then diverse</th><th className="r">Gain</th><th className="r">95% CI</th><th className="r">p</th></tr></thead>
                <tbody>
                  {q6.rows.map((r) => (
                    <tr key={r.metric} style={{ fontWeight: r.metric === 'mAP' ? 600 : 400 }}>
                      <td>{r.metric}</td><td className="r">{fmt(r.random, 2)}</td><td className="r">{fmt(r.hard, 2)}</td>
                      <td className="r" style={{ color: r.ci[0] > 0 ? 'var(--green-ink)' : 'var(--muted)' }}>{sgn(r.delta)}</td>
                      <td className="r">{ci(r.ci)}</td><td className="r">{fmt(r.p, 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="note" style={{ marginTop: 8 }}>One training run per cell, so intervals reflect test-image sampling only. At 2,500 images the hard list also holds about 1.4 times more boxes than the random one.</div>
        </Card>
      )}
    </>
  )
}

export default function Evaluate() {
  const { current } = useProjects()
  if (!current) return <Loading />  // which view depends on the project: do not ask the demo endpoint for a folder project
  return current.kind === 'workspace' ? <ProjectEvaluate /> : <BddEvaluate />
}
