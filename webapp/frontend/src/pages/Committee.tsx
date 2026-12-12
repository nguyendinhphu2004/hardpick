import { useNavigate } from '../nav'
import { ArrowRight } from 'lucide-react'
import { useApi, fmt } from '../api'
import { Bars, Card, Loading, PageHead } from '../components/ui'
import { useProjects } from '../projects'

type Model = { id: string; name: string; kind: string; time: string; boxes: number }
type Data = {
  models: Model[]
  class_map: { ours: string; coco: string | null; ok: boolean; note: string | null }[]
  hist: { hist: number[]; max: number; cut_bin: number; cut: number }
  params: { iou: number; topk: number; pmax: number; floor: number; pool: number }
  views?: number; hard_n?: number
}
const DOT = ['var(--c-blue)', 'var(--c-orange)', 'var(--c-teal)']

export default function Committee() {
  const { data } = useApi<Data>('/api/committee')
  const nav = useNavigate()
  const { current } = useProjects()
  if (!data) return <Loading />
  const mine = data.views === 1
  // A folder project has no lists until its Select step has run: send the user to the pipeline instead of a locked page.
  const toPipeline = mine && current?.kind === 'workspace' && current.stage !== 'active'
  const h = data.hist

  return (
    <>
      <PageHead eyebrow="Step 2" title="Model committee"
        desc={<>Three detectors pretrained on COCO, with no labels of yours needed. Each model predicts every image {data.views === 1 ? 'once' : 'twice (original and horizontally flipped)'}. Images the three models disagree on are hard, and worth labeling.</>}
        actions={<button type="button" className="btn primary" onClick={() => nav(toPipeline ? '/pipeline' : '/select')}>{toPipeline ? 'Next: select images' : 'Next: selection'} <ArrowRight size={16} /></button>} />

      <div className="grid g3">
        {data.models.map((m, i) => (
          <section key={m.id} className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}><span className="dot" style={{ background: DOT[i], width: 10, height: 10 }} /><strong style={{ fontSize: 15 }}>{m.name}</strong></div>
            <div className="small muted">{m.kind}</div>
            <div className="grid g2" style={{ paddingTop: 10, borderTop: '1px solid var(--line-soft)' }}>
              <div><div className="small muted">GPU time on the pool</div><div className="num">{m.time}</div></div>
              <div><div className="small muted">Boxes / image (calibrated)</div><div className="num">{fmt(m.boxes, 1)}</div></div>
            </div>
            <span className="state small"><span className="dot" />Ran {fmt(data.params.pool)} images{data.views === 1 ? '' : ' × 2 (original + flip)'}</span>
          </section>
        ))}
      </div>

      <div className="row">
        <Card style={{ flex: '1 1 440px' }} title={mine ? "COCO class → your class" : "COCO class → BDD100K class"} action={<span className="small muted">The committee only sees COCO classes</span>}>
          <div className="scroll-x">
            <table className="table" style={{ minWidth: 420 }}>
              <thead><tr><th>{mine ? 'Your class' : 'BDD100K class'}</th><th>COCO class</th><th>Status</th></tr></thead>
              <tbody>
                {data.class_map.map((c) => (
                  <tr key={c.ours}>
                    <td style={{ fontWeight: 500 }}>{c.ours}</td>
                    <td>{c.coco ? <code style={{ fontSize: 12.5 }}>{c.coco}</code> : <span className="muted">none</span>}</td>
                    <td>{c.ok ? <span className="pill green">Mapped</span> : <span className="pill orange">{c.coco ? 'Partly seen' : 'Committee blind'}</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note" style={{ margin: '10px 0 0' }}>Rider has no COCO class and traffic sign only maps to "stop sign", so the difficulty score uses the 8 fully mapped classes. Riders are selected indirectly, together with motorcycles and bicycles.</p>
        </Card>

        <Card style={{ flex: '1 1 440px' }} title="How difficulty is scored">
          <ol style={{ margin: 0, paddingLeft: 20, display: 'flex', flexDirection: 'column', gap: 6, lineHeight: 1.55 }}>
            <li><strong>Calibrate confidence</strong> without labels: bring the 3 models to the same expected number of boxes per image (count matching).</li>
            <li><strong>Group boxes</strong> from the 3 models that overlap (IoU ≥ {fmt(data.params.iou, 2)}) into one object.</li>
            <li><strong>Object disagreement</strong> = class disagreement (JSD of the 3 class distributions) + 0.5 × localization spread × top confidence.</li>
            <li><strong>Image difficulty</strong> = mean of the {data.params.topk} most disputed objects (padded with 0 if fewer).</li>
          </ol>
          <div className="grid g2" style={{ marginTop: 14, paddingTop: 14, borderTop: '1px solid var(--line-soft)' }}>
            <div><div className="small muted">Box grouping threshold (IoU)</div><div className="num">{fmt(data.params.iou, 2)}</div></div>
            <div><div className="small muted">Objects used for image score</div><div className="num">{data.params.topk}</div></div>
            <div><div className="small muted">An object counts when</div><div className="num" style={{ fontSize: 14 }}>≥ 1 model at {fmt(data.params.pmax, 1)}</div></div>
            <div><div className="small muted">Score floor</div><div className="num">{fmt(data.params.floor, 2)}</div></div>
          </div>
          <p className="note" style={{ margin: '10px 0 0' }}>{mine ? 'These are the settings fixed before the BDD100K experiments (pre-registration), used unchanged here. Changing them means re-scoring the pool, which this app does not offer.' : 'These settings were fixed before the experiments (pre-registration). Changing them means re-scoring the pool, which is not offered in this demo.'}</p>
        </Card>
      </div>

      <Card title={`Difficulty across ${fmt(data.params.pool)} images`} action={<div className="legend"><span><i className="sw" style={{ background: 'var(--c-orange)' }} />{fmt(data.hard_n ?? 10000)} hardest images</span><span><i className="sw" style={{ background: 'var(--c-neutral)' }} />Rest</span></div>}>
        <Bars label="Bar chart: number of images by difficulty range" values={h.hist} colors={h.hist.map((_, i) => (i >= h.cut_bin ? 'var(--c-orange)' : 'var(--c-neutral)'))}
          tips={h.hist.map((v, i) => `Difficulty ${fmt((i / 20) * h.max, 2)}–${fmt(((i + 1) / 20) * h.max, 2)} · ${fmt(v)} images`)} />
        <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 6 }} className="small muted"><span>0 · the three models agree</span><span>{fmt(h.max / 2, 1)}</span><span>{fmt(h.max, 1)}+ · strong disagreement</span></div>
        <div className="note" style={{ marginTop: 6 }}>Real scores of {data.views === 1 ? 'your pool' : 'the BDD100K pool'}. The hardest {fmt(data.hard_n ?? 10000)} images start at difficulty {fmt(h.cut, 2)}.</div>
      </Card>
    </>
  )
}
