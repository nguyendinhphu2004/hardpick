import { useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useNavigate } from '../nav'
import { ArrowRight } from 'lucide-react'
import { postJSON, useApi, fmt } from '../api'
import { Card, Loading, PageHead, Seg, Thumb } from '../components/ui'
import { Select } from '../components/Dropdown'

type Img = { id: string; score: number; objects: number; tags: string[]; night: boolean; rare: boolean; boxes: number[][]; rows: [string, string, string, string, number][]; reason: string; removed: boolean }
type Data = { project?: boolean;
  mock?: boolean; images: Img[]; list: string; name: string; removed: number; total: number; matching: number; page: number; pages: number; sha: string; lists: string[]
  class_boxes: { name: string; boxes: number; ratio: number }[]; coverage: { covered: number; total: number; after: number } | null
}
type F = 'all' | 'night' | 'day' | 'rare' | 'out'
const LIST_NAME: Record<string, string> = {
  'obj-cmt': 'Object-concept coverage', 'div-cmt': 'Scene coverage, then hard', 'div-cmt-s': 'Scene coverage, SigLIP 2', 'div-cmt-h': 'Hierarchical scene coverage', 'cmt-n': 'Disagreement per object',
  'cmt-div': 'Hard, then diverse', cmt: 'Committee disagreement', cnt: 'Most objects', ent: "One model's uncertainty", div: 'Diversity only', 'div-e': 'Diversity, e-means', 'rnd-isobox': 'Random, same box count',
  'rnd-s0': 'Random (seed 0)', 'rnd-s1': 'Random (seed 1)', 'rnd-s2': 'Random (seed 2)',
}

export default function Review() {
  const [sp, setSp] = useSearchParams()
  const list = sp.get('list') ?? 'obj-cmt_10000'
  const filter = (sp.get('filter') ?? 'all') as F
  const page = Number(sp.get('page') ?? 1)
  const [selId, setSelId] = useState<string | null>(null)
  const { data, reload } = useApi<Data>(`/api/review?list=${list}&filter=${filter}&page=${page}`)
  const nav = useNavigate()
  if (!data) return <Loading />
  const set = (k: string, v: string) => { const n = new URLSearchParams(sp); n.set(k, v); if (k !== 'page') n.set('page', '1'); setSp(n); setSelId(null) }
  const sel = data.images.find((i) => i.id === selId) ?? data.images[0] ?? null
  const toggle = (id: string) => postJSON(`/api/review/${id}/toggle`).then(reload)
  const from = (data.page - 1) * 12 + 1

  return (
    <>
      <PageHead eyebrow={`Step 4 · ${data.name}`} title={`Review the ${fmt(data.total)} selected images`}
        desc={<>Sorted by committee difficulty. List <code>{data.list}</code>, SHA-256 <code>{data.sha}…</code>. Keeping <strong style={{ color: 'var(--text)' }}>{fmt(data.total - data.removed)}</strong> · removed <strong style={{ color: 'var(--text)' }}>{fmt(data.removed)}</strong>. {data.project ? 'Removals are saved with the project and do not change the locked list.' : 'Removals are kept in this session only and do not change the locked list.'}</>}
        actions={<button type="button" className="btn primary" onClick={() => nav('/labeling')}>Export the list <ArrowRight size={16} /></button>} />

      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
        <Seg<F> label="Filter images" value={filter} onChange={(v) => set('filter', v)} options={[['all', 'All'], ['night', 'Night'], ['day', 'Day'], ['rare', 'Motorcycle / bicycle'], ['out', 'Removed']]} />
        <span style={{ marginLeft: 'auto', display: 'flex', gap: 8, alignItems: 'center' }} className="small muted">List
          <Select srLabel="Selection list" value={data.list} onChange={(v) => set('list', String(v))}
            options={data.lists.map((l) => ({ value: l, label: LIST_NAME[l.replace(/_\d+$/, '')] ?? l }))} />
        </span>
      </div>

      <div className="row">
        <section style={{ flex: '3 1 560px', minWidth: 0 }} aria-label="Selected images">
          {data.images.length === 0 && <div className="empty"><span className="muted">No images match the filter.</span></div>}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))', gap: 12 }}>
            {data.images.map((m) => (
              <article key={m.id} className="card" style={{ padding: 0, overflow: 'hidden', opacity: m.removed ? 0.5 : 1, border: m.id === sel?.id ? '1.5px solid var(--black)' : undefined }}>
                <button type="button" onClick={() => setSelId(m.id)} aria-label={`See why ${m.id} was selected`} style={{ display: 'block', width: '100%', padding: 0, border: 'none', background: 'none', cursor: 'pointer', position: 'relative' }}>
                  <Thumb night={m.night} boxes={[]} src={data.mock ? undefined : `/api/image/${m.id}?w=360`} alt={`Dashcam image ${m.id}`} />
                  <span className="pill" style={{ position: 'absolute', top: 8, left: 8, background: 'var(--card)', color: 'var(--orange-ink)', fontWeight: 600 }}>Difficulty {fmt(m.score, 2)}</span>
                </button>
                <div style={{ padding: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }} className="small"><strong>{m.id}</strong><span className="muted">{m.objects} objects</span></div>
                  <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>{m.tags.map((t) => <span key={t} className="pill gray" style={{ fontSize: 11 }}>{t}</span>)}</div>
                  <button type="button" className="btn" style={{ height: 32, fontSize: 13 }} aria-pressed={m.removed} onClick={() => toggle(m.id)}>{m.removed ? 'Undo' : 'Remove from list'}</button>
                </div>
              </article>
            ))}
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 12 }} className="small muted">
            <span>Showing {data.matching ? `${fmt(from)}–${fmt(from + data.images.length - 1)}` : 0} of {fmt(data.matching)}</span>
            <span className="actions">
              <button type="button" className="btn" disabled={data.page <= 1} style={{ height: 32 }} onClick={() => set('page', String(data.page - 1))}>Previous</button>
              <button type="button" className="btn" disabled={data.page >= data.pages} style={{ height: 32 }} onClick={() => set('page', String(data.page + 1))}>Next</button>
            </span>
          </div>
        </section>

        <aside style={{ flex: '2 1 360px', minWidth: 0, display: 'flex', flexDirection: 'column', gap: 16 }}>
          {sel ? (
            <Card title={`${sel.id} · why it was selected`}>
              <Thumb night={sel.night} boxes={sel.boxes} numbered radius={8} src={data.mock ? undefined : `/api/image/${sel.id}?w=720`} alt={`Dashcam image ${sel.id} with the most disputed objects`} />
              <div className="note" style={{ marginTop: 6 }}>The {sel.rows.length} most disputed of {sel.objects} committee objects.</div>
              <div className="scroll-x" style={{ marginTop: 8 }}>
                <table className="table" style={{ minWidth: 360, fontSize: 12.5 }}>
                  <thead><tr><th>#</th><th>Predicted class</th><th>FRCNN</th><th>YOLOX</th><th>D-FINE</th><th className="r">Disagreement</th></tr></thead>
                  <tbody>
                    {sel.rows.map(([cls, a, b, c, u], i) => (
                      <tr key={i}><td style={{ fontWeight: 600 }}>{i + 1}</td><td>{cls}</td><td>{a}</td><td>{b}</td><td>{c}</td>
                        <td className="r" style={{ fontWeight: 600, color: u >= 0.4 ? 'var(--orange-ink)' : 'var(--text-2)' }}>{fmt(u, 2)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="callout warn" style={{ marginTop: 10 }}>{sel.reason}</div>
              <div className="note" style={{ marginTop: 8 }}>Cells show the raw confidence of the best box at IoU ≥ 0.5 (and its class when it differs); — means the model has no box there.</div>
              <div className="legend" style={{ marginTop: 8 }}>
                <span><i className="sw" style={{ border: '2px solid #60A5FA' }} />disagreement &lt; 0.4</span>
                <span><i className="sw" style={{ border: '2px dashed #FB923C' }} />disagreement ≥ 0.4</span>
              </div>
            </Card>
          ) : (
            <Card title="Selected images">
              <div className="note">Click an image to see why it was selected.</div>
            </Card>
          )}
          {data.coverage && (
            <Card title="Concept coverage">
              <div className="num" style={{ fontSize: 26 }}>{data.coverage.covered} / {data.coverage.total}</div>
              <div className="small muted">every concept has at least 1 image · fully covered after the first {data.coverage.after} images</div>
            </Card>
          )}
          <Card title="Boxes by class" action={<span className="small muted">vs 10,000 random images</span>}>
            <table className="table" style={{ fontSize: 13 }}>
              <thead><tr><th>Class</th><th className="r">Ground-truth boxes</th><th className="r">Ratio</th></tr></thead>
              <tbody>
                {data.class_boxes.map((c) => (
                  <tr key={c.name}><td>{c.name}</td><td className="r">{fmt(c.boxes)}</td>
                    <td className="r" style={{ fontWeight: c.ratio >= 3 ? 600 : 400, color: c.ratio >= 3 ? 'var(--orange-ink)' : undefined }}>×{fmt(c.ratio, 1)}</td></tr>
                ))}
              </tbody>
            </table>
          </Card>
        </aside>
      </div>
    </>
  )
}
