import { useState } from 'react'
import { Link } from '../nav'
import { ArrowRight } from 'lucide-react'
import { useApi, fmt } from '../api'
import { Bars, Card, Loading, PageHead } from '../components/ui'

type Cls = { id: string; k: number; name: string; n: number; objects: number }
type Hard = { image_id: string; x1: number; y1: number; x2: number; y2: number; u: number; n_present: number; night: boolean }
type Data = { mock?: boolean; project?: boolean; budget?: number; classes: Cls[]; class: Cls; total: number; cover: number; h_min: number; hardest: Hard[]; u_hist: number[]; u_mean: number; seen_by_all: number; seen_by_one: number }

export default function Concepts() {
  const [cls, setCls] = useState('bicycle')
  const { data } = useApi<Data>(`/api/concepts?cls=${cls}`)
  if (!data) return <Loading />
  const c = data.class

  return (
    <>
      <PageHead eyebrow="Step 3 · used by the “Object-concept coverage” method" title="Object concepts"
        desc={`A concept is a group of similar-looking objects, clustered automatically within each class from the ${data.project ? fmt(data.classes.reduce((a, k) => a + k.objects, 0)) : '1.27 million'} objects the committee found. No labels needed. The method makes sure every concept appears in the selected list, and favours concepts the committee disagrees on.`}
        actions={<Link to="/review" className="btn primary">Next: review <ArrowRight size={16} /></Link>} />

      <div className="seg" role="tablist" aria-label="Class" style={{ alignSelf: 'flex-start' }}>
        {data.classes.map((k) => (
          <button key={k.id} type="button" role="tab" aria-selected={k.id === cls} onClick={() => setCls(k.id)}>
            {k.name} <span className="muted small">{k.n}</span>
          </button>
        ))}
      </div>

      <div className="row">
        <section style={{ flex: '3 1 560px', minWidth: 0 }} aria-label="Hardest objects">
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 10 }} className="small muted">
            <span>{c.name}: the 12 objects the committee disagrees on most (one per image)</span><span>Disagreement u, 0 → 1</span>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(150px, 1fr))', gap: 12 }}>
            {data.hardest.map((h) => (
              <figure key={`${h.image_id}-${h.x1}`} className="card" style={{ margin: 0, padding: 8, display: 'flex', flexDirection: 'column', gap: 6 }}>
                {data.mock ? <div role="img" aria-label="Placeholder crop" style={{ width: '100%', aspectRatio: '1', borderRadius: 6, background: h.night ? '#1B2430' : '#7A8B9B' }} /> : <img src={`/api/crop/${h.image_id}?x1=${h.x1}&y1=${h.y1}&x2=${h.x2}&y2=${h.y2}&size=220`} alt={`Disputed ${c.id} from image ${h.image_id}`} loading="lazy"
                  style={{ width: '100%', aspectRatio: '1', objectFit: 'contain', borderRadius: 6, background: h.night ? '#1B2430' : '#7A8B9B' }} />}
                <span className="bar-track"><span className="bar-fill" style={{ display: 'block', width: `${h.u * 100}%`, background: 'var(--c-orange)' }} /></span>
                <span style={{ display: 'flex', justifyContent: 'space-between' }} className="small muted"><span>u = {fmt(h.u, 2)}</span><span>{h.n_present}/3 models</span></span>
              </figure>
            ))}
          </div>
        </section>

        <Card style={{ flex: '2 1 340px', position: 'sticky', top: 10 }} title={c.name} action={<span className="pill orange">{c.n} concepts</span>}>
          <dl className="grid g2" style={{ margin: 0 }}>
            <div><dt className="small muted">Objects in the pool</dt><dd className="num" style={{ margin: 0, fontSize: 17 }}>{fmt(c.objects)}</dd></div>
            <div><dt className="small muted">Mean disagreement</dt><dd className="num" style={{ margin: 0, fontSize: 17 }}>{fmt(data.u_mean, 2)}</dd></div>
            <div><dt className="small muted">Seen by all 3 models</dt><dd className="num" style={{ margin: 0, fontSize: 17 }}>{fmt(data.seen_by_all, 1)}%</dd></div>
            <div><dt className="small muted">Seen by 1 model only</dt><dd className="num" style={{ margin: 0, fontSize: 17 }}>{fmt(data.seen_by_one, 1)}%</dd></div>
          </dl>
          <div style={{ marginTop: 14, paddingTop: 14, borderTop: '1px solid var(--line-soft)' }}>
            <div style={{ fontWeight: 600, marginBottom: 8 }}>Disagreement across {c.name.toLowerCase()} objects</div>
            <Bars label="Histogram of object disagreement" height={90} values={data.u_hist} colors={data.u_hist.map((_, i) => (i >= 10 ? 'var(--c-orange)' : 'var(--c-neutral)'))}
              tips={data.u_hist.map((v, i) => `u ${fmt(i / 20, 2)}–${fmt((i + 1) / 20, 2)} · ${fmt(v)} objects`)} />
          </div>
          <div style={{ marginTop: 14, paddingTop: 14, borderTop: '1px solid var(--line-soft)' }}>
            <div style={{ fontWeight: 600 }}>Coverage of the selected list</div>
            <div className="small muted" style={{ marginTop: 4 }}>{data.project
              ? `All ${data.total} concepts appear in the ${fmt(data.budget ?? 0)} images selected; every concept is covered after the first ${data.cover} images.`
              : `All ${data.total} concepts have at least ${data.h_min} images in the 10,000 selected; every concept is covered after the first ${data.cover} images.`}</div>
          </div>
          <p className="note" style={{ margin: '10px 0 0' }}>Which object belongs to which concept is not stored: the k-means that builds concepts is not reproducible across hardware, and only the locked image list is kept.</p>
        </Card>
      </div>
    </>
  )
}
