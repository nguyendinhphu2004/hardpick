import { useState } from 'react'
import { useNavigate } from '../nav'
import { ArrowRight, Copy, ShieldCheck, Moon, CloudRain, Database } from 'lucide-react'
import { useApi, fmt } from '../api'
import { Card, Loading, PageHead, Seg, Thumb, Tile } from '../components/ui'

type Img = { id: string; status: 'free' | 'sel' | 'dup'; night: boolean; rain: boolean; tod: string; weather: string }
type Info = { source: string; found: number; needs_letterbox: number; common_sizes: { w: number; h: number; n: number }[]; frame: number[]; seed: number; split_sha256: Record<string, string>; excluded: { file: string; reason: string }[] }
type Data = { mock?: boolean; kind?: string; info?: Info; total: number; images: Img[]; summary: { pool: number; val: number; test: number; excluded: number; dup_groups: number; night_pct: number; rain_pct: number; gt: number } }

const ST: Record<Img['status'], [string, string]> = { free: ['Pool', 'blue'], sel: ['In Object-concept list', 'orange'], dup: ['Near-dup', 'gray'] }
type F = 'all' | 'night' | 'day' | 'rain' | 'dup'

export default function Pool() {
  const [filter, setFilter] = useState<F>('all')
  const { data } = useApi<Data>(`/api/pool?filter=${filter}`)
  const nav = useNavigate()
  if (!data) return <Loading />
  const s = data.summary
  const own = data.kind === 'workspace' && !!data.info
  const info = data.info
  const parts = [
    { label: 'Pool (unlabeled)', n: s.pool, color: 'var(--c-blue-light)' },
    { label: 'Validation set', n: s.val, color: 'var(--c-blue)' },
    { label: 'Test set', n: s.test, color: 'var(--c-teal)' },
  ]

  return (
    <>
      <PageHead eyebrow="Step 1" title="Image pool"
        desc={own ? 'The images found in your folder. Validation and test images were held out first, so models are measured fairly. Nothing here needs labels.' : "BDD100K dashcam images. 70,000 of them play the unlabeled pool; the validation and test sets are held out before any selection so models are measured fairly. Selection never reads the pool's labels."}
        actions={<button type="button" className="btn primary" onClick={() => nav('/committee')}>Next: committee <ArrowRight size={16} /></button>} />

      <div className="row">
        <Card style={{ flex: '1 1 340px' }} title="Data source">
          <div style={{ display: 'flex', gap: 12, alignItems: 'center', border: '1px solid var(--line)', borderRadius: 10, padding: '10px 12px' }}>
            <Tile tone="blue" small><Database size={15} /></Tile>
            <div style={{ flex: 1, minWidth: 0 }}><div style={{ fontWeight: 500, wordBreak: 'break-all' }}>{own ? info!.source : 'BDD100K · official train + val'}</div><div className="small muted">{own ? `${fmt(info!.found)} files, read in place and never changed` : '80,000 images, split once with a fixed seed'}</div></div>
          </div>
          <p className="note" style={{ margin: '12px 0 0' }}>{own ? `Sizes seen: ${info!.common_sizes.map((z) => `${z.w}×${z.h} (${fmt(z.n)})`).join(', ')}. ${fmt(info!.needs_letterbox)} images are not ${info!.frame[0]}×${info!.frame[1]} and will be padded, not stretched.` : 'This is the demo project: the pipeline results shown here were computed on BDD100K. Create a project on your own folder to run the import on your images.'}</p>
        </Card>

        <Card style={{ flex: '2 1 520px' }} title={`How the ${fmt(s.pool + s.val + s.test)} images are split`} action={<span className="small muted">{fmt(s.excluded)} images excluded to avoid leakage</span>}>
          <div role="img" aria-label={parts.map((p) => `${p.label} ${fmt(p.n)}`).join(', ')} style={{ display: 'flex', height: 22, gap: 2, borderRadius: 6, overflow: 'hidden' }}>
            {parts.map((p) => <div key={p.label} title={`${p.label}: ${fmt(p.n)}`} style={{ flex: p.n, background: p.color }} />)}
          </div>
          <div className="grid g3" style={{ marginTop: 14 }}>
            {parts.map((p) => (
              <div key={p.label}><div className="legend"><span><i className="sw" style={{ background: p.color }} />{p.label}</span></div><div className="num" style={{ fontSize: 22, marginTop: 2 }}>{fmt(p.n)}</div></div>
            ))}
          </div>
          <div className="grid g3" style={{ marginTop: 16, paddingTop: 14, borderTop: '1px solid var(--line-soft)' }}>
            <div style={{ display: 'flex', gap: 10 }}><Tile tone="orange" small><Copy size={14} /></Tile><div><div className="small muted">Near-duplicate groups in the pool</div><div className="num">{fmt(s.dup_groups)} groups</div><div className="small muted">at most 1 image per group</div></div></div>
            <div style={{ display: 'flex', gap: 10 }}><Tile tone="blue" small><Moon size={14} /></Tile><div><div className="small muted">{own ? 'Dark images' : 'Night images'}</div><div className="num">{fmt(s.night_pct, 1)}%</div><div className="small muted">{own ? 'mean brightness below 25%' : 'from the BDD100K time-of-day tag'}</div></div></div>
            {own
              ? <div style={{ display: 'flex', gap: 10 }}><Tile tone="pink" small><Database size={14} /></Tile><div><div className="small muted">Left out</div><div className="num">{fmt(s.excluded)} files</div><div className="small muted">{info!.excluded.length ? info!.excluded[0].reason : 'none broken or identical'}</div></div></div>
              : <div style={{ display: 'flex', gap: 10 }}><Tile tone="pink" small><CloudRain size={14} /></Tile><div><div className="small muted">Rain / snow</div><div className="num">{fmt(s.rain_pct, 1)}%</div><div className="small muted">from the weather tag</div></div></div>}
          </div>
        </Card>
      </div>

      <section className="card" style={{ display: 'flex', gap: 16, alignItems: 'center', flexWrap: 'wrap', background: 'var(--teal-bg)', borderColor: 'var(--teal-line)' }}>
        <Tile tone="teal"><ShieldCheck size={18} /></Tile>
        <div style={{ flex: '1 1 420px' }}>
          <h2 style={{ fontSize: 15, fontWeight: 600 }}>Test set: {fmt(s.test)} images, never used for selection or training</h2>
          <p className="small muted" style={{ margin: '4px 0 0' }}>Every model is measured on exactly this set (evaluated once per model), so selection methods are comparable. The split keeps near-duplicate frames of one video on the same side, so the test set does not leak into training.</p>
        </div>
      </section>

      <Card title="Gallery" action={<Seg<F> label="Filter images" value={filter} onChange={setFilter} options={own ? [['all', 'All'], ['night', 'Dark'], ['day', 'Bright'], ['dup', 'Near-dup']] : [['all', 'All'], ['night', 'Night'], ['day', 'Day'], ['rain', 'Rain / snow'], ['dup', 'Near-dup']]} />}>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(190px, 1fr))', gap: 12 }}>
          {data.images.map((m) => (
            <figure key={m.id} style={{ margin: 0, border: '1px solid var(--line)', borderRadius: 10, overflow: 'hidden' }}>
              <Thumb night={m.night} boxes={[]} src={data.mock ? undefined : `/api/image/${m.id}?w=360`} alt={`${m.tod} image ${m.id}`} />
              <figcaption style={{ padding: '7px 9px', display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 4 }}>
                <span className="small" style={{ fontWeight: 500 }}>{m.id}</span>
                <span className={`pill ${ST[m.status][1]}`}>{ST[m.status][0]}</span>
                <span className="small muted" style={{ flexBasis: '100%' }}>{[m.tod, m.weather].filter((x) => x && x !== 'undefined').join(' · ') || 'no scene tags'}</span>
              </figcaption>
            </figure>
          ))}
        </div>
        <div className="note" style={{ marginTop: 12 }}>Showing {data.images.length} evenly spaced images · {fmt(data.total)} match the filter</div>
      </Card>
    </>
  )
}
