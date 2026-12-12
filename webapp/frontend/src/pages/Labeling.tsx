import { useNavigate } from '../nav'
import { ArrowRight, Download, Info } from 'lucide-react'
import { useApi, fmt } from '../api'
import { Card, Loading, PageHead } from '../components/ui'
import ProjectLabeling, { type Data as PData } from './ProjectLabeling'

type Row = { list: string; name: string; images: number; boxes: number; sha: string; agreed_pct: number }
type Data = { rows: Row[] } | PData

export default function Labeling() {
  const { data, reload } = useApi<Data>('/api/labeling')
  const nav = useNavigate()
  if (!data) return <Loading />
  if ('project' in data) return <ProjectLabeling data={data} reload={reload} />

  return (
    <>
      <PageHead eyebrow="Step 5" title="Labeling & export"
        desc="Hand a selected list to a labeling team. In this demo BDD100K's own ground truth stands in for the labelers, so you can download exactly what they would receive and what they would return."
        actions={<button type="button" className="btn" onClick={() => nav('/evaluate')}>Next: train &amp; evaluate <ArrowRight size={16} /></button>} />

      <Card title="Locked lists at 10,000 images" action={<span className="small muted">each list was hashed before any model was trained</span>}>
        <div className="scroll-x">
          <table className="table" style={{ minWidth: 760 }}>
            <thead><tr><th>Method</th><th>List</th><th className="r">Boxes to label</th><th className="r">Boxes all 3 models agree on</th><th>SHA-256</th><th>Download</th></tr></thead>
            <tbody>
              {data.rows.map((r) => (
                <tr key={r.list}>
                  <td style={{ fontWeight: 600 }}>{r.name}</td>
                  <td><code style={{ fontSize: 12.5 }}>{r.list}</code></td>
                  <td className="r">{fmt(r.boxes)}</td>
                  <td className="r">{fmt(r.agreed_pct, 1)}%</td>
                  <td><code style={{ fontSize: 12 }}>{r.sha.slice(0, 12)}…</code></td>
                  <td>
                    <span className="actions" style={{ gap: 6 }}>
                      <a className="btn sm" href={`/api/export/${r.list}.csv`} download><Download size={13} /> Image list</a>
                      <a className="btn sm" href={`/api/export/${r.list}.json`} download><Download size={13} /> Labels (COCO)</a>
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="note" style={{ marginTop: 10, display: 'flex', gap: 8 }}>
          <Info size={14} style={{ flex: 'none', marginTop: 2 }} />
          <span>"Boxes to label" is the BDD100K ground-truth count of the list, a proxy for labeling effort. "Agreed" is the share of committee objects that all three models detect: those boxes could be pre-filled so labelers only correct them. The COCO file is large (about 30 MB for 10,000 images).</span>
        </div>
      </Card>

      <Card title="Not in this demo">
        <ul style={{ margin: 0, paddingLeft: 18, lineHeight: 1.7, fontSize: 13.5, color: 'var(--text-2)' }}>
          <li>Sending packages to Label Studio or CVAT, and importing labels back.</li>
          <li>Labeling progress, QA pass rates and vendor tracking.</li>
        </ul>
        <p className="note" style={{ margin: '10px 0 0' }}>The pipeline stops at the locked image list and the models trained on it.</p>
      </Card>
    </>
  )
}
