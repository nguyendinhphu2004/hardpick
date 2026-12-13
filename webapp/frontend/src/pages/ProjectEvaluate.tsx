// Train & evaluate of a folder project: what each model has been trained for, and how every method compares with the random control on the locked test images.
import { Link } from '../nav'
import { fmt, useApi } from '../api'
import { Card, Loading, PageHead } from '../components/ui'

type Arm = { epochs_done?: number; n_train?: number; train_s?: number; peak_vram_gb?: number; batch?: number; grad_accum?: number; resolution?: number }
type Res = {
  n_test_images: number; n_test_boxes: number
  arms: Record<string, { mAP: number; AP50: number; AP75: number; epochs: number; n_train: number; per_class: Record<string, number> }>
  difference?: { first: string; second: string; mAP: number; AP50: number; same_epochs: boolean }
}
type Cmp = { mAP: number; AP50: number; same_epochs: boolean }
type Data = { arms: Record<string, Arm>; results: Res | null; gt: { V: [number, number]; T: [number, number] }; names?: Record<string, string>; control?: string | null; comparisons?: Record<string, Cmp> }

// Points of AP. Small values (short test runs) keep two decimals, or 0.92 and 0.85 both read 0.9 while their gap reads +0.1.
const dp = (v: number) => (Math.abs(v) < 10 ? 2 : 1)
const pct = (x: number) => `${(x * 100).toFixed(dp(x * 100))}`
const sg = (x: number) => `${x >= 0 ? '+' : '−'}${Math.abs(x * 100).toFixed(dp(x * 100))}`

export default function ProjectEvaluate() {
  const { data } = useApi<Data>('/api/evaluation')
  if (!data) return <Loading />
  const names = Object.keys(data.arms)
  const trained = names.filter((n) => data.arms[n].epochs_done)
  const r = data.results
  const control = data.control ?? names.find((n) => n.startsWith('rnd-s0')) ?? names[names.length - 1]
  const label = (n: string) => data.names?.[n] ?? n
  const cmp = data.comparisons ?? (r?.difference ? { [r.difference.first]: r.difference } : {})
  const methods = r ? Object.keys(r.arms).filter((n) => n !== control).sort((a, b) => r.arms[b].mAP - r.arms[a].mAP) : []
  const several = names.length > 2
  const nTest = r?.n_test_images ?? data.gt.T[1]
  const small = nTest < 200
  const stale = r && trained.some((n) => r.arms[n] && r.arms[n].epochs !== data.arms[n].epochs_done)

  return (
    <>
      <PageHead eyebrow="Step 6" title="Train & evaluate" desc="Every model starts from the same COCO weights: one per method you chose, and one on a random list of the same size. Their scores on the locked test images show whether choosing helped, and which way of choosing helped most."
        actions={<Link className="btn primary" to="/pipeline">Open Run pipeline</Link>} />
      {names.length === 0 && <div className="callout info">No models yet. Import the labels, then train from the Run pipeline page.</div>}

      {names.length > 0 && (
        <Card title="1. The models">
          <table className="table">
            <thead><tr><th>Model</th><th>Trained on</th><th className="r">Epochs</th><th className="r">Images</th><th className="r">Time</th><th className="r">GPU memory</th></tr></thead>
            <tbody>
              {names.map((n) => {
                const a = data.arms[n]
                return (
                  <tr key={n}>
                    <td><code>{n}</code></td><td>{n === control ? 'Random control' : label(n)}</td>
                    <td className="r">{a.epochs_done ?? 0}</td><td className="r">{a.n_train ?? '–'}</td>
                    <td className="r">{a.train_s ? `${(a.train_s / 60).toFixed(1)} min` : '–'}</td><td className="r">{a.peak_vram_gb ? `${a.peak_vram_gb} GB` : '–'}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          {trained.length === names.length && new Set(names.map((n) => data.arms[n].epochs_done)).size > 1 && (
            <div className="callout warn" style={{ marginTop: 10 }}>The models have different numbers of epochs. Train them all up to the same number (Run pipeline, Train model) before comparing them.</div>
          )}
        </Card>
      )}

      {names.length > 0 && !r && (
        <Card title="2. Result on the test images">
          <p className="muted" style={{ margin: 0 }}>{trained.length < names.length ? `Train every model first (${trained.length} of ${names.length} trained).` : data.gt.T[0] < data.gt.T[1] ? `The test images need labels first (${data.gt.T[0]} of ${data.gt.T[1]} have them). Import them on the Labeling page.` : 'Every model is trained. Run Evaluate on the Run pipeline page.'}</p>
        </Card>
      )}

      {r && (
        <Card title="2. Result on the test images">
          {stale && <div className="callout warn" style={{ marginBottom: 10 }}>These numbers are from earlier weights: a model was trained further since. Run Evaluate again.</div>}
          {r && names.some((n) => !r.arms[n]) && <div className="callout warn" style={{ marginBottom: 10 }}>{names.filter((n) => !r.arms[n]).map(label).join(', ')} {names.filter((n) => !r.arms[n]).length === 1 ? 'is' : 'are'} not measured yet. Run Evaluate again.</div>}
          <div className="scroll-x">
            <table className="table" style={{ minWidth: 560 }}>
              <thead><tr><th>Model trained on</th><th className="r">Epochs</th><th className="r">mAP</th><th className="r">vs random</th><th className="r">AP50</th><th className="r">AP75</th></tr></thead>
              <tbody>
                {[...methods, ...(r.arms[control] ? [control] : [])].map((n, i) => {
                  const v = r.arms[n]
                  const d = cmp[n]
                  return (
                    <tr key={n}>
                      <td><strong>{n === control ? 'Random' : label(n)}</strong> {n === control ? <span className="tag">control</span> : several && i === 0 ? <span className="tag">highest</span> : null}
                        <div className="small muted"><code>{n}</code></div></td>
                      <td className="r">{v.epochs}</td>
                      <td className="r"><strong>{pct(v.mAP)}</strong></td>
                      <td className="r">{d ? <span title={d.same_epochs ? undefined : 'Different number of epochs from the random model: not a fair comparison'}>{sg(d.mAP)}{d.same_epochs ? '' : ' *'}</span> : '–'}</td>
                      <td className="r">{pct(v.AP50)}</td><td className="r">{pct(v.AP75)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <p className="small muted" style={{ margin: '10px 0 0' }}>In points, on {fmt(r.n_test_images)} test images with {fmt(r.n_test_boxes)} boxes. "vs random" is the method's mAP minus the random model's.</p>
          {Object.values(cmp).some((d) => !d.same_epochs) && <div className="callout warn" style={{ marginTop: 10 }}>* This model had a different number of epochs from the random one, so its comparison is not fair. Train them to the same number.</div>}
          {several && <div className="callout info" style={{ marginTop: 10 }}>Every method is compared with the same random model, so a lucky or unlucky random run moves all the gaps together. Compare the methods with each other by their own mAP.</div>}
          <div className="callout info" style={{ marginTop: 10 }}>
            One training run per list cannot show a real difference: a gap this size can come from the training luck alone{small ? `, and ${fmt(nTest)} test images is few` : ''}. Short runs (a few epochs) mostly show that the models started to learn. Repeat with more epochs and more images before trusting the sign.
          </div>
        </Card>
      )}

      {r && (
        <Card title="3. Score by class (mAP, points)">
          <table className="table">
            <thead><tr><th>Class</th>{Object.keys(r.arms).map((n) => <th key={n} className="r" title={n}>{n === control ? 'Random' : label(n)}</th>)}</tr></thead>
            <tbody>
              {Array.from(new Set(Object.values(r.arms).flatMap((v) => Object.keys(v.per_class)))).map((c) => (
                <tr key={c}><td>{c}</td>{Object.values(r.arms).map((v, i) => <td key={i} className="r">{v.per_class[c] !== undefined ? pct(v.per_class[c]) : '–'}</td>)}</tr>
              ))}
            </tbody>
          </table>
          <div className="small muted" style={{ marginTop: 8 }}>A class with no test boxes has no score and is left out.</div>
        </Card>
      )}
    </>
  )
}
