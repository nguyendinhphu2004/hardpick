// Train & evaluate of a folder project: what each model has been trained for, and how the two compare on the locked test images.
import { Link } from '../nav'
import { fmt, useApi } from '../api'
import { Card, Loading, PageHead } from '../components/ui'

type Arm = { epochs_done?: number; n_train?: number; train_s?: number; peak_vram_gb?: number; batch?: number; grad_accum?: number; resolution?: number }
type Res = {
  n_test_images: number; n_test_boxes: number
  arms: Record<string, { mAP: number; AP50: number; AP75: number; epochs: number; n_train: number; per_class: Record<string, number> }>
  difference?: { first: string; second: string; mAP: number; AP50: number; same_epochs: boolean }
}
type Data = { arms: Record<string, Arm>; results: Res | null; gt: { V: [number, number]; T: [number, number] } }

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
  const chosen = names[0]
  const nTest = r?.n_test_images ?? data.gt.T[1]
  const small = nTest < 200
  const stale = r && trained.some((n) => r.arms[n]?.epochs !== data.arms[n].epochs_done)

  return (
    <>
      <PageHead eyebrow="Step 6" title="Train & evaluate" desc="Two models start from the same COCO weights: one trained on the images you chose, one on a random list of the same size. Their scores on the locked test images show whether choosing helped."
        actions={<Link className="btn primary" to="/pipeline">Open Run pipeline</Link>} />
      {names.length === 0 && <div className="callout info">No models yet. Import the labels, then train from the Run pipeline page.</div>}

      {names.length > 0 && (
        <Card title="1. The models">
          <table className="table">
            <thead><tr><th>Model</th><th>Trained on</th><th className="r">Epochs</th><th className="r">Images</th><th className="r">Time</th><th className="r">GPU memory</th></tr></thead>
            <tbody>
              {names.map((n, i) => {
                const a = data.arms[n]
                return (
                  <tr key={n}>
                    <td><code>{n}</code></td><td>{i === 0 ? 'The chosen list' : 'Random control'}</td>
                    <td className="r">{a.epochs_done ?? 0}</td><td className="r">{a.n_train ?? '–'}</td>
                    <td className="r">{a.train_s ? `${(a.train_s / 60).toFixed(1)} min` : '–'}</td><td className="r">{a.peak_vram_gb ? `${a.peak_vram_gb} GB` : '–'}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          {trained.length === names.length && new Set(names.map((n) => data.arms[n].epochs_done)).size > 1 && (
            <div className="callout warn" style={{ marginTop: 10 }}>The two models have different numbers of epochs. Train the shorter one up to the same number before comparing them.</div>
          )}
        </Card>
      )}

      {names.length > 0 && !r && (
        <Card title="2. Result on the test images">
          <p className="muted" style={{ margin: 0 }}>{trained.length < names.length ? 'Train both models first.' : data.gt.T[0] < data.gt.T[1] ? `The test images need labels first (${data.gt.T[0]} of ${data.gt.T[1]} have them). Import them on the Labeling page.` : 'Both models are trained. Run Evaluate on the Run pipeline page.'}</p>
        </Card>
      )}

      {r && (
        <Card title="2. Result on the test images">
          {stale && <div className="callout warn" style={{ marginBottom: 10 }}>These numbers are from earlier weights: a model was trained further since. Run Evaluate again.</div>}
          <table className="table">
            <thead><tr><th>Model</th><th className="r">Epochs</th><th className="r">mAP</th><th className="r">AP50</th><th className="r">AP75</th></tr></thead>
            <tbody>
              {Object.entries(r.arms).map(([n, v]) => (
                <tr key={n}><td><code>{n}</code> <span className="tag">{n === chosen ? 'chosen' : 'random'}</span></td><td className="r">{v.epochs}</td>
                  <td className="r"><strong>{pct(v.mAP)}</strong></td><td className="r">{pct(v.AP50)}</td><td className="r">{pct(v.AP75)}</td></tr>
              ))}
            </tbody>
          </table>
          {r.difference && (
            <p style={{ margin: '12px 0 0' }}>
              Chosen minus random: <strong>{sg(r.difference.mAP)} mAP</strong>, {sg(r.difference.AP50)} AP50 (in points, on {fmt(r.n_test_images)} test images with {fmt(r.n_test_boxes)} boxes).
            </p>
          )}
          {r.difference && !r.difference.same_epochs && <div className="callout warn" style={{ marginTop: 10 }}>The models had different numbers of epochs, so this is not a fair comparison.</div>}
          <div className="callout info" style={{ marginTop: 10 }}>
            One training run per list cannot show a real difference: a gap this size can come from the training luck alone{small ? `, and ${fmt(nTest)} test images is few` : ''}. Short runs (a few epochs) mostly show that the models started to learn. Repeat with more epochs and more images before trusting the sign.
          </div>
        </Card>
      )}

      {r && (
        <Card title="3. Score by class (mAP, points)">
          <table className="table">
            <thead><tr><th>Class</th>{Object.keys(r.arms).map((n) => <th key={n} className="r"><code>{n}</code></th>)}</tr></thead>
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
