// Labeling of a folder project: the package for labelers, and the labels that come back (or a labelled set standing in for them).
import { useCallback, useEffect, useRef, useState } from 'react'
import { Download, Info, Upload } from 'lucide-react'
import { fmt, getJSON } from '../api'
import { Card, PageHead } from '../components/ui'
import { toast } from '../components/Dropdown'
import { useProjects } from '../projects'

type Row = { list: string; name: string; images: number; removed: number; boxes: number; sha: string }
type Index = { mode: string; source_sha256: string; images: number; boxes: number; problems: Record<string, number>; kept?: string[]
  lists: Record<string, { images: number; boxes: number; without_boxes: number; per_class: Record<string, number>; mode?: string; kept?: boolean }> }
export type Data = { project: true; budget: number; rows: Row[]; control: string; labels: Index | null; gt: boolean; gt_cover: { V: [number, number]; T: [number, number] }; models: boolean
  trained?: string[]; labeled?: string[] }
type Stage = { key: string; state: string; why: string; job: { state: string; error: string | null; progress: { message: string } } | null; can_run: boolean }

const PROBLEM: Record<string, string> = { crowd: 'crowd boxes skipped', clipped: 'boxes cut at the picture edge', unknown_class: 'boxes of other classes skipped', degenerate: 'empty boxes skipped', ignored_images: 'boxes on pictures outside the package', images_not_in_package: 'pictures in the file that are not in the package' }

export default function ProjectLabeling({ data, reload }: { data: Data; reload: () => void }) {
  const { current } = useProjects()
  const pid = current?.id
  const trained = new Set(data.trained ?? [])
  const methods = data.rows.filter((r) => r.list !== data.control)
  // Ticked at first: what is labeled already (a re-import keeps the same choice), else object-concept coverage, the strongest lead of the study.
  const [picked, setPicked] = useState<Set<string>>(() => {
    const had = (data.labeled ?? []).filter((n) => n !== data.control && methods.some((r) => r.list === n))
    return new Set(had.length ? had : [methods.find((r) => r.list.startsWith('obj-cmt'))?.list ?? methods[0]?.list ?? ''].filter(Boolean))
  })
  const toggle = (n: string) => { if (trained.has(n)) return; setPicked((s) => { const t = new Set(s); if (t.has(n)) t.delete(n); else t.add(n); return t }) }
  const chosen = methods.filter((r) => picked.has(r.list) || trained.has(r.list)).map((r) => r.list) // in table order; a trained method always stays
  const toSend = [...chosen.filter((n) => !trained.has(n)), ...(trained.has(data.control) ? [] : [data.control])]
  const newOnes = chosen.filter((n) => !trained.has(n))
  const pkg = (fmtx: string, pre = false) => `/api/package.${fmtx}?lists=${encodeURIComponent(chosen.join(','))}${pre ? '&prefill=1' : ''}`
  const [prefill, setPrefill] = useState(true)
  const [kind, setKind] = useState<'import' | 'simulate'>('import')
  const [file, setFile] = useState<File | null>(null)
  const [busy, setBusy] = useState(false)
  const [stage, setStage] = useState<Stage | null>(null)
  const input = useRef<HTMLInputElement>(null)
  const tinput = useRef<HTMLInputElement>(null)
  const [tfile, setTfile] = useState<File | null>(null)
  const [tmsg, setTmsg] = useState<{ ok: boolean; text: string } | null>(null)

  const poll = useCallback(() => {
    if (!pid) return
    getJSON<{ stages: Stage[] }>(`/api/projects/${pid}/stages`).then((d) => setStage(d.stages.find((s) => s.key === 'labels') ?? null)).catch(() => undefined)
  }, [pid])
  useEffect(() => { poll() }, [poll])
  const running = stage?.state === 'running' || stage?.state === 'queued'
  // The server refuses the import (for example the lists were replaced): say why instead of offering it.
  const locked = !running && stage && stage.can_run === false && stage.state !== 'locked' ? stage.why || 'Labels cannot be imported now.' : null
  useEffect(() => {
    if (!running) return
    const t = window.setInterval(() => { poll() }, 1000)
    return () => window.clearInterval(t)
  }, [running, poll])
  const wasRunning = useRef(false)
  useEffect(() => { if (wasRunning.current && !running) reload(); wasRunning.current = running }, [running, reload])

  const send = async () => {
    if (!file || !pid || !newOnes.length) return
    setBusy(true)
    try {
      const up = await fetch(`/api/projects/${pid}/labels/upload?name=${encodeURIComponent(file.name)}`, { method: 'POST', body: await file.text() })
      const u = await up.json()
      if (!up.ok) { toast(String(u.detail)); return }
      const r = await fetch(`/api/projects/${pid}/stages/labels/run`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ params: { source: kind, path: u.path, lists: chosen } }) })
      if (!r.ok) { const j = await r.json(); toast(Array.isArray(j.detail) ? j.detail.join(' ') : String(j.detail)) }
      poll()
    } finally { setBusy(false) }
  }

  const sendTest = async () => {
    if (!tfile || !pid) return
    setBusy(true)
    setTmsg(null)
    try {
      const up = await fetch(`/api/projects/${pid}/labels/upload?name=${encodeURIComponent(tfile.name)}`, { method: 'POST', body: await tfile.text() })
      const u = await up.json()
      if (!up.ok) { setTmsg({ ok: false, text: String(u.detail) }); return }
      const r = await fetch(`/api/projects/${pid}/testlabels`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: u.path }) })
      const j = await r.json()
      if (!r.ok) { setTmsg({ ok: false, text: Array.isArray(j.detail) ? j.detail.join(' ') : String(j.detail) }); return }
      setTmsg({ ok: true, text: `Stored the labels of ${fmt(j.gt.images)} pictures (${fmt(j.gt.boxes)} boxes).` })
      reload()
    } finally { setBusy(false) }
  }

  const L = data.labels
  const cover = data.gt_cover
  const covered = cover.V[0] >= cover.V[1] && cover.T[0] >= cover.T[1]
  const failed = stage?.state === 'failed' ? stage.job?.error : null
  return (
    <>
      <PageHead eyebrow="Step 5" title="Labeling & export"
        desc="Tick the selection methods to compare, send their images to your labelers, then bring the boxes back. The labelers also get one random list of the same size: every method is compared with it." />

      <Card title="1. Choose the methods and send them" action={<span className="small muted">{fmt(data.budget)} images per list</span>}>
        <p className="small muted" style={{ margin: '0 0 10px' }}>Every method already built its list on the Run pipeline page. Tick one or more: each ticked list is labeled, trained and compared with the same random list. More methods mean more images to label and one more model to train for each. You can add a method later; the models already trained are kept.</p>
        <div className="scroll-x">
          <table className="table" style={{ minWidth: 640 }}>
            <thead><tr><th /><th>Method</th><th>List</th><th className="r">Images</th><th className="r">Objects the models agree on</th><th>SHA-256</th></tr></thead>
            <tbody>
              {data.rows.map((r) => {
                const ctrl = r.list === data.control
                const fixed = ctrl || trained.has(r.list)
                const on = ctrl || chosen.includes(r.list)
                return (
                  <tr key={r.list} onClick={fixed ? undefined : () => toggle(r.list)} style={{ cursor: fixed ? 'default' : 'pointer' }} className={on ? 'picked' : undefined}>
                    <td><input type="checkbox" checked={on} disabled={fixed} onChange={() => toggle(r.list)} onClick={(e) => e.stopPropagation()} aria-label={`Compare ${r.name}`} /></td>
                    <td style={{ fontWeight: 600 }}>{r.name}
                      {ctrl && <span className="tag" style={{ marginLeft: 8 }} title="Labeled once and compared with every method">control</span>}
                      {!ctrl && trained.has(r.list) && <span className="tag" style={{ marginLeft: 8 }} title="A model is trained on it: it stays in the comparison with its labels">trained</span>}
                      {!ctrl && !trained.has(r.list) && data.labeled?.includes(r.list) && <span className="tag" style={{ marginLeft: 8 }} title="Labels are imported; not trained yet">labeled</span>}
                    </td>
                    <td><code style={{ fontSize: 12.5 }}>{r.list}</code></td>
                    <td className="r">{fmt(r.images)}{r.removed ? <span className="muted"> (−{r.removed})</span> : null}</td>
                    <td className="r">{fmt(r.boxes)}</td>
                    <td><code style={{ fontSize: 12 }}>{r.sha.slice(0, 12)}…</code></td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <div style={{ marginTop: 14, paddingTop: 14, borderTop: '1px solid var(--line-soft)', display: 'flex', flexDirection: 'column', gap: 10 }}>
          {!newOnes.length ? (
            <div className="small">{chosen.length ? 'Every ticked method already has a trained model. Tick another method to add it to the comparison.' : 'Tick at least one method.'}</div>
          ) : <>
            <div className="small">Package: {toSend.map((n, i) => <span key={n}>{i ? ', ' : ''}<code>{n}</code></span>)}{trained.has(data.control) ? ' (the random control is labeled already)' : ''}, minus the images you removed on the review page. A picture in several lists is in the file once.</div>
            <label className="check"><input type="checkbox" checked={prefill} onChange={(e) => setPrefill(e.target.checked)} /> Pre-fill the boxes all three models agree on, for the labelers to correct</label>
            <span className="actions" style={{ gap: 8, flexWrap: 'wrap' }}>
              <a className="btn sm primary" href={pkg('json', prefill)} download><Download size={13} /> COCO file</a>
              <a className="btn sm" href={pkg('csv')} download><Download size={13} /> Image list (CSV)</a>
              <a className="btn sm" href={pkg('txt')} download><Download size={13} /> Image ids</a>
            </span>
            <div className="note" style={{ display: 'flex', gap: 8 }}><Info size={14} style={{ flex: 'none', marginTop: 2 }} /><span>The labelers need the pictures themselves: the CSV gives each file's full path on this computer. Keep the <code>hardpick_id</code> of every image in the file they return.</span></div>
          </>}
        </div>
      </Card>

      <Card title="2. Bring the labels back">
        <div className="seg" role="group" aria-label="Kind of file">
          <button type="button" aria-pressed={kind === 'import'} onClick={() => setKind('import')}>From the labelers</button>
          <button type="button" aria-pressed={kind === 'simulate'} onClick={() => setKind('simulate')}>Simulate the labelers</button>
        </div>
        <p className="small muted" style={{ margin: '10px 0' }}>
          {kind === 'import' ? 'A COCO file with the labelers\' boxes for every image of the package (an image with no objects stays in the file with no boxes). Class names must be: pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign.'
            : 'A COCO file that already has boxes for your pictures, for example a labelled test set. Its boxes stand in for what the labelers would draw, and are also kept as the ground truth for the validation and test pictures. Classes outside the ten are skipped.'}
          {trained.size > 0 && ' Only the lists without a trained model are read from the file; the trained ones keep their labels, and so do the validation and test pictures.'}
        </p>
        <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
          <input ref={input} type="file" accept=".json,application/json" style={{ display: 'none' }} onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          <button type="button" className="btn sm" onClick={() => input.current?.click()}><Upload size={13} /> Choose file</button>
          <span className="small">{file ? `${file.name} · ${fmt(file.size / 1024 / 1024, 1)} MB` : 'No file chosen'}</span>
          <button type="button" className="btn sm primary" disabled={!file || busy || running || !newOnes.length || !!locked} onClick={send}>{running ? 'Importing…' : L ? (trained.size ? (newOnes.length ? `Add ${newOnes.length === 1 ? 'the new method' : `${newOnes.length} methods`}` : 'Nothing new to add') : 'Import again') : 'Import labels'}</button>
        </div>
        {locked && <div className="small muted" style={{ marginTop: 8 }}>{locked}</div>}
        {failed && <div className="callout warn" style={{ marginTop: 12 }}>{failed}</div>}
        {L && (
          <div style={{ marginTop: 16, paddingTop: 14, borderTop: '1px solid var(--line-soft)' }}>
            <div style={{ fontWeight: 600, marginBottom: 8 }}>Labels in use · last import {L.mode === 'simulate' ? 'simulated from a labelled file' : 'from the labelers'}</div>
            <div className="scroll-x">
              <table className="table" style={{ minWidth: 520 }}>
                <thead><tr><th>List</th><th>From</th><th className="r">Images</th><th className="r">Boxes</th><th className="r">Boxes / image</th><th className="r">Without objects</th></tr></thead>
                <tbody>
                  {Object.entries(L.lists).map(([name, v]) => (
                    <tr key={name}><td><code style={{ fontSize: 12.5 }}>{name}</code></td><td className="small muted">{v.kept ? 'kept (trained)' : (v.mode ?? L.mode) === 'simulate' ? 'simulated' : 'labelers'}</td><td className="r">{fmt(v.images)}</td><td className="r">{fmt(v.boxes)}</td><td className="r">{fmt(v.boxes / Math.max(v.images, 1), 1)}</td><td className="r">{fmt(v.without_boxes)}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="small muted" style={{ marginTop: 8 }}>
              {Object.entries(L.problems).length ? Object.entries(L.problems).map(([k, n]) => `${fmt(n)} ${PROBLEM[k] ?? k}`).join(' · ') + ' · ' : ''}File SHA-256 <code>{L.source_sha256.slice(0, 12)}…</code>
              {data.gt ? ' · ground truth for the validation and test pictures is stored' : ''}
            </div>
            <div className="note" style={{ marginTop: 8 }}>Boxes per image is the real labeling effort: compare each method with the random control to see what choosing hard images costs.</div>
          </div>
        )}
      </Card>

      <Card title="3. Labels for checking the models">
        <p className="small muted" style={{ margin: '0 0 10px' }}>
          The models are checked on {fmt(cover.T[1])} test images (and tuned on {fmt(cover.V[1])} validation images) that are never used for choosing or training. They need labels too, drawn the same way.
          {covered ? ' They are already labelled' : ` Labelled so far: ${cover.T[0]} of ${cover.T[1]} test and ${cover.V[0]} of ${cover.V[1]} validation images`}
          {covered && data.labels?.mode === 'simulate' ? ' (from the labelled file used above).' : covered ? '.' : '.'}
        </p>
        <span className="actions" style={{ gap: 8, flexWrap: 'wrap', marginBottom: 12 }}>
          <a className="btn sm" href="/api/export/_test.json" download><Download size={13} /> COCO file</a>
          <a className="btn sm" href="/api/export/_test.csv" download><Download size={13} /> Image list (CSV)</a>
          <a className="btn sm" href="/api/export/_test.txt" download><Download size={13} /> Image ids</a>
        </span>
        <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
          <input ref={tinput} type="file" accept=".json,application/json" style={{ display: 'none' }} onChange={(e) => setTfile(e.target.files?.[0] ?? null)} />
          <button type="button" className="btn sm" onClick={() => tinput.current?.click()}><Upload size={13} /> Choose file</button>
          <span className="small">{tfile ? `${tfile.name} · ${fmt(tfile.size / 1024 / 1024, 1)} MB` : 'No file chosen'}</span>
          <button type="button" className="btn sm primary" disabled={!tfile || busy || data.models} onClick={sendTest}>{covered ? 'Replace labels' : 'Import labels'}</button>
        </div>
        {data.models && <div className="small muted" style={{ marginTop: 8 }}>Models are already trained on these labels. Remove them on the Run pipeline page (Train model) to change the test labels.</div>}
        {tmsg && <div className={`callout ${tmsg.ok ? 'info' : 'warn'}`} style={{ marginTop: 10 }}>{tmsg.text}</div>}
      </Card>
    </>
  )
}
