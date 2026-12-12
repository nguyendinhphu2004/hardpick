import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate } from '../nav'
import { ArrowLeft, ArrowRight, Car, Cctv, Check, CloudUpload, Camera, Clock3, Drone, Eye, EyeOff, FolderInput, Info, Plus, TriangleAlert, X } from 'lucide-react'
import { fmt, getJSON } from '../api'
import FolderPicker from '../components/FolderPicker'
import { PageHead, Switch } from '../components/ui'
import { Select, toast } from '../components/Dropdown'
import { DOMAINS, committeeSees, send, useProjects } from '../projects'
import type { Domain } from '../projects'

const TEMPLATES: Record<string, { label: string; hint: string; classes: string[] }> = {
  bdd: { label: 'Road scenes (BDD100K)', hint: '10 classes', classes: ['pedestrian', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle', 'traffic light', 'traffic sign'] },
  traffic: { label: 'Vehicles & people', hint: '6 classes', classes: ['person', 'car', 'truck', 'bus', 'motorcycle', 'bicycle'] },
  custom: { label: 'Start empty', hint: 'custom', classes: [] },
}
const STEPS = ['Basics', 'Images', 'Classes', 'Test set & rounds', 'Review'] as const
type Src = 'folder' | 's3' | 'later'

export default function NewProject() {
  const nav = useNavigate()
  const { projects } = useProjects()
  const [step, setStep] = useState(0)
  const [seen, setSeen] = useState(0) // furthest step reached, so the stepper can jump back and forth
  const [tried, setTried] = useState(false)
  const [busy, setBusy] = useState(false)
  const [serverErr, setServerErr] = useState<string | null>(null)

  const [name, setName] = useState('')
  const [desc, setDesc] = useState('')
  const [domain, setDomain] = useState<Domain>('dashcam')
  const [src, setSrc] = useState<Src>('folder')
  const [folder, setFolder] = useState<{ path: string; images: number } | null>(null)
  const [recursive, setRecursive] = useState(true)
  const [picking, setPicking] = useState(false)
  const [testFrac, setTestFrac] = useState(0.15)
  const [valFrac, setValFrac] = useState(0.05)
  const [uri, setUri] = useState('')
  const [template, setTemplate] = useState('bdd')
  const [classes, setClasses] = useState<string[]>(TEMPLATES.bdd.classes)
  const [newClass, setNewClass] = useState('')
  const [testSet, setTestSet] = useState(2000)
  const [budget, setBudget] = useState(5000)
  const [first, setFirst] = useState<'random' | 'hard'>('random')
  const [night, setNight] = useState(true)

  const poolEstimate = src === 'folder' ? folder?.images ?? 0 : src === 's3' ? 30_000 : 0
  // A folder project labels a share of its own pool (what is left after the test and validation sets). Every method builds a list of
  // this size, plus a random control list, so there is no round-1 choice and no night floor here.
  const folderPool = Math.max(0, Math.round(poolEstimate * (1 - testFrac - valFrac)))
  const shares = [0.1, 0.2, 0.3, 0.5]
  const [share, setShare] = useState(0.2)
  const folderBudget = Math.max(5, Math.round(folderPool * share))
  const folderMinutes = Math.max(1, Math.round(poolEstimate / 150))  // measured on a 4 GB RTX 3050: about 150 images a minute for the three detectors
  useEffect(() => {
    if (!folder) return
    const path = folder.path
    getJSON<{ images: number }>(`/api/fs/count?path=${encodeURIComponent(path)}&recursive=${recursive}`)
      // a late answer for a folder that is no longer chosen must not overwrite the current count
      .then((r) => setFolder((f) => (f && f.path === path ? { ...f, images: r.images } : f))).catch(() => undefined)
  }, [folder?.path, recursive]) // eslint-disable-line react-hooks/exhaustive-deps
  const unseen = classes.filter((c) => !committeeSees(c))
  const dupName = projects.some((p) => p.name.toLowerCase() === name.trim().toLowerCase())
  const similar = projects.filter((p) => !p.archived && p.domain === domain)

  /** Errors block Next; warnings only inform. One list per step. */
  const errors = useMemo(() => {
    const n = name.trim()
    return [
      [!n ? 'Enter a project name.' : n.length < 3 ? 'Use at least 3 characters.' : dupName ? 'A project with this name already exists.' : null],
      [src === 'folder' && !folder ? 'Choose a folder, or pick another source.' : null, src === 'folder' && folder && folder.images === 0 ? 'This folder has no images.' : null, src === 's3' && !uri.startsWith('s3://') ? 'S3 path must start with s3://' : null],
      [classes.length === 0 ? 'Add at least one class.' : null],
      [src !== 'folder' && poolEstimate && testSet > poolEstimate * 0.2 ? `Test set is more than 20% of the ${fmt(poolEstimate)} images. Pick a smaller one.` : null],
      [],
    ].map((l) => l.filter(Boolean) as string[])
  }, [name, dupName, src, folder, uri, classes, testSet, poolEstimate])

  useEffect(() => { setTried(false); setServerErr(null) }, [step])
  const go = (i: number) => { setStep(i); setSeen((s) => Math.max(s, i)) }
  const next = () => { if (errors[step].length) { setTried(true); return } go(step + 1) }

  const create = async () => {
    const bad = errors.findIndex((e) => e.length)
    if (bad >= 0) { go(bad); setTried(true); return }
    setBusy(true)
    try {
      await send('/api/projects', { name: name.trim(), desc, domain, source: src === 'folder' ? { kind: src, uri: folder?.path, recursive } : { kind: src, uri, images: 0 }, test_frac: testFrac, val_frac: valFrac, classes, test_set: testSet,
        round_budget: src === 'folder' ? folderBudget : budget, first_round: src === 'folder' ? 'random' : first, night_floor: src === 'folder' ? false : night })
      toast(`${name.trim()} created`)
      nav('/')
    } catch (e) { setServerErr((e as Error).message) } finally { setBusy(false) }
  }

  const addClass = () => {
    const c = newClass.trim().toLowerCase()
    if (c) { setClasses((cs) => (cs.includes(c) ? cs : [...cs, c])); setTemplate('custom') }
    setNewClass('')
  }
  const err = tried ? errors[step] : []

  return (
    <>
      <PageHead eyebrow={<Link to="/projects" className="back-link"><ArrowLeft size={14} /> Projects</Link> } title="New project"
        desc="Set what the cameras see, where the images come from and how each model will be measured. Only the name and source can't wait; the rest has defaults." />

      <div className="wizard">
        <ol className="wz-steps" aria-label="Steps">
          {STEPS.map((s, i) => (
            <li key={s}>
              <button type="button" disabled={i > seen} aria-current={i === step ? 'step' : undefined} onClick={() => go(i)}
                className={`wz-step ${i === step ? 'now' : i < step || (i <= seen && !errors[i].length) ? 'done' : ''}`}>
                <span className="wz-n">{i < step ? <Check size={13} /> : i + 1}</span>{s}
              </button>
            </li>
          ))}
        </ol>

        <section className="card wz-form" aria-label={STEPS[step]}>
          <h2 className="wz-title">{STEPS[step]}</h2>

          {step === 0 && (<>
            <label className="field-label">Project name
              <input className="field" value={name} maxLength={40} autoFocus placeholder="e.g. Highway fleet" aria-invalid={tried && !!errors[0].length}
                onChange={(e) => setName(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') next() }} />
            </label>
            <label className="field-label"><span>Description <span className="muted">· optional</span></span>
              <input className="field" value={desc} maxLength={120} placeholder="Which cameras, where, what for" onChange={(e) => setDesc(e.target.value)} />
            </label>
            <div className="field-label">Camera type</div>
            <div className="choice-grid c4" role="radiogroup" aria-label="Camera type">
              {([['dashcam', <Car size={18} />], ['cctv', <Cctv size={18} />], ['drone', <Drone size={18} />], ['other', <Camera size={18} />]] as [Domain, React.ReactNode][]).map(([d, ic]) => (
                <button key={d} type="button" role="radio" aria-checked={domain === d} className="choice" onClick={() => setDomain(d)}>{ic}<strong>{DOMAINS[d]}</strong></button>
              ))}
            </div>
            {similar.length > 0 && (
              <div className="callout info wz-note">
                <Info size={16} />
                <span><strong>Same cameras as an existing project?</strong> Add the images there instead, so its rounds and test set stay comparable:{' '}
                  {similar.map((p, i) => <span key={p.id}>{i ? ', ' : ''}<ImportInto id={p.id} name={p.name} ready={p.stage !== 'draft'} /></span>)}.</span>
              </div>
            )}
          </>)}

          {step === 1 && (<>
            <div className="choice-grid c3" role="radiogroup" aria-label="Image source">
              {([['folder', <FolderInput size={18} />, 'Folder on this computer', 'Images are read where they are, never copied'], ['s3', <CloudUpload size={18} />, 'Connect S3 bucket', 'Synced every night'], ['later', <Clock3 size={18} />, 'Add images later', 'Project stays a draft']] as [Src, React.ReactNode, string, string][]).map(([k, ic, t, d]) => (
                <button key={k} type="button" role="radio" aria-checked={src === k} className="choice" onClick={() => setSrc(k)}>{ic}<strong>{t}</strong><span className="small muted">{d}</span></button>
              ))}
            </div>
            {src === 'folder' && (folder ? (
              <div className="empty"><div><strong style={{ wordBreak: 'break-all' }}>{folder.path}</strong><div className="small muted">{fmt(folder.images)} images found{recursive ? ' (including sub-folders)' : ''} · read in place, never changed</div></div>
                <button type="button" className="btn sm" onClick={() => setPicking(true)}>Change</button></div>
            ) : (
              <div className="dropzone">
                <FolderInput size={20} className="muted" />
                <strong>Choose the folder with your images</strong>
                <span className="small muted">JPG, PNG, BMP, WEBP. Nothing is uploaded: this app runs on your computer.</span>
                <button type="button" className="btn sm" onClick={() => setPicking(true)}>Choose folder</button>
              </div>
            ))}
            {src === 'folder' && <div className="switch-row"><Switch checked={recursive} onChange={() => setRecursive(!recursive)} label="Include sub-folders" /><div><strong>Include sub-folders</strong></div></div>}
            {picking && <FolderPicker start={folder?.path} onClose={() => setPicking(false)} onPick={(path) => { setFolder((f) => (f && f.path === path ? f : { path, images: 0 })); setPicking(false) }} />}
            {src === 's3' && (
              <label className="field-label">Bucket path
                <input className="field" value={uri} placeholder="s3://bucket/prefix/" aria-invalid={tried && !!errors[1].length} onChange={(e) => setUri(e.target.value.trim())} />
                <span className="small muted">Read-only access is enough. HardPick never writes to your bucket.</span>
              </label>
            )}
            {src === 'later' && <div className="callout info wz-note"><Info size={16} /><span>The project is saved as a <strong>Draft</strong>. Nothing is scored until you import images from its overview page.</span></div>}
            <div className="inset">
              <div className="small" style={{ fontWeight: 600, marginBottom: 6 }}>What happens to imported images</div>
              <ol className="plain-list small muted">
                <li>Near-duplicate frames are grouped and broken files dropped.</li>
                <li>A random test set is held out, labeled once and locked. It is never selected for training.</li>
                <li>The committee scores every remaining image. No labels are needed for this.</li>
              </ol>
            </div>
          </>)}

          {step === 2 && (<>
            <div style={{ display: 'flex', gap: 12, alignItems: 'flex-end', flexWrap: 'wrap' }}>
              <Select label="Start from" value={template} width={260} onChange={(v) => { setTemplate(v); setClasses(TEMPLATES[v].classes) }}
                options={Object.entries(TEMPLATES).map(([value, t]) => ({ value, label: t.label, hint: t.hint }))} />
              <form style={{ display: 'flex', gap: 8 }} onSubmit={(e) => { e.preventDefault(); addClass() }}>
                <input className="field" value={newClass} placeholder="Add a class" aria-label="New class name" onChange={(e) => setNewClass(e.target.value)} />
                <button type="submit" className="btn" disabled={!newClass.trim()}><Plus size={15} /> Add</button>
              </form>
            </div>
            <div className="class-chips" aria-label="Classes">
              {classes.map((c) => {
                const sees = committeeSees(c)
                return (
                  <span key={c} className={`class-chip ${sees ? '' : 'unseen'}`} title={sees ? 'The committee detects this class directly' : 'Not a COCO class: the committee cannot score it directly'}>
                    {sees ? <Eye size={13} /> : <EyeOff size={13} />}{c}
                    <button type="button" aria-label={`Remove ${c}`} onClick={() => { setClasses((cs) => cs.filter((x) => x !== c)); setTemplate('custom') }}><X size={12} /></button>
                  </span>
                )
              })}
              {classes.length === 0 && <span className="small muted">No classes yet.</span>}
            </div>
            <div className="legend"><span><Eye size={13} /> Committee sees it ({classes.length - unseen.length})</span><span><EyeOff size={13} /> Not in COCO ({unseen.length})</span></div>
            {unseen.length > 0 && (
              <div className="callout warn wz-note"><TriangleAlert size={16} />
                <span>{unseen.join(', ')} {unseen.length > 1 ? 'are' : 'is'} not in COCO, so the committee cannot score {unseen.length > 1 ? 'them' : 'it'} directly. These are only picked up in images that are hard for other reasons. Labelers still box them.</span></div>
            )}
          </>)}

          {step === 3 && (<>
            <div className="grid g2">
              {src === 'folder'
                ? <>
                  <Select label="Test set" value={testFrac} onChange={setTestFrac} options={[
                    { value: 0.1, label: '10% of the images' }, { value: 0.15, label: '15% of the images', hint: 'default' }, { value: 0.2, label: '20% of the images', hint: 'tighter CIs' }]} />
                  <Select label="Validation set" value={valFrac} onChange={setValFrac} options={[
                    { value: 0.05, label: '5% of the images', hint: 'default' }, { value: 0.1, label: '10% of the images' }]} />
                </>
                : <Select label="Test set" value={testSet} onChange={setTestSet} options={[
                  { value: 1000, label: '1,000 images', hint: 'quick' }, { value: 2000, label: '2,000 images', hint: 'recommended' }, { value: 5000, label: '5,000 images', hint: 'tight CIs' }]} />}
              {src === 'folder'
                ? <Select label="Images to label" value={share} onChange={setShare} options={shares.map((s) => ({ value: s, label: `${fmt(Math.max(5, Math.round(folderPool * s)))} images`, hint: `${Math.round(s * 100)}% of the pool${s === 0.2 ? ' · default' : ''}` }))} />
                : <Select label="Images per round" value={budget} onChange={setBudget} options={[
                  { value: 2500, label: '2,500 images', hint: 'hard-first helps most' }, { value: 5000, label: '5,000 images' }, { value: 10000, label: '10,000 images' }]} />}
            </div>
            {src === 'folder' && poolEstimate > 0 && <p className="small muted" style={{ margin: 0 }}>About {fmt(Math.round(poolEstimate * testFrac))} test and {fmt(Math.round(poolEstimate * valFrac))} validation images, the rest is the pool. Near-duplicate frames always stay on the same side. With few images the test mAP is noisy.</p>}
            <p className="small muted" style={{ margin: 0 }}>The test set is labeled once and locked, so every model is measured on the same images. It cannot be changed after the pool is prepared.</p>
            {src === 'folder' ? (
              <div className="callout info wz-note"><Info size={16} /><span>Every selection method builds a list of {fmt(folderBudget)} images, and a random list of the same size is kept as the control. You pick the list to label on the Labeling page, and you can change the number before selecting, on the Run pipeline page.</span></div>
            ) : <>
            <div className="field-label">Round 1</div>
            <div className="choice-grid c2" role="radiogroup" aria-label="How round 1 is chosen">
              <button type="button" role="radio" aria-checked={first === 'random'} className="choice" onClick={() => setFirst('random')}>
                <strong>Random <span className="pill green" style={{ marginLeft: 6 }}>Recommended</span></strong>
                <span className="small muted">Gives a fair baseline model (M1) to compare every later round with.</span></button>
              <button type="button" role="radio" aria-checked={first === 'hard'} className="choice" onClick={() => setFirst('hard')}>
                <strong>Hard images from the start</strong>
                <span className="small muted">Faster gains, but no random baseline to prove them.</span></button>
            </div>
            <div className="switch-row">
              <Switch checked={night} onChange={() => setNight(!night)} label="Keep at least 30% night images per round" />
              <div><strong>Keep ≥ 30% night images per round</strong><div className="small muted">Hard-first selection tends to skip night scenes; this floor keeps them in.</div></div>
            </div>
            </>}
          </>)}

          {step === 4 && (
            <dl className="review-list">
              {[
                [0, 'Name', <>{name.trim()}{desc && <span className="muted"> · {desc}</span>}</>],
                [0, 'Camera type', DOMAINS[domain]],
                [1, 'Images', src === 'folder' ? `${folder?.path} · ${fmt(folder?.images ?? 0)} images` : src === 's3' ? `${uri} · nightly sync` : 'Added later (draft)'],
                [2, 'Classes', <>{classes.length} classes{unseen.length ? <span className="muted"> · {unseen.length} not seen by the committee</span> : ''}</>],
                [3, 'Test set', src === 'folder' ? `${Math.round(testFrac * 100)}% of the images + ${Math.round(valFrac * 100)}% validation, locked` : `${fmt(testSet)} images, locked`],
                src === 'folder'
                  ? [3, 'Images to label', `${fmt(folderBudget)} (${Math.round(share * 100)}% of about ${fmt(folderPool)} pool images) · one list per method, random list as control`]
                  : [3, 'Rounds', `${fmt(budget)} images each · round 1 ${first === 'random' ? 'random' : 'hard-first'}${night ? ' · ≥ 30% night' : ''}`],
              ].map(([i, k, v]) => (
                <div key={k as string}><dt>{k as string}</dt><dd>{v as React.ReactNode}</dd><button type="button" className="link-btn" onClick={() => go(i as number)}>Edit</button></div>
              ))}
            </dl>
          )}
          {step === 4 && (
            <div className="inset">
              <div className="small" style={{ fontWeight: 600, marginBottom: 6 }}>After you create it</div>
              <ol className="plain-list small muted">
                {src === 'later' ? <li>The project is a <strong>Draft</strong> until you import images.</li> : <li><strong>Preparing pool:</strong> read every image, group near-duplicates, drop broken files, hold out the test and validation sets.</li>}
                {src === 'folder' ? <>
                  <li><strong>Run pipeline:</strong> the three detectors score every image (≈ {folderMinutes} min on a 4 GB GPU), then every method picks {fmt(folderBudget)} images. You start each step with a button.</li>
                  <li><strong>Label and train:</strong> label the list you choose and its random control, then train and compare both on the test images.</li>
                </> : <>
                <li><strong>Scoring:</strong> the committee scores every image (≈ {poolEstimate ? `${fmt(Math.max(0.5, poolEstimate / 46_000), 1)} GPU h` : 'depends on pool size'}).</li>
                <li><strong>Ready:</strong> start round 1 ({first === 'random' ? `${fmt(budget)} random images` : `${fmt(budget)} hardest images`}).</li>
                </>}
              </ol>
            </div>
          )}

          {(err.length > 0 || serverErr) && <div className="field-error" role="alert">{serverErr ?? err.join(' ')}</div>}

          <div className="wz-foot">
            {step > 0 ? <button type="button" className="btn" onClick={() => go(step - 1)}><ArrowLeft size={15} /> Back</button> : <Link to="/projects" className="btn">Cancel</Link>}
            <span className="small muted">Step {step + 1} of {STEPS.length}</span>
            {step < STEPS.length - 1
              ? <button type="button" className="btn primary" onClick={next}>Next <ArrowRight size={15} /></button>
              : <button type="button" className="btn primary" disabled={busy} onClick={create}>{busy ? 'Creating…' : 'Create project'}</button>}
          </div>
        </section>
      </div>
    </>
  )
}

function ImportInto({ id, name, ready }: { id: string; name: string; ready: boolean }) {
  const nav = useNavigate()
  return <button type="button" className="link-btn" onClick={async () => { await send(`/api/projects/${id}/open`); nav(ready ? '/pool' : '/') }}>import into {name}</button>
}
