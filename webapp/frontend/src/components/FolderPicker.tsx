// Browse the folders of the computer the server runs on (the app only listens on this machine) and pick one.
import { useEffect, useState } from 'react'
import { ArrowUp, Folder, HardDrive, X } from 'lucide-react'
import { fmt, getJSON } from '../api'

type Listing = { path: string; parent: string | null; dirs: { name: string; path: string }[]; images: number; truncated?: boolean }

export default function FolderPicker({ start, onPick, onClose, title = 'Choose an image folder', images = true }: { start?: string; onPick: (path: string) => void; onClose: () => void; title?: string; images?: boolean }) {
  const [list, setList] = useState<Listing | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const open = (path: string) => {
    setErr(null)
    getJSON<Listing>(`/api/fs/list?path=${encodeURIComponent(path)}`).then(setList).catch(() => setErr('Cannot open this folder.'))
  }
  useEffect(() => { open(start ?? '') }, []) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose])

  return (
    <div className="dialog-back" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="dialog" role="dialog" aria-modal="true" aria-label={title} style={{ width: 560 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h2>{title}</h2>
          <button type="button" className="btn sm" aria-label="Close" onClick={onClose}><X size={14} /></button>
        </div>
        <div className="dialog-body">
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <button type="button" className="btn sm" disabled={!list || list.path === ''} onClick={() => open(list?.parent ?? '')}><ArrowUp size={14} /> Up</button>
            <code className="small" style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={list?.path}>{list?.path || 'This computer'}</code>
          </div>
          <div role="listbox" aria-label="Folders" style={{ border: '1px solid var(--line)', borderRadius: 10, height: 280, overflow: 'auto' }}>
            {err && <div className="field-error" style={{ margin: 12 }}>{err}</div>}
            {list?.dirs.map((d) => (
              <button key={d.path} type="button" role="option" aria-selected={false} className="nav-item" style={{ width: '100%', textAlign: 'left' }} onClick={() => open(d.path)}>
                {list.path === '' ? <HardDrive size={15} /> : <Folder size={15} />}{d.name}
              </button>
            ))}
            {list && list.dirs.length === 0 && !err && <div className="small muted" style={{ padding: 12 }}>No sub-folders.</div>}
            {list?.truncated && <div className="small muted" style={{ padding: 12 }}>Only the first 500 folders are shown.</div>}
          </div>
          {images && list && list.path !== '' && <div className="small muted">{list.images ? `${fmt(list.images)} images directly in this folder` : 'No images directly in this folder (sub-folders are included when you import).'}</div>}
        </div>
        <div className="dialog-actions">
          <button type="button" className="btn" onClick={onClose}>Cancel</button>
          <button type="button" className="btn primary" disabled={!list || list.path === ''} onClick={() => list && onPick(list.path)}>Use this folder</button>
        </div>
      </div>
    </div>
  )
}
