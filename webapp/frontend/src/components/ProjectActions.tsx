// Project actions shared by the home screen cards and the top-bar project menu.
import { useState } from 'react'
import { useNavigate } from '../nav'
import { Archive, ArchiveRestore, Copy, ExternalLink, FolderOpen, Pencil, Star, Trash2 } from 'lucide-react'
import { send } from '../projects'
import type { Project } from '../projects'
import { toast } from './Dropdown'
import type { Entry } from './Dropdown'
import { Dialog } from './ui'
import { fmt } from '../api'

export function useProjectActions() {
  const nav = useNavigate()
  const [renaming, setRenaming] = useState<Project | null>(null)
  const [deleting, setDeleting] = useState<Project | null>(null)
  const [name, setName] = useState('')
  const [err, setErr] = useState<string | null>(null)
  const [confirmText, setConfirmText] = useState('')

  const run = async (url: string, body?: unknown, ok?: string) => {
    try { const r = await send(url, body); if (ok) toast(ok); return r } catch (e) { toast((e as Error).message); return null }
  }
  const open = async (p: Project, to = '/') => { if (await run(`/api/projects/${p.id}/open`)) nav(to) }

  function entries(p: Project, { withOpen = true }: { withOpen?: boolean } = {}): Entry[] {
    return [
      ...(withOpen ? [{ key: 'open', label: 'Open', icon: <FolderOpen size={16} />, onSelect: () => open(p) }] : []),
      { key: 'tab', label: 'Open in new tab', icon: <ExternalLink size={16} />, onSelect: async () => { if (await run(`/api/projects/${p.id}/open`)) window.open('/', '_blank', 'noopener') } },
      { sep: true },
      { key: 'fav', label: p.favourite ? 'Remove from favourites' : 'Add to favourites', icon: <Star size={16} />,
        onSelect: () => run(`/api/projects/${p.id}/update`, { favourite: !p.favourite }, p.favourite ? 'Removed from favourites' : 'Added to favourites') },
      { key: 'rename', label: 'Rename', icon: <Pencil size={16} />, disabled: p.archived, onSelect: () => { setName(p.name); setErr(null); setRenaming(p) } },
      { key: 'dup', label: 'Duplicate settings', icon: <Copy size={16} />, shortcut: 'mod+d', hint: 'no images',
        onSelect: () => run(`/api/projects/${p.id}/duplicate`, undefined, `Created “${p.name} copy” with the same settings, no images`) },
      p.archived
        ? { key: 'restore', label: 'Restore', icon: <ArchiveRestore size={16} />, onSelect: () => run(`/api/projects/${p.id}/update`, { archived: false }, `${p.name} restored`) }
        : { key: 'archive', label: 'Archive', icon: <Archive size={16} />, onSelect: () => run(`/api/projects/${p.id}/update`, { archived: true }, `${p.name} archived · read only`) },
      { sep: true },
      { key: 'trash', label: 'Delete project', icon: <Trash2 size={16} />, danger: true, onSelect: () => { setConfirmText(''); setDeleting(p) } },
    ]
  }

  const saveName = async () => {
    if (!renaming) return
    try { await send(`/api/projects/${renaming.id}/update`, { name }); toast('Project renamed'); setRenaming(null) } catch (e) { setErr((e as Error).message) }
  }

  const dialogs = (
    <>
      {renaming && (
        <Dialog title="Rename project" onClose={() => setRenaming(null)} actions={<>
          <button type="button" className="btn" onClick={() => setRenaming(null)}>Cancel</button>
          <button type="button" className="btn primary" disabled={!name.trim() || name.trim() === renaming.name} onClick={saveName}>Save</button>
        </>}>
          <label className="field-label">Project name
            <input className="field" value={name} maxLength={40} aria-invalid={!!err} onChange={(e) => { setName(e.target.value); setErr(null) }}
              onKeyDown={(e) => { if (e.key === 'Enter') saveName() }} />
          </label>
          {err && <div className="field-error">{err}</div>}
        </Dialog>
      )}
      {deleting && (
        <Dialog title={`Delete ${deleting.name}?`} onClose={() => setDeleting(null)} actions={<>
          <button type="button" className="btn" onClick={() => setDeleting(null)}>Cancel</button>
          {!deleting.archived && <button type="button" className="btn" onClick={() => { run(`/api/projects/${deleting.id}/update`, { archived: true }, `${deleting.name} archived · read only`); setDeleting(null) }}>Archive instead</button>}
          <button type="button" className="btn danger" disabled={confirmText !== deleting.name}
            onClick={async () => { const p = deleting; setDeleting(null); const r = await run(`/api/projects/${p.id}/delete`); if (r) toast(r.kept_folder ? `${p.name} removed from the list; its folder was kept at ${r.kept_folder}` : `${p.name} deleted`); if (r && !r.current) nav('/projects') }}>Delete</button>
        </>}>
          <p style={{ margin: 0 }}>
            This removes the image pool index{deleting.stats.pool_total ? ` (${fmt(deleting.stats.pool_total)} images)` : ''}, the locked test set,
            {deleting.round ? ` ${deleting.round} round${deleting.round > 1 ? 's' : ''} and their models` : ' and all settings'}. Images in your own storage are not touched, and a project folder you opened from elsewhere is only taken off the list. This cannot be undone.
          </p>
          <label className="field-label"><span>Type <strong style={{ color: 'var(--text)' }}>{deleting.name}</strong> to confirm</span>
            <input className="field" value={confirmText} onChange={(e) => setConfirmText(e.target.value)} autoComplete="off" />
          </label>
        </Dialog>
      )}
    </>
  )
  return { entries, open, dialogs }
}
