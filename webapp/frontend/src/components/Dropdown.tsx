// Dropdowns in one visual language: a floating card of rows, optional icon / hint / shortcut, dividers.
// <Select> picks a value (no icons, check on the chosen row). <Menu> runs actions (icons and shortcuts optional).
import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { Check, ChevronDown } from 'lucide-react'

const IS_MAC = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform)

/** 'mod+d' → ⌘D on Mac, Ctrl+D elsewhere; 'Delete' stays as is. */
function showKeys(s: string) {
  const parts = s.split('+')
  const key = parts.pop()!.toUpperCase()
  if (!parts.includes('mod')) return key.length === 1 ? key : key[0] + key.slice(1).toLowerCase()
  return IS_MAC ? `⌘${key}` : `Ctrl+${key}`
}
function matches(s: string, e: KeyboardEvent) {
  const parts = s.toLowerCase().split('+')
  const key = parts.pop()!
  const mod = parts.includes('mod')
  return e.key.toLowerCase() === key && mod === (e.metaKey || e.ctrlKey) && !e.altKey
}

/** Toast: any component can call toast('…'); <Toaster/> in the layout shows it. */
export function toast(text: string) {
  window.dispatchEvent(new CustomEvent('hp-toast', { detail: text }))
}
export function Toaster() {
  const [msg, setMsg] = useState<string | null>(null)
  useEffect(() => {
    let t: number | undefined
    const on = (e: Event) => {
      setMsg((e as CustomEvent<string>).detail)
      window.clearTimeout(t)
      t = window.setTimeout(() => setMsg(null), 2400)
    }
    window.addEventListener('hp-toast', on)
    return () => { window.removeEventListener('hp-toast', on); window.clearTimeout(t) }
  }, [])
  return msg ? <div className="toast" role="status">{msg}</div> : null
}

// ---------- shared popover ----------

export type Row = {
  key: string
  label: ReactNode
  icon?: ReactNode
  hint?: ReactNode
  shortcut?: string
  danger?: boolean
  checked?: boolean
  disabled?: boolean
  onSelect?: () => void
}
export type Entry = Row | { sep: true } | { heading: string }
const isRow = (e: Entry): e is Row => 'key' in e

function Popover({ anchor, entries, onClose, align = 'start', minWidth, role, labelledBy }: {
  anchor: HTMLElement; entries: Entry[]; onClose: (refocus: boolean) => void; align?: 'start' | 'end'
  minWidth?: number; role: 'menu' | 'listbox'; labelledBy?: string
}) {
  const box = useRef<HTMLDivElement>(null)
  const rows = entries.filter(isRow)
  const first = Math.max(0, rows.findIndex((r) => r.checked))
  const [active, setActive] = useState(first)
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null)
  const itemRefs = useRef<(HTMLButtonElement | null)[]>([])

  useLayoutEffect(() => {
    const r = anchor.getBoundingClientRect()
    const m = box.current!.getBoundingClientRect()
    let top = r.bottom + 6
    if (top + m.height > window.innerHeight - 8 && r.top - m.height - 6 > 8) top = r.top - m.height - 6
    let left = align === 'end' ? r.right - m.width : r.left
    left = Math.min(Math.max(8, left), window.innerWidth - m.width - 8)
    setPos({ top, left })
  }, [anchor, align])

  useEffect(() => { if (pos) itemRefs.current[active]?.focus() }, [active, pos])

  useEffect(() => {
    const down = (e: MouseEvent) => {
      const t = e.target as Node
      if (!box.current?.contains(t) && !anchor.contains(t)) onClose(false)
    }
    const scroll = (e: Event) => { if (!box.current?.contains(e.target as Node)) onClose(false) }
    const resize = () => onClose(false)
    document.addEventListener('mousedown', down)
    window.addEventListener('scroll', scroll, true)
    window.addEventListener('resize', resize)
    return () => {
      document.removeEventListener('mousedown', down)
      window.removeEventListener('scroll', scroll, true)
      window.removeEventListener('resize', resize)
    }
  }, [anchor, onClose])

  const pick = (r: Row) => { if (r.disabled) return; onClose(true); r.onSelect?.() }
  const step = (d: number) => {
    let i = active
    for (let n = 0; n < rows.length; n++) {
      i = (i + d + rows.length) % rows.length
      if (!rows[i].disabled) break
    }
    setActive(i)
  }
  const onKey = (e: React.KeyboardEvent) => {
    const hit = rows.find((r) => r.shortcut && !r.disabled && matches(r.shortcut, e.nativeEvent))
    if (hit) { e.preventDefault(); pick(hit); return }
    if (e.key === 'ArrowDown') { e.preventDefault(); step(1) }
    else if (e.key === 'ArrowUp') { e.preventDefault(); step(-1) }
    else if (e.key === 'Home') { e.preventDefault(); setActive(0) }
    else if (e.key === 'End') { e.preventDefault(); setActive(rows.length - 1) }
    else if (e.key === 'Escape') { e.preventDefault(); onClose(true) }
    else if (e.key === 'Tab') onClose(false)
  }

  let ri = -1
  return createPortal(
    <div ref={box} className="menu" role={role} aria-labelledby={labelledBy} onKeyDown={onKey}
      style={{ top: pos?.top ?? -9999, left: pos?.left ?? -9999, minWidth: Math.max(minWidth ?? 0, 180) }}>
      {entries.map((e, i) => {
        if ('sep' in e) return <div key={`s${i}`} className="menu-sep" role="separator" />
        if ('heading' in e) return <div key={`h${i}`} className="menu-head">{e.heading}</div>
        ri += 1
        const idx = ri
        return (
          <button key={e.key} ref={(el) => { itemRefs.current[idx] = el }} type="button" tabIndex={-1}
            role={role === 'listbox' ? 'option' : 'menuitem'} aria-selected={role === 'listbox' ? !!e.checked : undefined}
            aria-disabled={e.disabled || undefined}
            className={`menu-item ${idx === active ? 'active' : ''} ${e.danger ? 'danger' : ''}`}
            onMouseEnter={() => setActive(idx)} onClick={() => pick(e)}>
            {e.icon && <span className="mi-icon" aria-hidden="true">{e.icon}</span>}
            <span className="mi-label">{e.label}</span>
            {(e.hint || e.shortcut || e.checked) && (
              <span className="mi-end">
                {e.hint && <span className="mi-hint">{e.hint}</span>}
                {e.shortcut && <kbd className="mi-short">{showKeys(e.shortcut)}</kbd>}
                {e.checked && <Check size={15} className="mi-check" aria-hidden="true" />}
              </span>
            )}
          </button>
        )
      })}
    </div>,
    document.body,
  )
}

function useToggle() {
  const ref = useRef<HTMLButtonElement>(null)
  const [open, setOpen] = useState(false)
  const close = (refocus: boolean) => { setOpen(false); if (refocus) ref.current?.focus() }
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (['ArrowDown', 'ArrowUp'].includes(e.key)) { e.preventDefault(); setOpen(true) }
  }
  return { ref, open, setOpen, close, onKeyDown }
}

// ---------- Menu: actions ----------

/** Action menu. `children` is the trigger's content; the trigger gets `className`. */
export function Menu({ children, entries, className = 'chip-select', label, align, minWidth }: {
  children: ReactNode; entries: Entry[]; className?: string; label: string; align?: 'start' | 'end'; minWidth?: number
}) {
  const t = useToggle()
  return (
    <>
      <button ref={t.ref} type="button" className={className} aria-haspopup="menu" aria-expanded={t.open} aria-label={label}
        onClick={() => t.setOpen(!t.open)} onKeyDown={t.onKeyDown}>
        {children}
      </button>
      {t.open && t.ref.current && <Popover anchor={t.ref.current} entries={entries} onClose={t.close} role="menu" align={align} minWidth={minWidth} />}
    </>
  )
}

// ---------- Select: one value ----------

export type Option<T extends string | number> = { value: T; label: string; hint?: string }

/** Value picker that looks like the menu. Controlled with `value`, or keeps its own state from `defaultValue`. */
export function Select<T extends string | number>({ options, value, defaultValue, onChange, label, srLabel, compact, width }: {
  options: Option<T>[]; value?: T; defaultValue?: T; onChange?: (v: T) => void
  label?: string; srLabel?: string; compact?: boolean; width?: number | string
}) {
  const t = useToggle()
  const id = useId()
  const [own, setOwn] = useState<T>(defaultValue ?? options[0].value)
  const cur = value ?? own
  const sel = options.find((o) => o.value === cur) ?? options[0]
  const entries: Entry[] = options.map((o) => ({
    key: String(o.value), label: o.label, hint: o.hint, checked: o.value === cur,
    onSelect: () => { setOwn(o.value); onChange?.(o.value) },
  }))
  const trigger = (
    <button ref={t.ref} type="button" className={`select ${compact ? 'compact' : ''}`} style={{ width }}
      aria-haspopup="listbox" aria-expanded={t.open} aria-labelledby={label ? `${id}-l ${id}-v` : undefined} aria-label={label ? undefined : srLabel}
      onClick={() => t.setOpen(!t.open)} onKeyDown={t.onKeyDown}>
      <span id={`${id}-v`} className="select-value">{sel.label}</span>
      <ChevronDown size={15} className="select-chev" aria-hidden="true" />
    </button>
  )
  return (
    <>
      {label ? <div className="field-label"><span id={`${id}-l`}>{label}</span>{trigger}</div> : trigger}
      {t.open && t.ref.current && (
        <Popover anchor={t.ref.current} entries={entries} onClose={t.close} role="listbox" labelledBy={label ? `${id}-l` : undefined}
          minWidth={t.ref.current.getBoundingClientRect().width} />
      )}
    </>
  )
}
