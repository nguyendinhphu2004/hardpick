import type { ReactNode } from 'react'
import { useEffect, useRef, useState } from 'react'

export function PageHead({ eyebrow, title, desc, actions }: { eyebrow?: ReactNode; title: string; desc?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="page-head">
      <div>
        {eyebrow && <div className="eyebrow">{eyebrow}</div>}
        <h1>{title}</h1>
        {desc && <p>{desc}</p>}
      </div>
      {actions && <div className="actions">{actions}</div>}
    </header>
  )
}

export function Card({ title, action, children, className = '', style }: { title?: ReactNode; action?: ReactNode; children: ReactNode; className?: string; style?: React.CSSProperties }) {
  return (
    <section className={`card ${className}`} style={style}>
      {(title || action) && (
        <div className="card-head">
          {typeof title === 'string' ? <h2>{title}</h2> : title}
          {action}
        </div>
      )}
      {children}
    </section>
  )
}

export type Tone = 'green' | 'blue' | 'pink' | 'orange' | 'teal'
export function Tile({ tone, children, small }: { tone: Tone; children: ReactNode; small?: boolean }) {
  return <span className={`tile ${tone} ${small ? 'sm' : ''}`} aria-hidden="true">{children}</span>
}

export function Seg<T extends string>({ value, options, onChange, label, fixed }: { value: T; options: [T, string][]; onChange: (v: T) => void; label: string; fixed?: boolean }) {
  return (
    <div className={`seg ${fixed ? 'fixed' : ''}`} role="group" aria-label={label}>
      {options.map(([v, l]) => (
        <button key={v} type="button" aria-pressed={v === value} onClick={() => onChange(v)}>{l}</button>
      ))}
    </div>
  )
}

export function Switch({ checked, onChange, label, disabled }: { checked: boolean; onChange: () => void; label: string; disabled?: boolean }) {
  return (
    <button type="button" role="switch" aria-checked={checked} aria-label={label} className="switch" onClick={onChange} disabled={disabled} style={disabled ? { opacity: 0.55, cursor: 'default' } : undefined}>
      <span />
    </button>
  )
}

export function Loading() {
  return <div className="loading" aria-busy="true" aria-label="Loading" />
}

/** Bar chart drawn with divs: one value per bar, hover tooltip, optional highlight colour per bar. */
export function Bars({ values, colors, tips, height = 160, label }: { values: number[]; colors: string[]; tips: string[]; height?: number; label: string }) {
  const [hover, setHover] = useState<number | null>(null)
  const max = Math.max(...values)
  return (
    <div style={{ position: 'relative' }}>
      <div role="img" aria-label={label} style={{ display: 'flex', alignItems: 'flex-end', gap: 2, height, borderBottom: '1px solid var(--axis)' }}>
        {values.map((v, i) => (
          <div key={i} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}
            style={{ flex: 1, height: '100%', display: 'flex', alignItems: 'flex-end', cursor: 'default' }}>
            <div style={{ width: '100%', height: `${(v / max) * 100}%`, background: colors[i], borderRadius: '4px 4px 0 0', opacity: hover === null || hover === i ? 1 : 0.7, filter: hover === i ? 'brightness(0.92) saturate(1.15)' : undefined }} />
          </div>
        ))}
      </div>
      {hover !== null && (
        <div className="chart-tip" style={{ left: `${((hover + 0.5) / values.length) * 100}%`, top: height * (1 - values[hover] / max) }}>{tips[hover]}</div>
      )}
    </div>
  )
}

/** Image placeholder or, with `src`, the real image; `boxes` are [x, y, w, h, disputed] in percent of the image. */
export function Thumb({ night, boxes, numbered, radius = 0, src, alt = '' }: { night: boolean; boxes: number[][]; numbered?: boolean; radius?: number; src?: string; alt?: string }) {
  return (
    <div className={`thumb ${night ? 'night' : ''}`} style={{ borderRadius: radius }}>
      {src ? <img src={src} alt={alt} loading="lazy" style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'cover' }} /> : <div className="road" />}
      {boxes.map(([x, y, w, h, d], i) => (
        <span key={i} className={`bbox ${d ? 'dis' : ''}`} style={{ left: `${x}%`, top: `${y}%`, width: `${w}%`, height: `${h}%` }}>
          {numbered && <span className="n">{i + 1}</span>}
        </span>
      ))}
    </div>
  )
}

/** Modal dialog: Esc or the backdrop closes it, focus starts on the first field (or the dialog). */
export function Dialog({ title, children, actions, onClose, width = 440 }: { title: string; children: ReactNode; actions: ReactNode; onClose: () => void; width?: number }) {
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const prev = document.activeElement as HTMLElement | null
    const first = box.current?.querySelector<HTMLElement>('input, textarea, select')
    ;(first ?? box.current)?.focus()
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => { window.removeEventListener('keydown', onKey); prev?.focus() }
  }, [onClose])
  return (
    <div className="dialog-back" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div ref={box} className="dialog" role="dialog" aria-modal="true" aria-label={title} tabIndex={-1} style={{ width }}>
        <h2>{title}</h2>
        <div className="dialog-body">{children}</div>
        <div className="dialog-actions">{actions}</div>
      </div>
    </div>
  )
}
