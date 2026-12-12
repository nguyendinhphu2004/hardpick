// Light / dark theme: stored choice wins, otherwise follow the OS setting.
import { useEffect, useState } from 'react'

export type Theme = 'light' | 'dark'
const KEY = 'hardpick-theme'

function initial(): Theme {
  const saved = localStorage.getItem(KEY)
  if (saved === 'light' || saved === 'dark') return saved
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}

export function useTheme() {
  const [theme, setTheme] = useState<Theme>(initial)
  useEffect(() => {
    document.documentElement.dataset.theme = theme
  }, [theme])
  useEffect(() => {
    // Follow OS changes only while the user has not picked a theme.
    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    const onChange = (e: MediaQueryListEvent) => { if (!localStorage.getItem(KEY)) setTheme(e.matches ? 'dark' : 'light') }
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [])
  const toggle = () => setTheme((t) => {
    const next: Theme = t === 'dark' ? 'light' : 'dark'
    localStorage.setItem(KEY, next)
    return next
  })
  return { theme, toggle }
}
