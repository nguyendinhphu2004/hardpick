// Navigation that waits for the next page's data: the current page stays up while the top bar runs,
// and the route only changes once the data is in, so the new page opens already filled.
import { forwardRef } from 'react'
import type { MouseEvent } from 'react'
import { Link as RLink, NavLink as RNavLink, useNavigate as useRNavigate } from 'react-router-dom'
import type { LinkProps, NavLinkProps, To } from 'react-router-dom'
import { prefetch } from './api'
import { currentHasData } from './projects'

/** The first request each page makes (must match the url the page builds on first render). */
function firstFetch(to: string): string | null {
  const [path, query = ''] = to.split('?')
  const q = new URLSearchParams(query)
  switch (path) {
    case '/': return currentHasData() ? '/api/project' : null  // other projects show their setup page, which needs no results
    case '/pool': return '/api/pool?filter=all'
    case '/committee': return '/api/committee'
    case '/select': return '/api/methods?budget=10000'
    case '/concepts': return '/api/concepts?cls=bicycle'
    case '/review': return `/api/review?list=${q.get('list') ?? 'obj-cmt_10000'}&filter=all&page=1`
    case '/labeling': return '/api/labeling'
    case '/evaluate': return '/api/evaluate?method=obj-cmt'
    default: return null
  }
}

let latest = 0
export function useNavigate() {
  const nav = useRNavigate()
  return (to: To | number, opts?: { replace?: boolean }) => {
    if (typeof to === 'number') return nav(to)
    const id = ++latest
    const url = typeof to === 'string' ? firstFetch(to) : null
    if (!url || window.location.pathname === (typeof to === 'string' ? to.split('?')[0] : '')) return nav(to, opts)
    prefetch(url).catch(() => undefined).finally(() => { if (id === latest) nav(to, opts) })
  }
}

function useIntercept(to: To, onClick?: (e: MouseEvent<HTMLAnchorElement>) => void, target?: string) {
  const nav = useNavigate()
  return (e: MouseEvent<HTMLAnchorElement>) => {
    onClick?.(e)
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || (target && target !== '_self') || typeof to !== 'string') return
    e.preventDefault()
    nav(to)
  }
}

export const Link = forwardRef<HTMLAnchorElement, LinkProps>(function Link({ to, onClick, target, ...rest }, ref) {
  return <RLink ref={ref} to={to} target={target} onClick={useIntercept(to, onClick, target)} {...rest} />
})

export const NavLink = forwardRef<HTMLAnchorElement, NavLinkProps>(function NavLink({ to, onClick, target, ...rest }, ref) {
  return <RNavLink ref={ref} to={to} target={target} onClick={useIntercept(to, onClick, target)} {...rest} />
})
