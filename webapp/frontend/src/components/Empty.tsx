import { Component } from 'react'
import type { ReactNode } from 'react'
import { ArrowRight, CircleAlert, Lock, LoaderCircle } from 'lucide-react'
import { Link } from '../nav'
import { ApiError } from '../api'

/** A page that cannot show anything yet, saying what it needs and where to get it. One look for every page and every reason. */
export function EmptyPage({ title, text, tone = 'locked', action, link }: { title: string; text: ReactNode; tone?: 'locked' | 'running' | 'error'; action?: string; link?: string }) {
  const icon = tone === 'running' ? <LoaderCircle size={22} className="spin" /> : tone === 'error' ? <CircleAlert size={22} color="var(--warn-icon)" /> : <Lock size={22} />
  return (
    <section className="card empty-page" role="status" aria-live="polite">
      <span className="empty-icon" aria-hidden="true">{icon}</span>
      <h1 style={{ fontSize: 19, margin: 0 }}>{title}</h1>
      <p className="muted" style={{ margin: 0, maxWidth: 560 }}>{text}</p>
      {action && link && <Link to={link} className="btn primary">{action} <ArrowRight size={15} /></Link>}
    </section>
  )
}

type Need = { page: string; label: string; state: string; why?: string; busy?: string }

/** A folder-project page whose pipeline step has not finished: names the step and its state. */
export function NotYet({ page, label, state, why, busy }: Need) {
  if (state === 'running' || state === 'queued') {
    return <EmptyPage tone="running" title={`${page} opens when “${label}” finishes`} text={`“${label}” is ${state === 'queued' ? 'waiting to start' : 'running now'}. This page fills in by itself when it is done; you can keep working elsewhere.`} action="Watch it on Run pipeline" link="/pipeline" />
  }
  if (state === 'failed' || state === 'interrupted' || state === 'cancelled') {
    return <EmptyPage tone="error" title={`“${label}” did not finish`} text={<>{page} needs it. {why ? <>Reason: {why}. </> : null}Open its log on the Run pipeline page and run it again.</>} action="Open Run pipeline" link="/pipeline" />
  }
  if (busy) {  // another step is running, usually the one before: the needed step follows on its own if it is part of the chain
    return <EmptyPage tone="running" title={`${page} opens when “${label}” is done`} text={`The pipeline is running “${busy}” now. This page fills in by itself once “${label}” has finished.`} action="Watch it on Run pipeline" link="/pipeline" />
  }
  return <EmptyPage title={`${page} is not available yet`} text={<>It needs the step “{label}”{why ? <> ({why.replace(/^Needs: /, 'which needs ')})</> : null}. Start it on the Run pipeline page.</>} action="Open Run pipeline" link="/pipeline" />
}

/** Catches a page that failed to load its data and shows the server's reason instead of a blank or endless loading page. */
export class PageBoundary extends Component<{ children: ReactNode; workspace: boolean; retry: string }, { error: Error | null }> {
  state = { error: null as Error | null }
  static getDerivedStateFromError(error: Error) { return { error } }
  // When the pipeline moves on (retry changes), try the page again: the data it lacked may exist now.
  componentDidUpdate(prev: { retry: string }) { if (this.state.error && prev.retry !== this.props.retry) this.setState({ error: null }) }
  render() {
    const e = this.state.error
    if (!e) return this.props.children
    const noData = e instanceof ApiError && e.status === 409
    return noData
      ? (this.props.workspace
        ? <EmptyPage title="Nothing to show here yet" text={<>{e.message} The steps that make this data run on the Run pipeline page.</>} action="Open Run pipeline" link="/pipeline" />
        : <EmptyPage title="Nothing to show here yet" text={e.message} action="Back to the overview" link="/" />)
      : <EmptyPage tone="error" title="This page could not load" text={<>{e.message} Reload the page; if it happens again, the server log (outputs/webapp_server.log) says why.</>} />
  }
}
