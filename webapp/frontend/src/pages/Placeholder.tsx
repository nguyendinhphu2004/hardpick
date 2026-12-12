import { useLocation } from 'react-router-dom'
import { EmptyPage } from '../components/Empty'

// Pages that are in the sidebar but not built yet. Any other address is simply not a page.
const PLANNED: Record<string, { name: string; what: string }> = {
  '/integrations': { name: 'Labeling integrations', what: 'sending lists to a labeling tool and fetching the labels back' },
  '/runs': { name: 'Run log', what: 'every job of every project in one list' },
}

export default function Placeholder() {
  const { pathname } = useLocation()
  const p = PLANNED[pathname]
  return p
    ? <EmptyPage title={`${p.name} is not built yet`} text={`This page will hold ${p.what}. It is not part of the prototype; the job logs of this project are on the Run pipeline page.`} action="Back to the overview" link="/" />
    : <EmptyPage tone="error" title="There is no page at this address" text={<>Nothing lives at <code>{pathname}</code>. The link may be old: Findings & limits, for example, was removed.</>} action="Back to the overview" link="/" />
}
