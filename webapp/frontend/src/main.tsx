import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Route, Routes, Navigate } from 'react-router-dom'
import './styles.css'
import Layout from './components/Layout'
import Overview from './pages/Overview'
import Pool from './pages/Pool'
import Pipeline from './pages/Pipeline'
import Committee from './pages/Committee'
import Select from './pages/Select'
import Concepts from './pages/Concepts'
import Review from './pages/Review'
import Labeling from './pages/Labeling'
import Evaluate from './pages/Evaluate'
import Settings from './pages/Settings'
import Placeholder from './pages/Placeholder'
import Home from './pages/Home'
import NewProject from './pages/NewProject'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      <Routes>
        <Route element={<Layout home />}>
          <Route path="projects" element={<Home />} />
          <Route path="projects/new" element={<NewProject />} />
        </Route>
        <Route element={<Layout />}>
          <Route index element={<Overview />} />
          <Route path="pool" element={<Pool />} />
          <Route path="pipeline" element={<Pipeline />} />
          <Route path="committee" element={<Committee />} />
          <Route path="select" element={<Select />} />
          <Route path="concepts" element={<Concepts />} />
          <Route path="review" element={<Review />} />
          <Route path="labeling" element={<Labeling />} />
          <Route path="evaluate" element={<Evaluate />} />
          <Route path="settings" element={<Settings />} />
          <Route path="machine" element={<Navigate to="/settings?tab=computer" replace />} />
          <Route path="*" element={<Placeholder />} />
        </Route>
      </Routes>
    </BrowserRouter>
  </StrictMode>,
)
