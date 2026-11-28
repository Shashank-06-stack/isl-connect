import { Activity, Database, Hand, Home as HomeIcon, Menu, MessageSquareText, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { createContext, useContext } from 'react'
import { useSystemStatus } from './hooks/useBackend'
import Dataset from './pages/Dataset'
import Home from './pages/Home'
import SignToSpeech from './pages/SignToSpeech'
import SpeechToSign from './pages/SpeechToSign'
import Status from './pages/Status'

type StatusCtx = ReturnType<typeof useSystemStatus>
const SystemContext = createContext<StatusCtx | null>(null)
export const useSystem = () => useContext(SystemContext)!

const NAV = [
  { to: '/', label: 'Home', icon: HomeIcon, end: true },
  { to: '/sign-to-speech', label: 'Sign to Speech', icon: Hand },
  { to: '/speech-to-sign', label: 'Speech to Sign', icon: MessageSquareText },
  { to: '/dataset', label: 'Dataset', icon: Database },
  { to: '/status', label: 'System', icon: Activity },
]

export default function App() {
  const system = useSystemStatus(5000)
  const [open, setOpen] = useState(false)
  const loc = useLocation()
  useEffect(() => setOpen(false), [loc.pathname])

  return (
    <SystemContext.Provider value={system}>
      <div className="app">
        <a href="#main" className="skip">Skip to content</a>
        <header className="nav">
          <div className="nav-inner">
            <NavLink to="/" className="brand" aria-label="ISL Connect home">
              <span className="brand-mark"><Hand size={18} strokeWidth={2.2} /></span>
              <span className="brand-name">ISL Connect</span>
            </NavLink>
            <nav className={`nav-links ${open ? 'open' : ''}`} aria-label="Main">
              {NAV.map(({ to, label, icon: Icon, end }) => (
                <NavLink key={to} to={to} end={end} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
                  <Icon size={16} />
                  {label}
                </NavLink>
              ))}
            </nav>
            <div className="nav-right">
              <span
                className={`conn ${system.online ? 'ok' : system.online === false ? 'down' : ''}`}
                title={system.online ? 'Backend connected' : system.error ?? 'Connecting…'}
              >
                <span className="conn-dot" />
                <span className="conn-label">{system.online ? 'Connected' : system.online === false ? 'Backend offline' : 'Connecting'}</span>
              </span>
              <button className="icon-btn nav-toggle" onClick={() => setOpen(o => !o)} aria-label="Toggle menu">
                {open ? <X size={18} /> : <Menu size={18} />}
              </button>
            </div>
          </div>
        </header>
        <main id="main" className="main">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/sign-to-speech" element={<SignToSpeech />} />
            <Route path="/speech-to-sign" element={<SpeechToSign />} />
            <Route path="/dataset" element={<Dataset />} />
            <Route path="/status" element={<Status />} />
            <Route path="*" element={<Home />} />
          </Routes>
        </main>
        <footer className="footer">
          ISL Connect · Bi-directional continuous Indian Sign Language recognition &amp; communication
        </footer>
      </div>
    </SystemContext.Provider>
  )
}
