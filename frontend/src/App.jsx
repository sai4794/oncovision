import { BrowserRouter, Routes, Route, NavLink, useLocation } from 'react-router-dom'
import { useState, useEffect, Suspense, lazy } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Activity, Search, BarChart2, FlaskConical, Info, Moon, Sun, Zap } from 'lucide-react'

const Home       = lazy(() => import('./pages/Home.jsx'))
const DetectPage = lazy(() => import('./pages/DetectPage.jsx'))
const Dashboard  = lazy(() => import('./pages/Dashboard.jsx'))
const Simulation = lazy(() => import('./pages/Simulation.jsx'))
const About      = lazy(() => import('./pages/About.jsx'))

const NAV = [
  { to: '/',           icon: Activity,     label: 'Home'       },
  { to: '/detect',     icon: Search,       label: 'Detect'     },
  { to: '/dashboard',  icon: BarChart2,    label: 'Dashboard'  },
  { to: '/simulation', icon: FlaskConical, label: 'Simulation' },
  { to: '/about',      icon: Info,         label: 'About'      },
]

const DARK = {
  '--bg':      '#050d1a',
  '--bg2':     '#0a1628',
  '--bg3':     '#0f2040',
  '--surface': '#0a1628',
  '--border':  'rgba(56,189,248,0.15)',
  '--accent':  '#38bdf8',
  '--accent2': '#818cf8',
  '--accent3': '#f472b6',
  '--text':    '#e2eaf8',
  '--text2':   '#94a3b8',
  '--muted':   '#475569',
}
const LIGHT = {
  '--bg':      '#f0f7ff',
  '--bg2':     '#e0eefa',
  '--bg3':     '#cce3f5',
  '--surface': '#ffffff',
  '--border':  'rgba(3,105,161,0.2)',
  '--accent':  '#0369a1',
  '--accent2': '#4f46e5',
  '--accent3': '#db2777',
  '--text':    '#0f172a',
  '--text2':   '#475569',
  '--muted':   '#94a3b8',
}

function PageFallback() {
  return (
    <div className="flex items-center justify-center min-h-[60vh]">
      <div className="flex flex-col items-center gap-4">
        <div className="w-10 h-10 rounded-full border-2 border-[var(--bg3)] border-t-[var(--accent)] animate-spin" />
        <p className="text-[var(--text2)] text-sm font-mono">Loading…</p>
      </div>
    </div>
  )
}

function NavBar({ dark, setDark }) {
  const [scrolled, setScrolled] = useState(false)
  useEffect(() => {
    const h = () => setScrolled(window.scrollY > 8)
    window.addEventListener('scroll', h)
    return () => window.removeEventListener('scroll', h)
  }, [])

  return (
    <nav className={`fixed top-0 left-0 right-0 z-50 flex items-center justify-between px-6 h-14
      transition-all duration-300
      ${scrolled ? 'backdrop-blur-xl border-b border-[var(--border)]' : ''}
    `}
    style={{ background: scrolled ? (dark ? 'rgba(5,13,26,0.88)' : 'rgba(240,247,255,0.88)') : 'transparent' }}>
      {/* Logo */}
      <div className="flex items-center gap-2">
        <div className="relative w-7 h-7">
          <div className="absolute inset-0 rounded-full border-2 border-[var(--accent)] animate-spin" style={{ animationDuration: '8s' }} />
          <div className="absolute inset-1.5 rounded-full border border-[var(--accent2)]" />
          <div className="absolute inset-[9px] rounded-full bg-[var(--accent)]" />
        </div>
        <span className="font-bold tracking-tight text-[var(--text)] text-base">
          Onco<span className="text-[var(--accent)]">Vision</span>
        </span>
        <span className="text-[10px] font-mono text-[var(--muted)] border border-[var(--border)] px-1.5 py-0.5 rounded">
          QCNN v2
        </span>
      </div>

      {/* Nav links */}
      <div className="flex items-center gap-1">
        {NAV.map(({ to, icon: Icon, label }) => (
          <NavLink key={to} to={to} end={to === '/'}>
            {({ isActive }) => (
              <span className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium
                transition-all duration-200 cursor-pointer
                ${isActive
                  ? 'bg-[var(--accent)] text-[#050d1a]'
                  : 'text-[var(--text2)] hover:text-[var(--text)] hover:bg-white/5'
                }`}>
                <Icon size={13} />
                {label}
              </span>
            )}
          </NavLink>
        ))}
        <button
          onClick={() => setDark(d => !d)}
          className="ml-2 p-2 rounded-lg border border-[var(--border)] text-[var(--text2)]
            hover:text-[var(--text)] hover:border-[var(--accent)] transition-all"
        >
          {dark ? <Sun size={14} /> : <Moon size={14} />}
        </button>
      </div>
    </nav>
  )
}

function AnimatedRoutes() {
  const location = useLocation()
  return (
    <AnimatePresence mode="wait">
      <motion.div
        key={location.pathname}
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -10 }}
        transition={{ duration: 0.25 }}
      >
        <Suspense fallback={<PageFallback />}>
          <Routes location={location}>
            <Route path="/"           element={<Home />} />
            <Route path="/detect"     element={<DetectPage />} />
            <Route path="/dashboard"  element={<Dashboard />} />
            <Route path="/simulation" element={<Simulation />} />
            <Route path="/about"      element={<About />} />
          </Routes>
        </Suspense>
      </motion.div>
    </AnimatePresence>
  )
}

export default function App() {
  const [dark, setDark] = useState(true)

  useEffect(() => {
    const theme = dark ? DARK : LIGHT
    const root  = document.documentElement
    Object.entries(theme).forEach(([k, v]) => root.style.setProperty(k, v))
    document.body.style.background = theme['--bg']
    document.body.style.color      = theme['--text']
  }, [dark])

  return (
    <BrowserRouter>
      <div style={{ background: 'var(--bg)', color: 'var(--text)', minHeight: '100vh' }}>
        <NavBar dark={dark} setDark={setDark} />
        <div className="pt-14">
          <AnimatedRoutes />
        </div>
      </div>
    </BrowserRouter>
  )
}
