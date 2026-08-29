import { useState, useRef, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import axios from 'axios'
import { FlaskConical, Zap, BarChart2, Upload } from 'lucide-react'
import QuantumCircuitViewer from '../components/QuantumCircuitViewer.jsx'

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

const TABS = [
  { id: 'circuit',  label: 'Quantum Circuit',  icon: Zap         },
  { id: 'pipeline', label: 'Full Pipeline',     icon: FlaskConical },
  { id: 'demo',     label: 'Visual Demo',       icon: BarChart2   },
]

// ── Tab 1: Quantum Circuit interactive sliders ──────────────────────────────
function CircuitTab() {
  const [pixels, setPixels]   = useState([0.5, 0.3, 0.7, 0.2])
  const [result, setResult]   = useState(null)
  const [loading, setLoading] = useState(false)
  const fileRef = useRef()

  const blochStates = pixels.map((p, i) => ({
    theta: p * Math.PI,
    phi:   i * Math.PI / 2,
  }))

  const runPredict = async () => {
    if (!fileRef.current?.files[0]) return
    setLoading(true)
    try {
      const fd = new FormData()
      fd.append('file', fileRef.current.files[0])
      fd.append('mode', 'fast')
      const res = await axios.post(`${API}/predict`, fd)
      setResult(res.data)
    } catch (e) {
      console.error(e)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="p-5 rounded-xl bg-[var(--bg2)] border border-[var(--border)]">
        <h3 className="font-semibold text-[var(--text)] mb-1">Pixel → Qubit Encoding</h3>
        <p className="text-sm text-[var(--text2)] mb-5">
          Drag sliders to simulate how pixel intensities map to RY rotation angles on 4 qubits.
        </p>
        <div className="grid grid-cols-2 gap-4 mb-6">
          {pixels.map((val, i) => (
            <div key={i}>
              <div className="flex justify-between mb-1.5">
                <span className="text-xs font-mono text-[var(--text2)]">q{i} pixel</span>
                <span className="text-xs font-mono text-[var(--accent)]">
                  {val.toFixed(2)} → RY({(val * Math.PI).toFixed(2)} rad)
                </span>
              </div>
              <input
                type="range" min={0} max={1} step={0.01} value={val}
                onChange={e => {
                  const updated = [...pixels]
                  updated[i] = parseFloat(e.target.value)
                  setPixels(updated)
                }}
                className="w-full accent-[var(--accent)]"
              />
            </div>
          ))}
        </div>

        <QuantumCircuitViewer
          circuitInfo={{ n_qubits: 4, n_layers: 2, quanv_channels: 4, trainable_params: 24, entanglement_type: 'CNOT Ring' }}
          blochStates={blochStates}
        />
      </div>

      <div className="p-5 rounded-xl bg-[var(--bg2)] border border-[var(--border)]">
        <h3 className="font-semibold text-[var(--text)] mb-4">Live Prediction</h3>
        <div className="flex gap-3 items-center">
          <label className="cursor-pointer px-4 py-2 rounded-lg bg-[var(--bg3)] border border-[var(--border)]
            text-sm text-[var(--text2)] hover:border-[var(--accent)] transition-all">
            Select image
            <input ref={fileRef} type="file" accept="image/*" className="hidden" />
          </label>
          <button
            onClick={runPredict}
            disabled={loading}
            className={`px-4 py-2 rounded-lg text-sm font-medium transition-all
              ${!loading
                ? 'bg-[var(--accent)] text-[#050d1a] hover:opacity-90'
                : 'bg-[var(--bg3)] text-[var(--muted)] cursor-not-allowed'}`}
          >
            {loading ? 'Running…' : 'Run Live Predict'}
          </button>
        </div>

        {result && (
          <motion.div
            initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}
            className="mt-4 p-4 rounded-lg bg-[var(--bg3)] border border-[var(--border)]"
          >
            <div className="flex justify-between items-center">
              <span className="font-semibold capitalize text-[var(--text)]">{result.label}</span>
              <span className="font-mono text-[var(--accent)]">
                {(result.confidence * 100).toFixed(1)}%
              </span>
            </div>
            <div className="flex gap-3 mt-2">
              {['benign','malignant','normal'].map((cls, i) => (
                <div key={cls} className="text-xs text-[var(--text2)]">
                  {cls}: <span className="font-mono text-[var(--text)]">
                    {(result.probabilities[i] * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          </motion.div>
        )}
      </div>
    </div>
  )
}

// ── Tab 2: Full Pipeline SSE streaming ──────────────────────────────────────
const PIPELINE_STEPS = [
  { key: 'upload',       label: 'Upload ZIP',             icon: '📦' },
  { key: 'preprocessing',label: 'Preprocessing images',   icon: '🔧' },
  { key: 'inference',    label: 'QCNN Inference',         icon: '⚛️' },
  { key: 'completed',    label: 'Results compiled',       icon: '✅' },
]

function PipelineTab() {
  const [zipFile,   setZipFile]   = useState(null)
  const [progress,  setProgress]  = useState(0)
  const [stage,     setStage]     = useState(null)
  const [running,   setRunning]   = useState(false)
  const [summary,   setSummary]   = useState(null)
  const [error,     setError]     = useState(null)

  const run = async () => {
    if (!zipFile) return
    setRunning(true); setProgress(0); setSummary(null); setError(null); setStage('upload')

    try {
      const fd = new FormData()
      fd.append('file', zipFile)

      // Use fetch + ReadableStream for SSE (axios doesn't handle SSE well)
      const response = await fetch(`${API}/pipeline_run_sse`, {
        method: 'POST',
        body:   fd,
      })

      const reader = response.body.getReader()
      const decoder = new TextDecoder()

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        const text = decoder.decode(value)
        const lines = text.split('\n').filter(l => l.startsWith('data:'))

        for (const line of lines) {
          try {
            const data = JSON.parse(line.slice(5))
            if (data.progress !== undefined) setProgress(data.progress)
            if (data.stage)                 setStage(data.stage)
            if (data.status === 'completed') {
              setSummary(data)
              setProgress(100)
              setStage('completed')
            }
          } catch {}
        }
      }
    } catch (e) {
      setError(e.message)
    } finally {
      setRunning(false)
    }
  }

  const activeStepIdx = PIPELINE_STEPS.findIndex(s => s.key === stage)

  return (
    <div className="space-y-6">
      <div className="p-5 rounded-xl bg-[var(--bg2)] border border-[var(--border)]">
        <h3 className="font-semibold text-[var(--text)] mb-4">Upload & Process ZIP</h3>

        <div className="flex gap-3 items-center mb-5 flex-wrap">
          <label className="cursor-pointer px-4 py-2 rounded-lg bg-[var(--bg3)] border border-[var(--border)]
            text-sm text-[var(--text2)] hover:border-[var(--accent)] transition-all">
            {zipFile ? zipFile.name : 'Select ZIP archive'}
            <input type="file" accept=".zip" className="hidden"
              onChange={e => { setZipFile(e.target.files[0]); setSummary(null) }} />
          </label>
          <button
            onClick={run}
            disabled={!zipFile || running}
            className={`px-4 py-2 rounded-lg text-sm font-medium transition-all
              ${zipFile && !running
                ? 'bg-[var(--accent)] text-[#050d1a] hover:opacity-90'
                : 'bg-[var(--bg3)] text-[var(--muted)] cursor-not-allowed'}`}
          >
            {running ? 'Running…' : 'Run Pipeline'}
          </button>
        </div>

        {/* Pipeline steps */}
        <div className="relative flex flex-col gap-4 pl-8">
          <div className="absolute left-3 top-3 bottom-3 w-0.5 bg-[var(--bg3)]" />
          {PIPELINE_STEPS.map((step, i) => {
            const done    = i < activeStepIdx || stage === 'completed'
            const active  = step.key === stage && stage !== 'completed'
            return (
              <div key={step.key} className="relative flex items-center gap-3">
                <div className={`absolute -left-5 w-4 h-4 rounded-full border-2 transition-all
                  ${done   ? 'border-[var(--accent)] bg-[var(--accent)]'
                  : active ? 'border-[var(--accent)] bg-[var(--bg)] animate-pulse'
                  :          'border-[var(--muted)]  bg-[var(--bg)]'}`} />
                <span className="text-base">{step.icon}</span>
                <span className={`text-sm ${done || active ? 'text-[var(--text)]' : 'text-[var(--muted)]'}`}>
                  {step.label}
                </span>
              </div>
            )
          })}
        </div>

        {/* Progress bar */}
        {(running || progress > 0) && (
          <div className="mt-5">
            <div className="flex justify-between text-xs text-[var(--text2)] mb-1.5">
              <span>{stage || 'Processing'}</span>
              <span className="font-mono">{Math.floor(progress)}%</span>
            </div>
            <div className="h-2 bg-[var(--bg3)] rounded-full overflow-hidden">
              <motion.div
                className="h-full rounded-full bg-[var(--accent)]"
                animate={{ width: `${progress}%` }}
                transition={{ ease: 'easeOut', duration: 0.3 }}
              />
            </div>
          </div>
        )}

        {error && (
          <p className="mt-3 text-sm text-red-400 bg-red-500/10 border border-red-500/30 rounded-lg p-3">
            {error}
          </p>
        )}
      </div>

      {/* Summary */}
      <AnimatePresence>
        {summary && (
          <motion.div
            initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}
            className="space-y-4"
          >
            <div className="grid grid-cols-4 gap-4">
              {[
                { label: 'Total Images',   value: summary.total,               color: 'var(--accent)'  },
                { label: 'Benign',         value: summary.counts?.benign    || 0, color: '#22c55e'      },
                { label: 'Malignant',      value: summary.counts?.malignant || 0, color: '#ef4444'      },
                { label: 'Normal',         value: summary.counts?.normal    || 0, color: '#38bdf8'      },
              ].map(({ label, value, color }) => (
                <div key={label} className="p-4 rounded-xl bg-[var(--bg2)] border border-[var(--border)] text-center">
                  <div className="text-2xl font-bold font-mono mb-1" style={{ color }}>{value}</div>
                  <div className="text-xs text-[var(--text2)] uppercase tracking-wider">{label}</div>
                </div>
              ))}
            </div>

            <div className="p-4 rounded-xl bg-[var(--bg2)] border border-[var(--border)] flex gap-6 text-sm text-[var(--text2)] flex-wrap">
              <span>⏱ Processing: <strong className="text-[var(--text)]">{summary.processing_time}s</strong></span>
              <span>⚠️ High-risk: <strong className="text-red-400">{summary.high_risk_count}</strong></span>
            </div>

            {/* Results table */}
            {summary.predictions?.length > 0 && (
              <div className="rounded-xl bg-[var(--bg2)] border border-[var(--border)] overflow-hidden">
                <table className="w-full text-sm">
                  <thead className="border-b border-[var(--border)]">
                    <tr>
                      {['Filename','Prediction','Confidence'].map(h => (
                        <th key={h} className="p-3 text-left text-xs text-[var(--text2)] uppercase tracking-wider font-medium">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {summary.predictions.slice(0, 12).map((p, i) => (
                      <tr key={i} className="border-b border-[var(--border)] last:border-0">
                        <td className="p-3 font-mono text-xs text-[var(--text2)]">{p.filename}</td>
                        <td className="p-3">
                          <span className="px-2 py-0.5 rounded-full text-xs font-semibold capitalize"
                            style={{
                              background: p.label === 'malignant' ? 'rgba(239,68,68,0.15)'
                                        : p.label === 'normal'    ? 'rgba(56,189,248,0.15)'
                                        :                           'rgba(34,197,94,0.15)',
                              color:      p.label === 'malignant' ? '#ef4444'
                                        : p.label === 'normal'    ? '#38bdf8'
                                        :                           '#22c55e',
                            }}>
                            {p.label}
                          </span>
                        </td>
                        <td className="p-3 font-mono text-xs">{((p.confidence || 0) * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {summary.predictions.length > 12 && (
                  <p className="p-3 text-xs text-[var(--muted)]">
                    Showing 12 of {summary.predictions.length} results
                  </p>
                )}
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

// ── Tab 3: Visual Demo ───────────────────────────────────────────────────────
function DemoTab() {
  const [metrics, setMetrics] = useState(null)

  useState(() => {
    axios.get(`${API}/metrics`).then(r => setMetrics(r.data)).catch(() => {})
  }, [])

  if (!metrics) return (
    <div className="flex items-center justify-center py-20">
      <div className="w-8 h-8 rounded-full border-2 border-[var(--bg3)] border-t-[var(--accent)] animate-spin" />
    </div>
  )

  const maxConf = Math.max(...(metrics.confusion || [[]]).flat())

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-3 gap-4">
        {[
          { label: 'Accuracy', value: `${(metrics.accuracy * 100).toFixed(1)}%`, color: 'var(--accent)' },
          { label: 'F1 Score', value: `${(metrics.f1_macro * 100).toFixed(1)}%`, color: 'var(--accent2)' },
          { label: 'AUC-ROC',  value: metrics.auc_roc?.toFixed(3) || '—',        color: '#f472b6'        },
        ].map(({ label, value, color }) => (
          <div key={label} className="p-5 rounded-xl bg-[var(--bg2)] border border-[var(--border)] text-center">
            <div className="text-3xl font-bold font-mono mb-1" style={{ color }}>{value}</div>
            <div className="text-xs text-[var(--text2)] uppercase tracking-wider">{label}</div>
          </div>
        ))}
      </div>

      {metrics.confusion && (
        <div className="rounded-xl bg-[var(--bg2)] border border-[var(--border)] p-5">
          <p className="text-xs text-[var(--text2)] uppercase tracking-wider mb-4">Confusion Matrix</p>
          <table className="w-full text-sm font-mono border-collapse">
            <thead>
              <tr>
                <th className="p-2 text-[var(--muted)] text-xs text-left">True↓ Pred→</th>
                {metrics.class_names?.map(n => (
                  <th key={n} className="p-2 text-[var(--accent)] text-xs capitalize">{n}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {metrics.confusion.map((row, i) => (
                <tr key={i}>
                  <td className="p-2 text-[var(--accent2)] text-xs capitalize">{metrics.class_names?.[i]}</td>
                  {row.map((v, j) => (
                    <td key={j} className="p-2 text-center rounded"
                      style={{
                        background: `rgba(56,189,248,${(v / maxConf) * 0.45})`,
                        color: i === j ? 'var(--accent)' : 'var(--text)',
                        fontWeight: i === j ? 700 : 400,
                      }}>
                      {v}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

// ── Main Simulation page ─────────────────────────────────────────────────────
export default function Simulation() {
  const [activeTab, setActiveTab] = useState('circuit')

  return (
    <div className="max-w-4xl mx-auto px-6 pb-20">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-[var(--text)] mb-2">Interactive Lab</h1>
        <p className="text-[var(--text2)]">Explore the quantum pipeline, run batch analysis, and inspect model behaviour</p>
      </div>

      {/* Tab bar */}
      <div className="flex gap-2 mb-6 bg-[var(--bg2)] border border-[var(--border)] rounded-xl p-1.5">
        {TABS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => setActiveTab(id)}
            className={`flex-1 flex items-center justify-center gap-2 py-2 px-3 rounded-lg text-sm font-medium
              transition-all ${activeTab === id
                ? 'bg-[var(--accent)] text-[#050d1a]'
                : 'text-[var(--text2)] hover:text-[var(--text)]'}`}
          >
            <Icon size={14} /> {label}
          </button>
        ))}
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={activeTab}
          initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0 }} transition={{ duration: 0.2 }}
        >
          {activeTab === 'circuit'  && <CircuitTab />}
          {activeTab === 'pipeline' && <PipelineTab />}
          {activeTab === 'demo'     && <DemoTab />}
        </motion.div>
      </AnimatePresence>
    </div>
  )
}
