import { useState, useRef, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import axios from 'axios'
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer } from 'recharts'
import { AlertTriangle, CheckCircle, Activity, Zap } from 'lucide-react'
import FileUploader from '../components/FileUploader.jsx'
import QuantumCircuitViewer from '../components/QuantumCircuitViewer.jsx'

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

const CLASS_COLORS = {
  benign:    '#22c55e',
  malignant: '#ef4444',
  normal:    '#38bdf8',
}

const PIPELINE_STAGES = [
  { label: 'Loading image',              duration: 250 },
  { label: 'Applying CLAHE + denoise',   duration: 300 },
  { label: 'Running quantum circuit',    duration: 400 },
  { label: 'Computing edge detection',   duration: 250 },
]

export default function DetectPage() {
  const [file,        setFile]        = useState(null)
  const [preview,     setPreview]     = useState(null)
  const [mode,        setMode]        = useState('fast')
  const [loading,     setLoading]     = useState(false)
  const [stageIdx,    setStageIdx]    = useState(-1)
  const [result,      setResult]      = useState(null)
  const [error,       setError]       = useState(null)

  const handleFile = useCallback((f) => {
    setFile(f)
    setResult(null)
    setError(null)
    const reader = new FileReader()
    reader.onload = (e) => setPreview(e.target.result)
    reader.readAsDataURL(f)
  }, [])

  const handleClear = () => {
    setFile(null); setPreview(null)
    setResult(null); setError(null)
  }

  const analyse = async () => {
    if (!file) return
    setLoading(true); setError(null); setResult(null); setStageIdx(0)

    // Animate pipeline stages
    for (let i = 0; i < PIPELINE_STAGES.length; i++) {
      setStageIdx(i)
      await new Promise(r => setTimeout(r, PIPELINE_STAGES[i].duration))
    }

    try {
      const fd = new FormData()
      fd.append('file', file)
      fd.append('mode', mode)
      const res = await axios.post(`${API}/predict`, fd)
      setResult(res.data)

      // Save to recent predictions in localStorage
      const recent = JSON.parse(localStorage.getItem('recent_predictions') || '[]')
      recent.unshift({
        filename:   file.name,
        label:      res.data.label,
        confidence: res.data.confidence,
        time:       new Date().toISOString(),
      })
      localStorage.setItem('recent_predictions', JSON.stringify(recent.slice(0, 8)))
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Prediction failed')
    } finally {
      setLoading(false); setStageIdx(-1)
    }
  }

  const riskColor = result
    ? result.label === 'malignant' ? '#ef4444'
    : result.label === 'normal'   ? '#38bdf8'
    : '#22c55e'
    : null

  const pieData = result
    ? result.probabilities.map((p, i) => ({
        name:  ['Benign', 'Malignant', 'Normal'][i],
        value: Math.round(p * 1000) / 10,
      }))
    : []

  return (
    <div className="max-w-5xl mx-auto px-6 pb-20">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-[var(--text)] mb-2">Image Detection</h1>
        <p className="text-[var(--text2)]">Upload a breast ultrasound image for quantum-enhanced classification</p>
      </div>

      <div className="grid grid-cols-2 gap-6 mb-6">
        {/* Left: uploader + controls */}
        <div className="space-y-4">
          <FileUploader onFileSelect={handleFile} preview={preview} onClear={handleClear} />

          {/* Mode selector */}
          <div className="flex gap-2">
            {['fast', 'accurate'].map(m => (
              <button key={m} onClick={() => setMode(m)}
                className={`flex-1 py-2 px-3 rounded-lg text-sm font-medium border transition-all
                  ${mode === m
                    ? 'bg-[var(--accent)] text-[#050d1a] border-[var(--accent)]'
                    : 'bg-[var(--bg2)] text-[var(--text2)] border-[var(--border)] hover:border-[var(--accent)]/50'
                  }`}>
                {m === 'fast' ? '⚡ Fast' : '🔬 Accurate'}
              </button>
            ))}
          </div>
          <p className="text-xs text-[var(--muted)]">
            {mode === 'fast'
              ? 'Classical Sobel edge detection (instant)'
              : 'Quantum Sobel edge detection (slower, uses PennyLane)'}
          </p>

          <button
            onClick={analyse}
            disabled={!file || loading}
            className={`w-full py-3 rounded-lg font-semibold text-sm transition-all
              ${file && !loading
                ? 'bg-[var(--accent)] text-[#050d1a] hover:opacity-90 shadow-lg shadow-[var(--accent)]/20'
                : 'bg-[var(--bg3)] text-[var(--muted)] cursor-not-allowed'}`}
          >
            {loading ? 'Analysing…' : 'Run Analysis'}
          </button>

          {/* Pipeline animation */}
          <AnimatePresence>
            {loading && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: 'auto' }}
                exit={{ opacity: 0, height: 0 }}
                className="rounded-xl bg-[var(--bg2)] border border-[var(--border)] p-4 space-y-2"
              >
                {PIPELINE_STAGES.map((stage, i) => (
                  <div key={i} className="flex items-center gap-3">
                    <div className={`w-2 h-2 rounded-full flex-shrink-0 transition-colors
                      ${i < stageIdx ? 'bg-[var(--accent)]'
                      : i === stageIdx ? 'bg-[var(--accent)] animate-pulse'
                      : 'bg-[var(--muted)]'}`} />
                    <span className={`text-xs ${i <= stageIdx ? 'text-[var(--text)]' : 'text-[var(--muted)]'}`}>
                      {stage.label}
                    </span>
                  </div>
                ))}
              </motion.div>
            )}
          </AnimatePresence>

          {error && (
            <div className="p-3 rounded-xl bg-red-500/10 border border-red-500/30 text-red-400 text-sm flex gap-2">
              <AlertTriangle size={16} className="flex-shrink-0 mt-0.5" />
              {error}
            </div>
          )}
        </div>

        {/* Right: result */}
        <div>
          <AnimatePresence mode="wait">
            {result ? (
              <motion.div
                key="result"
                initial={{ opacity: 0, y: 16 }}
                animate={{ opacity: 1, y: 0 }}
                className="rounded-xl bg-[var(--bg2)] border border-[var(--border)] p-5 space-y-5 h-full"
              >
                {/* Prediction header */}
                <div className="flex justify-between items-start">
                  <div>
                    <div className="text-xs text-[var(--text2)] uppercase tracking-wider mb-1">Prediction</div>
                    <div className="text-2xl font-bold capitalize" style={{ color: riskColor }}>
                      {result.label}
                    </div>
                    <div className="flex items-center gap-2 mt-2">
                      {result.label === 'malignant'
                        ? <AlertTriangle size={14} className="text-red-400" />
                        : <CheckCircle size={14} className="text-green-400" />}
                      <span className="text-sm text-[var(--text2)]">
                        {result.label === 'malignant' ? 'High risk — consult specialist'
                        : result.label === 'benign'   ? 'Non-cancerous — monitor advised'
                        : 'No abnormality detected'}
                      </span>
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-3xl font-bold font-mono" style={{ color: riskColor }}>
                      {(result.confidence * 100).toFixed(1)}%
                    </div>
                    <div className="text-xs text-[var(--text2)] uppercase tracking-wider">Confidence</div>
                  </div>
                </div>

                {/* Probability bars */}
                {['benign', 'malignant', 'normal'].map((cls, i) => {
                  const prob = result.probabilities[i]
                  return (
                    <div key={cls}>
                      <div className="flex justify-between mb-1.5">
                        <span className="text-sm capitalize text-[var(--text2)]">{cls}</span>
                        <span className="text-sm font-mono text-[var(--text)]">{(prob * 100).toFixed(1)}%</span>
                      </div>
                      <div className="h-2 rounded-full bg-[var(--bg3)] overflow-hidden">
                        <motion.div
                          initial={{ width: 0 }}
                          animate={{ width: `${prob * 100}%` }}
                          transition={{ duration: 0.8, ease: [0.4,0,0.2,1] }}
                          className="h-full rounded-full"
                          style={{ background: CLASS_COLORS[cls] }}
                        />
                      </div>
                    </div>
                  )
                })}

                {/* Pie chart */}
                <div style={{ height: 140 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie data={pieData} cx="50%" cy="50%" innerRadius={35} outerRadius={55}
                        dataKey="value" paddingAngle={3}>
                        {pieData.map((_, i) => (
                          <Cell key={i} fill={Object.values(CLASS_COLORS)[i]} />
                        ))}
                      </Pie>
                      <Tooltip formatter={(v) => `${v}%`} contentStyle={{ background: 'var(--bg2)', border: '1px solid var(--border)', borderRadius: 8 }} />
                    </PieChart>
                  </ResponsiveContainer>
                </div>

                <div className="text-xs text-[var(--muted)] text-right">
                  ⏱ {result.processing_time_ms}ms · {result.from_cache ? 'cached' : 'fresh'}
                </div>
              </motion.div>
            ) : (
              <motion.div key="empty"
                className="rounded-xl bg-[var(--bg2)] border border-[var(--border)] p-5
                  flex items-center justify-center h-full min-h-[300px] text-[var(--muted)]"
              >
                <div className="text-center">
                  <Activity size={32} className="mx-auto mb-3 opacity-30" />
                  <p className="text-sm">Results appear here after analysis</p>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>

      {/* Edge detection images */}
      {result?.edge_image_b64 && (
        <motion.div
          initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}
          className="rounded-xl bg-[var(--bg2)] border border-[var(--border)] p-5 mb-6"
        >
          <h3 className="font-semibold text-[var(--text)] mb-4 flex items-center gap-2">
            <Zap size={16} className="text-[var(--accent)]" />
            Edge Detection
            <span className="text-xs font-mono text-[var(--muted)] border border-[var(--border)] px-2 py-0.5 rounded">
              {result.edge_mode === 'accurate' ? 'quantum sobel' : 'classical sobel'}
            </span>
          </h3>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <p className="text-xs text-[var(--text2)] mb-2">Original</p>
              <img src={preview} alt="original" className="rounded-lg w-full object-contain max-h-48" />
            </div>
            <div>
              <p className="text-xs text-[var(--text2)] mb-2">Edge Map</p>
              <img
                src={`data:image/png;base64,${result.edge_image_b64}`}
                alt="edges"
                className="rounded-lg w-full object-contain max-h-48"
                style={{ filter: 'invert(1) hue-rotate(180deg)' }}
              />
            </div>
          </div>
        </motion.div>
      )}

      {/* Quantum circuit viewer */}
      {result?.quantum_circuit_info && (
        <motion.div
          initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="rounded-xl bg-[var(--bg2)] border border-[var(--border)] p-5"
        >
          <h3 className="font-semibold text-[var(--text)] mb-4">Quantum Circuit</h3>
          <QuantumCircuitViewer
            circuitInfo={result.quantum_circuit_info}
            blochStates={result.probabilities?.map((p, i) => ({
              theta: Math.acos(Math.max(-1, Math.min(1, p * 2 - 1))),
              phi:   i * Math.PI / 2,
            }))}
          />
        </motion.div>
      )}
    </div>
  )
}
