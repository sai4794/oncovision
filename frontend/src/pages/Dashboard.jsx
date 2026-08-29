import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Legend,
  RadarChart, Radar, PolarGrid, PolarAngleAxis,
} from 'recharts'
import axios from 'axios'
import { Upload, Download, AlertCircle } from 'lucide-react'

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

const COLORS = {
  benign:    '#22c55e',
  malignant: '#ef4444',
  normal:    '#38bdf8',
  train:     '#38bdf8',
  val:       '#818cf8',
}

function MetricCard({ label, value, color, decimals = 3 }) {
  const display = typeof value === 'number'
    ? value < 1.5 ? (value * 100).toFixed(1) + '%' : value.toFixed(decimals)
    : value
  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      className="p-5 rounded-xl bg-[var(--bg2)] border border-[var(--border)] text-center
        hover:border-[var(--accent)] transition-all group"
    >
      <div className="text-3xl font-bold font-mono mb-1 group-hover:scale-105 transition-transform"
        style={{ color: color || 'var(--accent)' }}>
        {display}
      </div>
      <div className="text-xs text-[var(--text2)] uppercase tracking-wider">{label}</div>
    </motion.div>
  )
}

function ConfusionMatrix({ matrix, classNames }) {
  if (!matrix || !classNames) return null
  const flat   = matrix.flat()
  const maxVal = Math.max(...flat)
  return (
    <div>
      <p className="text-xs text-[var(--text2)] uppercase tracking-wider mb-3">Confusion Matrix</p>
      <div className="overflow-x-auto">
        <table className="w-full text-sm font-mono border-collapse">
          <thead>
            <tr>
              <th className="p-2 text-[var(--muted)] text-xs text-left">True↓ Pred→</th>
              {classNames.map(n => (
                <th key={n} className="p-2 text-[var(--accent)] text-xs capitalize">{n}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={i}>
                <td className="p-2 text-[var(--accent2)] text-xs capitalize">{classNames[i]}</td>
                {row.map((v, j) => (
                  <td key={j} className="p-2 text-center rounded"
                    style={{
                      background: `rgba(56,189,248,${(v / maxVal) * 0.45})`,
                      color:      i === j ? 'var(--accent)' : 'var(--text)',
                      fontWeight: i === j ? 700 : 400,
                    }}>
                    {v.toLocaleString()}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function TrainingChart({ trainAcc, valAcc }) {
  if (!trainAcc?.length) return null
  const data = trainAcc.map((v, i) => ({
    epoch: i + 1,
    Train: +(v * 100).toFixed(1),
    Val:   +((valAcc?.[i] || 0) * 100).toFixed(1),
  }))
  return (
    <div>
      <p className="text-xs text-[var(--text2)] uppercase tracking-wider mb-3">Accuracy over Epochs</p>
      <ResponsiveContainer width="100%" height={180}>
        <LineChart data={data}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--bg3)" />
          <XAxis dataKey="epoch" stroke="var(--muted)" tick={{ fontSize: 10 }} />
          <YAxis domain={[0, 100]} stroke="var(--muted)" tick={{ fontSize: 10 }}
            tickFormatter={v => `${v}%`} />
          <Tooltip
            contentStyle={{ background: 'var(--bg2)', border: '1px solid var(--border)', borderRadius: 8 }}
            formatter={(v) => [`${v}%`]}
          />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <Line type="monotone" dataKey="Train" stroke={COLORS.train} strokeWidth={2} dot={false} />
          <Line type="monotone" dataKey="Val"   stroke={COLORS.val}   strokeWidth={2} dot={false} strokeDasharray="5 3" />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

function PerClassChart({ perClass }) {
  if (!perClass?.length) return null
  const data = perClass.map(c => ({
    class:     c.name,
    Precision: +(c.precision * 100).toFixed(1),
    Recall:    +(c.recall    * 100).toFixed(1),
    F1:        +(c.f1        * 100).toFixed(1),
  }))
  return (
    <div>
      <p className="text-xs text-[var(--text2)] uppercase tracking-wider mb-3">Per-Class Performance</p>
      <ResponsiveContainer width="100%" height={180}>
        <BarChart data={data} barCategoryGap="30%">
          <CartesianGrid strokeDasharray="3 3" stroke="var(--bg3)" />
          <XAxis dataKey="class" stroke="var(--muted)" tick={{ fontSize: 10 }} />
          <YAxis domain={[0, 100]} stroke="var(--muted)" tick={{ fontSize: 10 }}
            tickFormatter={v => `${v}%`} />
          <Tooltip
            contentStyle={{ background: 'var(--bg2)', border: '1px solid var(--border)', borderRadius: 8 }}
            formatter={(v) => [`${v}%`]}
          />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <Bar dataKey="Precision" fill="#38bdf8" radius={[4,4,0,0]} />
          <Bar dataKey="Recall"    fill="#818cf8" radius={[4,4,0,0]} />
          <Bar dataKey="F1"        fill="#f472b6" radius={[4,4,0,0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

function RadarMetrics({ metrics }) {
  const data = [
    { metric: 'Accuracy',  value: +(metrics.accuracy * 100).toFixed(1) },
    { metric: 'F1',        value: +(metrics.f1_macro * 100).toFixed(1) },
    { metric: 'AUC',       value: metrics.auc_roc ? +(metrics.auc_roc * 100).toFixed(1) : 0 },
    { metric: 'MCC',       value: metrics.mcc     ? +((metrics.mcc + 1) / 2 * 100).toFixed(1) : 0 },
    { metric: 'Kappa',     value: metrics.kappa   ? +((metrics.kappa + 1) / 2 * 100).toFixed(1) : 0 },
  ]
  return (
    <div>
      <p className="text-xs text-[var(--text2)] uppercase tracking-wider mb-3">Metric Radar</p>
      <ResponsiveContainer width="100%" height={200}>
        <RadarChart data={data}>
          <PolarGrid stroke="var(--bg3)" />
          <PolarAngleAxis dataKey="metric" tick={{ fontSize: 10, fill: 'var(--text2)' }} />
          <Radar name="Model" dataKey="value" stroke="#38bdf8" fill="#38bdf8" fillOpacity={0.15} strokeWidth={2} />
          <Tooltip
            contentStyle={{ background: 'var(--bg2)', border: '1px solid var(--border)', borderRadius: 8 }}
            formatter={v => [`${v}%`]}
          />
        </RadarChart>
      </ResponsiveContainer>
    </div>
  )
}

function BatchSection() {
  const [zipFile,  setZipFile]  = useState(null)
  const [loading,  setLoading]  = useState(false)
  const [csvUrl,   setCsvUrl]   = useState(null)

  const handleZip = (e) => {
    setZipFile(e.target.files[0])
    setCsvUrl(null)
  }

  const runBatch = async () => {
    if (!zipFile) return
    setLoading(true)
    try {
      const fd = new FormData()
      fd.append('file', zipFile)
      const res = await axios.post(`${API}/batch_predict`, fd, { responseType: 'blob' })
      const url = URL.createObjectURL(res.data)
      setCsvUrl(url)
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="rounded-xl bg-[var(--bg2)] border border-[var(--border)] p-5">
      <h3 className="font-semibold text-[var(--text)] mb-4 flex items-center gap-2">
        <Upload size={16} className="text-[var(--accent)]" />
        Batch Prediction
      </h3>
      <div className="flex gap-3 items-center flex-wrap">
        <label className="cursor-pointer px-4 py-2 rounded-lg bg-[var(--bg3)] border border-[var(--border)]
          text-sm text-[var(--text2)] hover:border-[var(--accent)] transition-all">
          {zipFile ? zipFile.name : 'Select ZIP archive'}
          <input type="file" accept=".zip" className="hidden" onChange={handleZip} />
        </label>
        <button
          onClick={runBatch}
          disabled={!zipFile || loading}
          className={`px-4 py-2 rounded-lg text-sm font-medium transition-all
            ${zipFile && !loading
              ? 'bg-[var(--accent)] text-[#050d1a] hover:opacity-90'
              : 'bg-[var(--bg3)] text-[var(--muted)] cursor-not-allowed'}`}
        >
          {loading ? 'Processing…' : 'Run Batch'}
        </button>
        {csvUrl && (
          <a href={csvUrl} download="predictions.csv"
            className="flex items-center gap-2 px-4 py-2 rounded-lg bg-green-500/10 border border-green-500/30
              text-green-400 text-sm hover:bg-green-500/20 transition-all">
            <Download size={14} /> Download CSV
          </a>
        )}
      </div>
    </div>
  )
}

export default function Dashboard() {
  const [metrics, setMetrics] = useState(null)
  const [loading, setLoading] = useState(true)
  const [err,     setErr]     = useState(null)

  useEffect(() => {
    axios.get(`${API}/metrics`)
      .then(r => { setMetrics(r.data); setLoading(false) })
      .catch(e => { setErr(e.message); setLoading(false) })
  }, [])

  if (loading) return (
    <div className="flex items-center justify-center min-h-[60vh]">
      <div className="w-10 h-10 rounded-full border-2 border-[var(--bg3)] border-t-[var(--accent)] animate-spin" />
    </div>
  )

  if (err) return (
    <div className="max-w-xl mx-auto px-6 pt-16">
      <div className="p-5 rounded-xl bg-red-500/10 border border-red-500/30 flex gap-3 text-red-400">
        <AlertCircle size={18} className="flex-shrink-0 mt-0.5" />
        <div>
          <p className="font-semibold mb-1">Could not load metrics</p>
          <p className="text-sm">{err}. Make sure the backend is running on port 8000.</p>
        </div>
      </div>
    </div>
  )

  return (
    <div className="max-w-5xl mx-auto px-6 pb-20">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-[var(--text)] mb-2">Model Dashboard</h1>
        <p className="text-[var(--text2)]">Performance metrics from the trained QCNN</p>
      </div>

      {/* Top metric cards */}
      <div className="grid grid-cols-5 gap-4 mb-8">
        <MetricCard label="Accuracy"  value={metrics.accuracy}  color="var(--accent)"  />
        <MetricCard label="F1 Macro"  value={metrics.f1_macro}  color="var(--accent2)" />
        <MetricCard label="AUC-ROC"   value={metrics.auc_roc}   color="#f472b6" />
        <MetricCard label="MCC"       value={metrics.mcc}       color="#34d399" />
        <MetricCard label="Kappa"     value={metrics.kappa}     color="#fbbf24" />
      </div>

      {/* Confusion + Training curves */}
      <div className="grid grid-cols-2 gap-6 mb-6">
        <div className="rounded-xl bg-[var(--bg2)] border border-[var(--border)] p-5">
          <ConfusionMatrix matrix={metrics.confusion} classNames={metrics.class_names} />
        </div>
        <div className="rounded-xl bg-[var(--bg2)] border border-[var(--border)] p-5">
          <TrainingChart trainAcc={metrics.train_acc} valAcc={metrics.val_acc} />
        </div>
      </div>

      {/* Per-class bar + radar */}
      <div className="grid grid-cols-2 gap-6 mb-6">
        <div className="rounded-xl bg-[var(--bg2)] border border-[var(--border)] p-5">
          <PerClassChart perClass={metrics.per_class} />
        </div>
        <div className="rounded-xl bg-[var(--bg2)] border border-[var(--border)] p-5">
          <RadarMetrics metrics={metrics} />
        </div>
      </div>

      {/* Batch */}
      <BatchSection />
    </div>
  )
}
