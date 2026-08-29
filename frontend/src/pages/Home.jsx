import { useNavigate } from 'react-router-dom'
import { motion } from 'framer-motion'
import { Zap, Brain, Eye, BarChart2, ArrowRight, Shield } from 'lucide-react'

const FEATURES = [
  { icon: Brain,    title: 'Hybrid Intelligence',    desc: 'EfficientNet-B0 backbone combined with a 4-qubit variational quantum circuit for superior feature extraction.' },
  { icon: Eye,      title: 'Image Enhancement',      desc: 'CLAHE, bilateral filtering, and artifact removal optimised specifically for breast ultrasound characteristics.' },
  { icon: Zap,      title: 'Quantum Edge Detection', desc: 'PennyLane quantum circuits compute image gradients via qubit entanglement, shown alongside predictions.' },
  { icon: BarChart2,title: 'Visual Analytics',       desc: 'ROC curves, confusion matrix, training history, and per-class performance metrics in real time.' },
  { icon: Shield,   title: '3-Class Detection',      desc: 'Classifies tissue as Benign, Malignant, or Normal with confidence scores and risk indicators.' },
  { icon: ArrowRight,title:'Batch Processing',       desc: 'Upload ZIP archives for bulk analysis with SSE real-time progress streaming and CSV export.' },
]

const STATS = [
  { value: '~780',   label: 'BUSI Images'       },
  { value: '4',      label: 'Qubits'            },
  { value: '78%',    label: 'Ensemble Accuracy' },
  { value: '0.854',  label: 'AUC-ROC'           },
]

export default function Home() {
  const navigate = useNavigate()

  return (
    <div className="max-w-5xl mx-auto px-6 pb-20">
      {/* Hero */}
      <div className="text-center py-20">
        <motion.div
          initial={{ opacity: 0, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-full mb-8
            border border-[var(--border)] bg-[var(--bg2)] text-xs font-mono
            text-[var(--accent)] tracking-widest uppercase"
        >
          <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent)] animate-pulse" />
          Hybrid Quantum-Classical Neural Network
        </motion.div>

        <motion.h1
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="text-5xl font-bold leading-tight tracking-tight mb-6"
          style={{
            background: 'linear-gradient(135deg, var(--text) 40%, var(--accent))',
            WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent',
          }}
        >
          Early Breast Cancer<br />Detection with QCNN
        </motion.h1>

        <motion.p
          initial={{ opacity: 0 }} animate={{ opacity: 1 }}
          transition={{ delay: 0.2 }}
          className="text-[var(--text2)] text-lg max-w-xl mx-auto mb-10 leading-relaxed"
        >
          A quantum-enhanced deep learning system that classifies breast ultrasound
          images into Benign, Malignant, and Normal — powered by EfficientNet-B0
          and PennyLane variational circuits.
        </motion.p>

        <motion.div
          initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 }}
          className="flex gap-3 justify-center flex-wrap"
        >
          <button
            onClick={() => navigate('/detect')}
            className="px-6 py-3 rounded-lg font-semibold text-[#050d1a] bg-[var(--accent)]
              hover:opacity-90 transition-all shadow-lg shadow-[var(--accent)]/20 flex items-center gap-2"
          >
            Start Detection <ArrowRight size={16} />
          </button>
          <button
            onClick={() => navigate('/dashboard')}
            className="px-6 py-3 rounded-lg font-semibold border border-[var(--border)]
              text-[var(--text)] hover:border-[var(--accent)] hover:bg-[var(--bg2)] transition-all"
          >
            View Metrics
          </button>
        </motion.div>
      </div>

      {/* Stats */}
      <motion.div
        initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.4 }}
        className="grid grid-cols-4 gap-4 mb-16"
      >
        {STATS.map(({ value, label }) => (
          <div key={label} className="text-center p-5 rounded-xl bg-[var(--bg2)] border border-[var(--border)]">
            <div className="text-3xl font-bold font-mono text-[var(--accent)] mb-1">{value}</div>
            <div className="text-xs text-[var(--text2)] uppercase tracking-wider">{label}</div>
          </div>
        ))}
      </motion.div>

      {/* Features */}
      <h2 className="text-2xl font-bold mb-6 text-[var(--text)]">Capabilities</h2>
      <div className="grid grid-cols-2 gap-4">
        {FEATURES.map(({ icon: Icon, title, desc }, i) => (
          <motion.div
            key={title}
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.1 * i }}
            className="p-5 rounded-xl bg-[var(--bg2)] border border-[var(--border)]
              hover:border-[var(--accent)] transition-all group"
          >
            <div className="flex items-start gap-4">
              <div className="p-2 rounded-lg bg-[var(--bg3)] text-[var(--accent)] group-hover:bg-[var(--accent)] group-hover:text-[#050d1a] transition-all">
                <Icon size={18} />
              </div>
              <div>
                <h3 className="font-semibold text-[var(--text)] mb-1">{title}</h3>
                <p className="text-sm text-[var(--text2)] leading-relaxed">{desc}</p>
              </div>
            </div>
          </motion.div>
        ))}
      </div>
    </div>
  )
}
