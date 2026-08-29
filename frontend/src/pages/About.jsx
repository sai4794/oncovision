import { motion } from 'framer-motion'
import { ExternalLink } from 'lucide-react'
import QuantumCircuitViewer from '../components/QuantumCircuitViewer.jsx'

const TECH = [
  { name: 'PennyLane',      version: '0.35', icon: '⚛️', url: 'https://pennylane.ai',                    desc: 'Quantum ML framework' },
  { name: 'PyTorch',        version: '2.1',  icon: '🔥', url: 'https://pytorch.org',                     desc: 'Deep learning'        },
  { name: 'FastAPI',        version: '0.110',icon: '🚀', url: 'https://fastapi.tiangolo.com',             desc: 'Async REST API'       },
  { name: 'React',          version: '18',   icon: '⚙️', url: 'https://react.dev',                       desc: 'Frontend framework'   },
  { name: 'EfficientNet-B0',version: 'B0',   icon: '👁️', url: 'https://arxiv.org/abs/1905.11946',        desc: 'CNN backbone'         },
  { name: 'Vite',           version: '5',    icon: '⚡', url: 'https://vitejs.dev',                      desc: 'Build tool'           },
  { name: 'Scikit-learn',   version: '1.3',  icon: '📐', url: 'https://scikit-learn.org',                desc: 'ML evaluation'        },
  { name: 'Framer Motion',  version: '11',   icon: '✨', url: 'https://www.framer.com/motion',           desc: 'Animations'           },
]

const PIPELINE = [
  { step: '01', title: 'Image Input',           desc: 'Breast ultrasound scan (PNG/JPG/DICOM, max 50MB)'          },
  { step: '02', title: 'Preprocessing',         desc: 'CLAHE → denoise → bilateral filter → content-aware crop → 224×224' },
  { step: '03', title: 'EfficientNet Backbone', desc: '(B, 3, 224, 224) → (B, 1280, 7, 7) — rich feature extraction'        },
  { step: '04', title: 'Compression',           desc: '1×1 Conv(1280→64) + AdaptiveAvgPool(2,2) → 4 spatial patches'       },
  { step: '05', title: 'Quanvolution',          desc: 'Each patch → Linear(576,4) → RY encoding → StronglyEntanglingLayers' },
  { step: '06', title: 'Quantum Pooling',       desc: 'avg_pool2d × quantum attention gate (sigmoid of |weights|)'          },
  { step: '07', title: 'Quantum Classifier',    desc: '32-dim → MLP → 4 qubits → StronglyEntanglingLayers → Linear(4→3)'   },
  { step: '08', title: 'Softmax Output',        desc: 'Class probabilities: [Benign, Malignant, Normal]'                    },
]

const REFS = [
  { title: 'Breast Ultrasound Images (BUSI) Dataset',         url: 'https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset' },
  { title: 'Quanvolutional Neural Networks (Henderson et al.)',url: 'https://arxiv.org/abs/1904.04767' },
  { title: 'EfficientNet: Rethinking Model Scaling',           url: 'https://arxiv.org/abs/1905.11946' },
  { title: 'PennyLane: Quantum ML Library',                    url: 'https://pennylane.ai/qml'         },
  { title: 'StronglyEntanglingLayers — PennyLane Docs',        url: 'https://docs.pennylane.ai/en/stable/code/api/pennylane.StronglyEntanglingLayers.html' },
]

export default function About() {
  return (
    <div className="max-w-4xl mx-auto px-6 pb-20">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-[var(--text)] mb-2">About This Project</h1>
        <p className="text-[var(--text2)]">Technical deep-dive into the quantum-classical hybrid architecture</p>
      </div>

      {/* Project description */}
      <div className="p-6 rounded-xl bg-[var(--bg2)] border border-[var(--border)] mb-8">
        <p className="text-[var(--text2)] leading-relaxed">
          <strong className="text-[var(--text)]">OncoVision</strong> implements a hybrid
          quantum-classical neural network for early detection of breast cancer from ultrasound images.
          A pretrained <strong className="text-[var(--accent)]">EfficientNet-B0</strong> backbone
          extracts rich visual features from 224×224 patches, which are compressed and fed into a
          4-qubit <strong className="text-[var(--accent)]">variational quantum circuit</strong> using
          PennyLane's StronglyEntanglingLayers. The quantum layer's entanglement properties allow it
          to capture correlations between compressed features that a purely classical layer may miss.
          A second quantum circuit handles final classification into three classes:
          <span style={{ color: '#22c55e' }}> Benign</span>,
          <span style={{ color: '#ef4444' }}> Malignant</span>, and
          <span style={{ color: '#38bdf8' }}> Normal</span>.
        </p>
        <div className="mt-4 p-3 rounded-lg bg-[var(--bg3)] border border-[var(--border)]">
          <p className="text-xs font-mono text-[var(--accent)]">
            ⚡ Key fix in v2: unified preprocessing pipeline — training and inference now use
            identical CLAHE → denoise → bilateral → content-aware crop → aspect-ratio resize.
            Previously, a different pipeline was used at inference time, hurting accuracy.
          </p>
        </div>
      </div>

      {/* Pipeline */}
      <h2 className="text-xl font-bold text-[var(--text)] mb-5">Processing Pipeline</h2>
      <div className="relative mb-10">
        <div className="absolute left-5 top-5 bottom-5 w-0.5 bg-gradient-to-b from-[var(--accent)] to-[var(--accent2)] opacity-30" />
        <div className="space-y-4">
          {PIPELINE.map(({ step, title, desc }, i) => (
            <motion.div
              key={step}
              initial={{ opacity: 0, x: -12 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: i * 0.05 }}
              className="flex gap-5 items-start pl-2"
            >
              <div className="relative z-10 w-10 h-10 flex-shrink-0 rounded-full
                border-2 border-[var(--accent)] bg-[var(--bg)]
                flex items-center justify-center">
                <span className="text-[10px] font-mono font-bold text-[var(--accent)]">{step}</span>
              </div>
              <div className="pt-2">
                <h4 className="font-semibold text-[var(--text)] text-sm mb-0.5">{title}</h4>
                <p className="text-xs text-[var(--text2)] font-mono">{desc}</p>
              </div>
            </motion.div>
          ))}
        </div>
      </div>

      {/* Circuit diagram */}
      <h2 className="text-xl font-bold text-[var(--text)] mb-5">Quantum Circuit</h2>
      <div className="rounded-xl bg-[var(--bg2)] border border-[var(--border)] p-5 mb-8">
        <QuantumCircuitViewer
          circuitInfo={{
            n_qubits:         4,
            n_layers:         2,
            quanv_channels:   4,
            trainable_params: 24,
            entanglement_type: 'CNOT Ring (StronglyEntanglingLayers)',
          }}
        />
        <div className="mt-4 p-4 rounded-lg bg-[var(--bg3)] border border-[var(--border)] text-xs text-[var(--text2)] space-y-1 font-mono">
          <p><span className="text-[var(--accent)]">AE</span> = Angle Encoding: RY(pixel × π) on each qubit</p>
          <p><span className="text-[var(--accent2)]">RY, RZ</span> = Trainable rotations (3 params/qubit/layer)</p>
          <p><span className="text-[#f472b6)]">CNOT</span> = Ring entanglement: q0→q1→q2→q3→q0</p>
          <p><span className="text-[#34d399]">MEAS</span> = PauliZ expectation ⟨Z⟩ on all 4 qubits</p>
        </div>
      </div>

      {/* Tech stack */}
      <h2 className="text-xl font-bold text-[var(--text)] mb-5">Technology Stack</h2>
      <div className="grid grid-cols-4 gap-3 mb-10">
        {TECH.map(({ name, version, icon, url, desc }) => (
          <a key={name} href={url} target="_blank" rel="noopener noreferrer"
            className="p-4 rounded-xl bg-[var(--bg2)] border border-[var(--border)]
              hover:border-[var(--accent)] transition-all group text-decoration-none block">
            <div className="flex items-start gap-3">
              <span className="text-2xl">{icon}</span>
              <div className="min-w-0">
                <div className="font-semibold text-[var(--text)] text-sm truncate group-hover:text-[var(--accent)] transition-colors">
                  {name}
                </div>
                <div className="text-[10px] font-mono text-[var(--muted)]">v{version}</div>
                <div className="text-[11px] text-[var(--text2)] mt-0.5">{desc}</div>
              </div>
            </div>
          </a>
        ))}
      </div>

      {/* References */}
      <h2 className="text-xl font-bold text-[var(--text)] mb-5">References</h2>
      <div className="space-y-2">
        {REFS.map(({ title, url }) => (
          <a key={url} href={url} target="_blank" rel="noopener noreferrer"
            className="flex items-center gap-3 p-3 rounded-lg bg-[var(--bg2)] border border-[var(--border)]
              hover:border-[var(--accent)] hover:text-[var(--accent)] transition-all text-[var(--text2)] text-sm group">
            <ExternalLink size={13} className="flex-shrink-0 group-hover:text-[var(--accent)]" />
            {title}
          </a>
        ))}
      </div>
    </div>
  )
}
