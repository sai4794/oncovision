import { motion } from 'framer-motion'

const GATE_COLORS = {
  AE:   { bg: '#1e3a5f', border: '#38bdf8', text: '#38bdf8' },
  RY:   { bg: '#1e2a5f', border: '#818cf8', text: '#818cf8' },
  RZ:   { bg: '#2a1e5f', border: '#a78bfa', text: '#a78bfa' },
  CNOT: { bg: '#3a1e2a', border: '#f472b6', text: '#f472b6' },
  MEAS: { bg: '#1a2a1e', border: '#34d399', text: '#34d399' },
}

function Gate({ label, x, y, delay = 0 }) {
  const colors = GATE_COLORS[label] || GATE_COLORS.AE
  return (
    <motion.g
      initial={{ opacity: 0, scale: 0.5 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ delay, type: 'spring', stiffness: 300, damping: 20 }}
    >
      <rect
        x={x - 18} y={y - 12}
        width={36} height={24}
        rx={4}
        fill={colors.bg}
        stroke={colors.border}
        strokeWidth={1.5}
      />
      <text
        x={x} y={y + 5}
        textAnchor="middle"
        fontSize={10}
        fontFamily="JetBrains Mono, monospace"
        fill={colors.text}
      >{label}</text>
    </motion.g>
  )
}

export default function QuantumCircuitViewer({ circuitInfo, blochStates }) {
  const n      = circuitInfo?.n_qubits || 4
  const layers = circuitInfo?.n_layers || 2
  const W = 540, H = 40 + n * 50

  const wireY = (i) => 30 + i * 50

  const gates = []
  let delay = 0

  // AE (Angle Encoding) — x=80
  for (let i = 0; i < n; i++) {
    gates.push(<Gate key={`ae${i}`} label="AE" x={80} y={wireY(i)} delay={delay} />)
    delay += 0.04
  }

  // Per-layer: RY, RZ, CNOT
  for (let l = 0; l < layers; l++) {
    const xBase = 170 + l * 150

    for (let i = 0; i < n; i++) {
      gates.push(<Gate key={`ry${l}${i}`} label="RY" x={xBase}      y={wireY(i)} delay={delay} />)
      gates.push(<Gate key={`rz${l}${i}`} label="RZ" x={xBase + 50} y={wireY(i)} delay={delay + 0.05} />)
      delay += 0.04
    }

    // CNOT ring
    for (let i = 0; i < n; i++) {
      const cx   = xBase + 105
      const ctrl = wireY(i)
      const tgt  = wireY((i + 1) % n)
      gates.push(
        <motion.g key={`cnot${l}${i}`}
          initial={{ opacity: 0 }} animate={{ opacity: 1 }}
          transition={{ delay }}>
          <line x1={cx} y1={ctrl} x2={cx} y2={tgt}
            stroke="#f472b6" strokeWidth={1.5} />
          <circle cx={cx} cy={ctrl} r={4} fill="#f472b6" />
          <circle cx={cx} cy={tgt}  r={9} fill="none" stroke="#f472b6" strokeWidth={1.5} />
          <line x1={cx - 9} y1={tgt} x2={cx + 9} y2={tgt} stroke="#f472b6" strokeWidth={1.5} />
          <line x1={cx} y1={tgt - 9} x2={cx} y2={tgt + 9} stroke="#f472b6" strokeWidth={1.5} />
        </motion.g>
      )
      delay += 0.03
    }
  }

  // Measurement
  for (let i = 0; i < n; i++) {
    gates.push(<Gate key={`m${i}`} label="MEAS" x={W - 50} y={wireY(i)} delay={delay} />)
    delay += 0.04
  }

  return (
    <div className="space-y-4">
      {/* Circuit diagram */}
      <div className="overflow-x-auto rounded-xl bg-[var(--bg3)] border border-[var(--border)] p-4">
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ minWidth: W }}>
          {/* Qubit labels + wires */}
          {Array.from({ length: n }, (_, i) => (
            <g key={`wire${i}`}>
              <text x={10} y={wireY(i) + 4} fontSize={11}
                fontFamily="JetBrains Mono, monospace"
                fill="#64748b">{`q${i}`}</text>
              <line
                x1={30} y1={wireY(i)} x2={W - 20} y2={wireY(i)}
                stroke="#1e3a5f" strokeWidth={1.5}
              />
            </g>
          ))}
          {/* Gates */}
          {gates}
        </svg>
      </div>

      {/* Info cards */}
      <div className="grid grid-cols-4 gap-3">
        {[
          { label: 'Qubits',        value: circuitInfo?.n_qubits || 4       },
          { label: 'Layers',        value: circuitInfo?.n_layers || 2       },
          { label: 'Trainable Params', value: circuitInfo?.trainable_params || 24 },
          { label: 'Entanglement',  value: 'CNOT Ring'                      },
        ].map(({ label, value }) => (
          <div key={label} className="text-center p-3 rounded-lg bg-[var(--bg2)] border border-[var(--border)]">
            <div className="text-lg font-bold font-mono text-[var(--accent)]">{value}</div>
            <div className="text-[10px] text-[var(--text2)] uppercase tracking-wider mt-0.5">{label}</div>
          </div>
        ))}
      </div>

      {/* Bloch sphere projections */}
      {blochStates && blochStates.length > 0 && (
        <div>
          <p className="text-xs text-[var(--text2)] uppercase tracking-wider mb-2">Qubit State Vectors</p>
          <div className="flex gap-3 flex-wrap">
            {blochStates.map((state, i) => (
              <BlochSphere key={i} theta={state.theta || Math.PI / 2} phi={state.phi || i * Math.PI / 2} label={`q${i}`} />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function BlochSphere({ theta, phi, label }) {
  const x  = Math.sin(theta) * Math.cos(phi)
  const y  = Math.sin(theta) * Math.sin(phi)
  const z  = Math.cos(theta)
  const px = (x * 28 + y * 12) + 48
  const py = (-z * 28 + y * 8)  + 48

  return (
    <svg width={96} height={105} viewBox="0 0 96 105">
      <circle cx={48} cy={48} r={36} fill="#0a1628" stroke="#1e3a5f" strokeWidth={1} />
      <ellipse cx={48} cy={48} rx={36} ry={11}
        fill="none" stroke="#1e3a5f" strokeWidth={0.8} strokeDasharray="3,3" />
      <line x1={48} y1={12} x2={48} y2={84} stroke="#1e3a5f" strokeWidth={0.8} />
      <line x1={12} y1={48} x2={84} y2={48} stroke="#1e3a5f" strokeWidth={0.8} />
      <text x={51} y={16}  fontSize={8} fill="#475569" fontFamily="monospace">|0⟩</text>
      <text x={51} y={87}  fontSize={8} fill="#475569" fontFamily="monospace">|1⟩</text>
      <line x1={48} y1={48} x2={px} y2={py} stroke="#38bdf8" strokeWidth={2} />
      <circle cx={px} cy={py} r={4} fill="#38bdf8" />
      <text x={48} y={100} fontSize={9} fill="#94a3b8" textAnchor="middle" fontFamily="monospace">{label}</text>
    </svg>
  )
}
