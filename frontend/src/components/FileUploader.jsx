import { useDropzone } from 'react-dropzone'
import { Upload, X, Image } from 'lucide-react'

const ACCEPT = {
  'image/png':  ['.png'],
  'image/jpeg': ['.jpg', '.jpeg'],
  'image/bmp':  ['.bmp'],
  'image/tiff': ['.tif', '.tiff'],
}

export default function FileUploader({ onFileSelect, preview, onClear }) {
  const { getRootProps, getInputProps, isDragActive, isDragReject, fileRejections } =
    useDropzone({
      accept:    ACCEPT,
      maxFiles:  1,
      maxSize:   50 * 1024 * 1024,
      onDropAccepted: (files) => onFileSelect(files[0]),
    })

  const rejection = fileRejections[0]?.errors[0]?.message

  return (
    <div className="space-y-3">
      <div
        {...getRootProps()}
        className={`relative rounded-xl border-2 border-dashed cursor-pointer
          transition-all duration-200 overflow-hidden
          ${isDragActive && !isDragReject ? 'border-[var(--accent)] bg-[var(--accent)]/5' : ''}
          ${isDragReject ? 'border-red-500 bg-red-500/5' : ''}
          ${!isDragActive ? 'border-[var(--border)] hover:border-[var(--accent)]/50 bg-[var(--bg2)]' : ''}
        `}
        style={{ minHeight: '220px' }}
      >
        <input {...getInputProps()} />

        {/* Corner brackets */}
        {['tl','tr','bl','br'].map(c => (
          <div key={c} style={{
            position: 'absolute',
            top:    c[0]==='t' ? 10 : 'auto', bottom: c[0]==='b' ? 10 : 'auto',
            left:   c[1]==='l' ? 10 : 'auto', right:  c[1]==='r' ? 10 : 'auto',
            width: 16, height: 16,
            borderTop:    c[0]==='t' ? '2px solid var(--accent)' : 'none',
            borderBottom: c[0]==='b' ? '2px solid var(--accent)' : 'none',
            borderLeft:   c[1]==='l' ? '2px solid var(--accent)' : 'none',
            borderRight:  c[1]==='r' ? '2px solid var(--accent)' : 'none',
            opacity: 0.5,
          }} />
        ))}

        {preview ? (
          <div className="flex items-center justify-center p-4 h-full" style={{ minHeight: '220px' }}>
            <img
              src={preview}
              alt="Preview"
              className="max-h-48 max-w-full rounded-lg object-contain"
            />
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center gap-3 p-8 text-center" style={{ minHeight: '220px' }}>
            <div className="p-4 rounded-full bg-[var(--bg3)] text-[var(--accent)]">
              <Upload size={24} />
            </div>
            <div>
              <p className="text-[var(--text)] font-medium mb-1">
                {isDragActive ? 'Drop image here' : 'Drop or click to upload'}
              </p>
              <p className="text-xs text-[var(--text2)]">PNG · JPG · BMP · TIFF · Max 50MB</p>
            </div>
          </div>
        )}
      </div>

      {rejection && (
        <p className="text-xs text-red-400 flex items-center gap-1">
          <X size={12} /> {rejection}
        </p>
      )}

      {preview && (
        <button
          onClick={(e) => { e.stopPropagation(); onClear?.() }}
          className="text-xs text-[var(--text2)] hover:text-[var(--accent)] flex items-center gap-1 transition-colors"
        >
          <X size={12} /> Clear image
        </button>
      )}
    </div>
  )
}
