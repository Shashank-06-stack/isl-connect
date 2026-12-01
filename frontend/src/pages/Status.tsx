import {
  Activity, AlertTriangle, BadgeCheck, Brain, Camera, Clapperboard, Cpu, Database, Languages, Loader2, Play,
  RefreshCw, Server, ShieldAlert, Square, Upload,
  Zap,
} from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { useSystem } from '../App'
import { Banner, Card, Empty, Pill } from '../components/ui'
import { api } from '../lib/api'
import type { AutoFinetuneStatus, ModelInfo, SignAsset, TrainingStatus } from '../lib/types'

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return <div className="kv"><span className="kv-k">{label}</span><span className="kv-v">{children}</span></div>
}

function ModelCard({ name, info, hint }: { name: string; info: ModelInfo; hint: string }) {
  return (
    <div className="model-box">
      <div className="row between">
        <strong>{name}</strong>
        <Pill tone={info.loaded ? 'success' : info.exists ? 'danger' : 'neutral'}>{info.loaded ? 'Loaded' : info.exists ? 'Load error' : 'Not trained'}</Pill>
      </div>
      <p className="muted small">{hint}</p>
      {info.loaded && (
        <>
          <Row label="Architecture">{info.arch?.toUpperCase()}</Row>
          <Row label="Classes">{info.labels?.length}</Row>
          <Row label="Trained">{info.trained_at?.replace('T', ' ')}</Row>
          {info.metrics && Object.entries(info.metrics).filter(([, v]) => typeof v === 'number').map(([k, v]) => (
            <Row key={k} label={k.replace(/_/g, ' ')}>{k.includes('acc') || k.includes('wer') ? `${((v as number) * 100).toFixed(1)}%` : String(v)}</Row>
          ))}
        </>
      )}
    </div>
  )
}

export default function Status() {
  const { status, online, error, refresh } = useSystem()
  const [camPerm, setCamPerm] = useState<string>('unknown')
  const [camCount, setCamCount] = useState<number | null>(null)
  const [train, setTrain] = useState<TrainingStatus | null>(null)
  const [auto, setAuto] = useState<AutoFinetuneStatus | null>(null)
  const [share, setShare] = useState<{ public_url: string | null; lan_urls: string[] } | null>(null)
  useEffect(() => {
    const load = () => api.whoami().then(setShare).catch(() => undefined)
    load()
    const id = setInterval(load, 30000)
    return () => clearInterval(id)
  }, [])
  const [task, setTask] = useState<'isolated' | 'ctc' | 'alphabet'>('isolated')
  const [arch, setArch] = useState('lstm')
  const [epochs, setEpochs] = useState(80)
  const [cats, setCats] = useState({ alphabet: false, word: true, background: true })
  const [msg, setMsg] = useState<{ tone: 'danger' | 'success'; text: string } | null>(null)
  const [signs, setSigns] = useState<SignAsset[]>([])
  const [upload, setUpload] = useState({ gloss: '', type: 'video', verified: false })
  const [file, setFile] = useState<File | null>(null)

  useEffect(() => {
    navigator.permissions?.query({ name: 'camera' as PermissionName }).then(p => {
      setCamPerm(p.state)
      p.onchange = () => setCamPerm(p.state)
    }).catch(() => setCamPerm('unknown'))
    navigator.mediaDevices?.enumerateDevices().then(d => setCamCount(d.filter(x => x.kind === 'videoinput').length)).catch(() => setCamCount(null))
  }, [])

  const loadSigns = useCallback(() => api.signs().then(r => setSigns(r.signs)).catch(() => undefined), [])
  useEffect(() => { loadSigns() }, [loadSigns])

  const pollTraining = useCallback(() => api.trainingStatus().then(setTrain).catch(() => undefined), [])
  useEffect(() => {
    pollTraining()
    const id = setInterval(pollTraining, train?.state === 'running' ? 1000 : 5000)
    return () => clearInterval(id)
  }, [pollTraining, train?.state])
  useEffect(() => { if (train?.state === 'finished') refresh() }, [train?.state, refresh])
  useEffect(() => { api.autoFinetune().then(setAuto).catch(() => undefined) }, [train?.state])
  const updateAuto = (body: { enabled?: boolean; interval_hours?: number; run_now?: boolean }) =>
    api.setAutoFinetune(body).then(a => { setAuto(a); if (body.run_now) pollTraining() }).catch(e => setMsg({ tone: 'danger', text: (e as Error).message }))
  const when = (t: number | null | undefined) => t ? new Date(t * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : 'never'


  const startTraining = async () => {
    setMsg(null)
    try {
      const categories = Object.entries(cats).filter(([, v]) => v).map(([k]) => k).join(',')
      setTrain(await api.trainingStart({ task, arch, epochs, categories }))
    } catch (e) { setMsg({ tone: 'danger', text: (e as Error).message }) }
  }

  const startFinetune = async (t: 'finetune' | 'finetune_alphabet') => {
    setMsg(null)
    try {
      setTrain(await api.trainingStart({ task: t, arch: 'lstm', epochs: 15 }))
    } catch (e) { setMsg({ tone: 'danger', text: (e as Error).message }) }
  }

  const doUpload = async () => {
    if (!file || !upload.gloss.trim()) return
    const f = new FormData()
    f.append('gloss', upload.gloss.trim())
    f.append('asset_type', upload.type)
    f.append('verified', String(upload.verified))
    f.append('file', file)
    try {
      const a = await api.uploadSign(f)
      setMsg({ tone: 'success', text: `Added ${a.gloss} (${a.type})` })
      setFile(null)
      setUpload(u => ({ ...u, gloss: '' }))
      loadSigns(); refresh()
    } catch (e) { setMsg({ tone: 'danger', text: (e as Error).message }) }
  }

  const toggleVerify = async (s: SignAsset) => {
    try { await api.verifySign(s.gloss, !s.verified); loadSigns(); refresh() } catch (e) { setMsg({ tone: 'danger', text: (e as Error).message }) }
  }

  if (online === false) {
    return (
      <div className="page">
        <div className="page-head"><h1><Activity size={26} /> System status</h1></div>
        <Banner tone="danger" icon={<Server size={18} />}>
          <strong>Backend not reachable.</strong> {error} Start it with <code>cd backend &amp;&amp; python run.py</code>.
        </Banner>
      </div>
    )
  }
  if (!status) return <div className="page"><p className="muted"><Loader2 className="spin" size={16} /> Loading status…</p></div>

  const m = status.models
  const hist = train?.history ?? []
  const lastEpoch = hist[hist.length - 1]
  const running = train?.state === 'running'
  const ftJob = train && train.state !== 'idle' && (train.task === 'finetune' || train.task === 'finetune_alphabet') ? train : null
  const ftMessages = (ftJob?.log ?? []).flatMap(l => {
    try {
      const e = JSON.parse(l)
      if (e.event === 'info' && /accuracy on your held-out takes|fine-tuning .*own recordings|needs|no own/i.test(e.message)) {
        return [String(e.message).replace(/^fine-tuning /, 'Fine-tuning ')]
      }
      if (e.event === 'error') return [String(e.message)]
    } catch { /* plain text line */ }
    return []
  })

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1><Activity size={26} /> System status</h1>
          <p className="muted">Health of every component. Missing models or assets never stop the rest of the app from working.</p>
        </div>
        <button className="btn secondary" onClick={() => { refresh(); loadSigns() }}><RefreshCw size={16} /> Refresh</button>
      </div>

      {status.model_message && <Banner tone="warning" icon={<AlertTriangle size={18} />}><strong>{status.model_message}</strong></Banner>}

      {share && (share.public_url || share.lan_urls.length > 0) && (
        <Banner tone="info" icon={<Server size={18} />}>
          <div>
            {share.public_url && <div><strong>Public link:</strong> <a href={share.public_url} target="_blank" rel="noreferrer">{share.public_url}</a>{' '}
              <button className="btn secondary sm" onClick={() => navigator.clipboard?.writeText(share.public_url!)}>Copy</button></div>}
            {share.lan_urls.length > 0 && <div className="small muted">Same Wi-Fi: {share.lan_urls.join(' · ')}</div>}
            <div className="small muted">Visitors need the access code. The public link changes when the server or tunnel restarts; this panel always shows the current one.</div>
          </div>
        </Banner>
      )}

      <div className="status-cards">
        <Card title="Backend" icon={<Server size={18} />} actions={<Pill tone="success">Connected</Pill>}>
          <Row label="Python">{status.backend.python}</Row>
          <Row label="Uptime">{Math.round(status.backend.uptime_s / 60)} min</Row>
          <Row label="PyTorch">{m.torch ?? <span className="warn-text">not installed</span>}</Row>
        </Card>
        <Card title="Webcam" icon={<Camera size={18} />} actions={<Pill tone={camPerm === 'granted' ? 'success' : camPerm === 'denied' ? 'danger' : 'neutral'}>{camPerm === 'granted' ? 'Permitted' : camPerm === 'denied' ? 'Blocked' : 'Not requested'}</Pill>}>
          <Row label="Cameras found">{camCount ?? 'unknown'}</Row>
          <Row label="Browser API">{typeof navigator.mediaDevices?.getUserMedia === 'function' ? 'available' : 'unavailable'}</Row>
          <Row label="Secure context">{window.isSecureContext ? 'yes' : 'no (use localhost)'}</Row>
        </Card>
        <Card title="MediaPipe" icon={<Cpu size={18} />} actions={<Pill tone={status.mediapipe.available ? 'success' : 'danger'}>{status.mediapipe.available ? 'Ready' : 'Unavailable'}</Pill>}>
          <Row label="Version">{status.mediapipe.version ?? '—'}</Row>
          <Row label="Pipeline">Holistic: pose 33 + hands 2×21</Row>
          {status.mediapipe.error && <p className="warn-text small">{status.mediapipe.error}</p>}
        </Card>
        <Card title="NLP service" icon={<Languages size={18} />} actions={<Pill tone={status.nlp.gloss_to_text.is_fallback ? 'warning' : 'success'}>{status.nlp.gloss_to_text.is_fallback ? 'Fallback' : 'Custom'}</Pill>}>
          <Row label="Gloss → English">{status.nlp.gloss_to_text.name}</Row>
          <Row label="English → Gloss">{status.nlp.text_to_gloss.name}</Row>
          {Object.entries(status.nlp.errors).map(([k, v]) => <p key={k} className="warn-text small">{k}: {v}</p>)}
        </Card>
        <Card title="Animation assets" icon={<Clapperboard size={18} />} actions={<Pill tone={status.signs.counts.available > 1 ? 'success' : 'warning'}>{status.signs.counts.available} available</Pill>}>
          <Row label="In manifest">{status.signs.counts.total}</Row>
          <Row label="Verified">{status.signs.counts.verified}</Row>
          <Row label="Missing files">{status.signs.counts.missing_files}</Row>
          {status.signs.error && <p className="warn-text small">{status.signs.error}</p>}
        </Card>
        <Card title="Dataset" icon={<Database size={18} />} actions={<Pill tone={status.dataset.total ? 'success' : 'neutral'}>{status.dataset.total} samples</Pill>}>
          {Object.entries(status.dataset.categories).map(([c, v]) => (
            <Row key={c} label={c}>{v.count} samples · {Object.keys(v.labels).length} classes</Row>
          ))}
        </Card>
      </div>

      <div className="split mt">
        <div className="col">
          <Card title="Recognition models" icon={<Brain size={18} />} actions={<button className="btn ghost sm" onClick={() => api.reloadModels().then(refresh)}><RefreshCw size={14} /> Reload</button>}>
            <div className="model-grid">
              <ModelCard name="Isolated sign classifier" info={m.isolated} hint="Alphabet + word signs · sliding-window recognition" />
              <ModelCard name="Continuous recogniser (CTC)" info={m.ctc} hint="Multi-sign sequences without manual segmentation" />
              <ModelCard name="Fingerspelling (A–Z, 0–9)" info={m.alphabet} hint="Hand-shape-only classifier used in fingerspelling mode" />
            </div>
            {Object.entries(m.errors).map(([k, v]) => <Banner key={k} tone="danger">{k}: {v}</Banner>)}
            <h4 className="mt">Recognition vocabulary ({m.vocabulary.length})</h4>
            {m.vocabulary.length ? (
              <div className="gloss-box compact">{m.vocabulary.map(v => <span key={v} className="chip">{v}</span>)}</div>
            ) : <p className="muted">No trained vocabulary yet.</p>}
          </Card>

          <Card title="Quick fine-tune with your recordings" icon={<Zap size={18} />} subtitle="Adapts the live model to your signing in a few minutes">
            <p className="muted small">
              Record your own takes on the Dataset Collection page (5–10 per sign, plus some “background” clips of you not signing), then fine-tune.
              It starts from the trained model, trains on your recordings plus a small sample of the public data so other signs are not forgotten,
              and adds any new signs you recorded. The previous model is backed up first.
            </p>
            <div className="row gap-sm wrap small mt-sm">
              <span className="metric"><span className="muted">your word / background takes</span> {(status.dataset.categories.word?.own ?? 0) + (status.dataset.categories.background?.own ?? 0)}</span>
              <span className="metric"><span className="muted">your fingerspelling takes</span> {status.dataset.categories.alphabet?.own ?? 0}</span>
            </div>
            <div className="row gap-sm wrap mt-sm">
              <button className="btn primary" disabled={running || !m.torch || !m.isolated.exists || !((status.dataset.categories.word?.own ?? 0) + (status.dataset.categories.background?.own ?? 0))}
                onClick={() => startFinetune('finetune')}><Zap size={16} /> {running && train?.task === 'finetune' ? `Fine-tuning… ${train.epoch ?? 0}/${train.epochs ?? 15}` : 'Fine-tune words'}</button>
              <button className="btn secondary" disabled={running || !m.torch || !m.alphabet.exists || !(status.dataset.categories.alphabet?.own ?? 0)}
                onClick={() => startFinetune('finetune_alphabet')}><Zap size={16} /> Fine-tune fingerspelling</button>
            </div>
            {ftJob && (
              <div className="mt-sm">
                <Pill tone={ftJob.state === 'running' ? 'info' : ftJob.state === 'finished' ? 'success' : 'danger'}>
                  {ftJob.state === 'running' ? `Fine-tuning · epoch ${ftJob.epoch ?? 0} of up to ${ftJob.epochs ?? 15}` : ftJob.state === 'finished' ? 'Done: the app now uses the updated model' : `Fine-tuning ${ftJob.state}`}
                </Pill>
                {ftJob.state === 'running' && <div className="bar mt-sm"><span style={{ width: `${((ftJob.epoch ?? 0) / (ftJob.epochs || 15)) * 100}%` }} /></div>}
                {ftMessages.length > 0 && <ul className="muted small mt-sm">{ftMessages.map((t, i) => <li key={i}>{t}</li>)}</ul>}
                {ftJob.error && <Banner tone="danger">{ftJob.error}</Banner>}
              </div>
            )}
            {auto && (
              <div className="auto-ft mt-sm">
                <div className="row gap-sm wrap">
                  <label className="switch">
                    <input type="checkbox" checked={auto.enabled} onChange={e => updateAuto({ enabled: e.target.checked })} />
                    <span>Automatic fine-tune every</span>
                  </label>
                  <select value={auto.interval_hours} disabled={!auto.enabled} onChange={e => updateAuto({ interval_hours: Number(e.target.value) })}>
                    {[1 / 6, 1, 6, 12, 24, 48, 168].map(h => <option key={h} value={h}>{h < 1 ? '10 minutes' : h === 1 ? 'hour' : h === 168 ? 'week' : `${h} hours`}</option>)}
                  </select>
                </div>
                <p className="muted small mt-sm">
                  Runs only when you have recorded new signs since the last fine-tune, and waits while the camera is in use.
                  Last fine-tune: {when(auto.last_run)}
                  {auto.last_result?.messages?.length ? ` (${auto.last_result.messages[auto.last_result.messages.length - 1].replace('after fine-tuning: ', '')})` : ''}.
                  {' '}{auto.enabled
                    ? auto.new_since_last_run
                      ? `Next: ${when(auto.next_run)} (new recordings waiting).`
                      : 'Next: when you record new signs.'
                    : 'Automatic fine-tuning is off.'}
                </p>
              </div>
            )}
            {!ftJob && <p className="muted small mt-sm">Takes about 1–3 minutes. Your recordings already work without this (they are matched directly); fine-tuning makes recognition a little more robust.</p>}
          </Card>

          <Card title="Train a model" icon={<Play size={18} />} subtitle="Runs ml/train.py on the collected dataset in the background">
            <div className="form-grid">
              <div className="field">
                <label>Task</label>
                <div className="segmented">
                  <button className={task === 'isolated' ? 'active' : ''} onClick={() => setTask('isolated')}>Isolated</button>
                  <button className={task === 'ctc' ? 'active' : ''} onClick={() => { setTask('ctc'); setArch('gru') }}>Continuous (CTC)</button>
                  <button className={task === 'alphabet' ? 'active' : ''} onClick={() => { setTask('alphabet'); setArch('gru') }}>Fingerspelling</button>
                </div>
              </div>
              <div className="field">
                <label>Architecture</label>
                <select className="select" value={arch} onChange={e => setArch(e.target.value)}>
                  <option value="lstm">BiLSTM</option>
                  <option value="gru">BiGRU</option>
                  <option value="transformer">Transformer</option>
                </select>
              </div>
              <div className="field">
                <label>Epochs · {epochs}</label>
                <input type="range" min={10} max={300} step={10} value={epochs} onChange={e => setEpochs(+e.target.value)} />
              </div>
              {task === 'isolated' && (
                <div className="field">
                  <label>Categories</label>
                  <div className="row gap-sm wrap">
                    {(Object.keys(cats) as (keyof typeof cats)[]).map(c => (
                      <label key={c} className="switch"><input type="checkbox" checked={cats[c]} onChange={e => setCats(x => ({ ...x, [c]: e.target.checked }))} /><span>{c}</span></label>
                    ))}
                  </div>
                </div>
              )}
            </div>
            {task === 'ctc' && <p className="note">Continuous training uses your “Continuous” recordings plus synthetic sequences made by joining real isolated recordings (augmentation). More real continuous data gives better results.</p>}
            <div className="row gap mt">
              {running
                ? <button className="btn danger-soft" onClick={() => api.trainingStop().then(setTrain)}><Square size={14} /> Stop</button>
                : <button className="btn primary" onClick={startTraining} disabled={!m.torch}><Play size={16} /> Start training</button>}
              {train && train.state !== 'idle' && <Pill tone={running ? 'info' : train.state === 'finished' ? 'success' : 'danger'}>{train.state}{running && train.epoch ? ` · epoch ${train.epoch}/${train.epochs}` : ''}</Pill>}
            </div>
            {msg && <Banner tone={msg.tone}>{msg.text}</Banner>}
            {train?.error && <Banner tone="danger">{train.error}</Banner>}
            {train && train.state !== 'idle' && (
              <div className="train-out">
                {running && <div className="bar mt-sm"><span style={{ width: `${((train.epoch ?? 0) / (train.epochs || 1)) * 100}%` }} /></div>}
                {lastEpoch && (
                  <div className="row gap wrap mt-sm small">
                    {Object.entries(lastEpoch).filter(([k]) => !['event', 'epoch', 'epochs'].includes(k)).map(([k, v]) => (
                      <span key={k} className="metric"><span className="muted">{k.replace(/_/g, ' ')}</span> {typeof v === 'number' ? v.toFixed(3) : v}</span>
                    ))}
                  </div>
                )}
                {hist.length > 1 && <Sparkline values={hist.map(h => (h.val_acc ?? (1 - (h.val_wer ?? 1))) as number)} label={task === 'ctc' ? '1 − WER (validation)' : 'validation accuracy'} />}
                <pre className="log">{(train.log ?? []).filter(l => !l.includes('"epoch"')).slice(-12).join('\n')}</pre>
              </div>
            )}
            <p className="muted small mt-sm">CLI: <code>python -m ml.train --task isolated --arch lstm</code>, then <code>python -m ml.evaluate --task isolated</code> for precision / recall / F1 and the confusion matrix.</p>
          </Card>
        </div>

        <div className="col">
          <Card title="Sign animation library" icon={<Clapperboard size={18} />} subtitle="assets/signs/manifest.json">
            {signs.length === 0 ? <Empty title="No sign assets yet" /> : (
              <ul className="sign-list">
                {signs.map(s => (
                  <li key={s.gloss}>
                    <div>
                      <strong>{s.gloss}</strong> <span className="muted small">{s.type} · {s.file}</span>
                      {!s.available && <span className="warn-text small"> · file missing</span>}
                      {s.demo && <span className="muted small"> · format demo (not an ISL sign)</span>}
                    </div>
                    {!s.demo && (
                      <button className={`tag ${s.verified ? 'tag-success' : 'tag-warning'} clickable`} onClick={() => toggleVerify(s)} title="Toggle verified">
                        {s.verified ? <><BadgeCheck size={13} /> Verified</> : s.source === 'public-dataset-recording'
                          ? <><Database size={13} /> Dataset recording · click to mark verified</> : <><ShieldAlert size={13} /> Unverified</>}
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            )}
            <h4 className="mt">Add an animation</h4>
            <div className="form-grid">
              <div className="field"><label>Gloss</label><input className="input sm" value={upload.gloss} onChange={e => setUpload(u => ({ ...u, gloss: e.target.value }))} placeholder="e.g. HELLO" /></div>
              <div className="field"><label>Type</label>
                <select className="select sm" value={upload.type} onChange={e => setUpload(u => ({ ...u, type: e.target.value }))}>
                  <option value="video">Video clip</option><option value="skeletal">Skeletal JSON (isl-skeletal-v1)</option>
                </select>
              </div>
              <div className="field"><label>File</label><input className="input sm" type="file" accept={upload.type === 'video' ? 'video/*' : '.json,application/json'} onChange={e => setFile(e.target.files?.[0] ?? null)} /></div>
              <div className="field"><label>&nbsp;</label><label className="switch"><input type="checkbox" checked={upload.verified} onChange={e => setUpload(u => ({ ...u, verified: e.target.checked }))} /><span>Reviewed by an ISL signer</span></label></div>
            </div>
            <button className="btn secondary mt-sm" onClick={doUpload} disabled={!file || !upload.gloss.trim()}><Upload size={16} /> Upload</button>
            <p className="muted small mt-sm">Format reference: <code>assets/signs/README.md</code>. You can also turn a recorded dataset sample into a skeletal animation from the Dataset page.</p>
          </Card>
        </div>
      </div>
    </div>
  )
}

function Sparkline({ values, label }: { values: number[]; label: string }) {
  const w = 320, h = 64, pad = 4
  const max = 1, min = 0
  const pts = values.map((v, i) => [pad + (i / Math.max(1, values.length - 1)) * (w - 2 * pad), h - pad - ((v - min) / (max - min)) * (h - 2 * pad)])
  const last = values[values.length - 1]
  return (
    <figure className="spark">
      <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" role="img" aria-label={`${label} over epochs`}>
        <line x1={pad} x2={w - pad} y1={h - pad} y2={h - pad} className="spark-axis" />
        <polyline points={pts.map(p => p.join(',')).join(' ')} className="spark-line" />
        {pts.length > 0 && <circle cx={pts[pts.length - 1][0]} cy={pts[pts.length - 1][1]} r={3} className="spark-dot" />}
      </svg>
      <figcaption className="muted small">{label}: {(last * 100).toFixed(1)}%</figcaption>
    </figure>
  )
}
