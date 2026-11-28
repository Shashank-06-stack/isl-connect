import { ArrowRight, Brain, Camera, Database, Hand, Languages, MessageSquareText, Mic, Sparkles, Volume2 } from 'lucide-react'
import { Link } from 'react-router-dom'
import { useSystem } from '../App'

export default function Home() {
  const { status } = useSystem()
  const trained = status?.models.any_loaded
  const vocab = status?.models.vocabulary.length ?? 0

  return (
    <div className="page home">
      <section className="hero">
        <span className="eyebrow"><Sparkles size={14} /> Bi-directional Indian Sign Language communication</span>
        <h1>ISL Connect</h1>
        <p className="tagline">Breaking Communication Barriers Through AI</p>
        <p className="lead">
          A two-way bridge between a Deaf or hard-of-hearing signer and a hearing person. Signs captured on a webcam become
          text and speech. Typed or spoken English becomes an Indian Sign Language gloss sequence, signed by an animated avatar.
        </p>
        {status && (
          <div className="hero-status">
            <span className={`dot ${trained ? 'ok' : 'warn'}`} />
            {trained ? `Recognition model ready · ${vocab} signs in vocabulary` : 'Recognition model not trained yet. Collect data to get started.'}
          </div>
        )}
      </section>

      <section className="mode-grid">
        <Link to="/sign-to-speech" className="mode-card">
          <div className="mode-icon teal"><Hand size={26} /></div>
          <h2>Sign to Speech</h2>
          <p>Translate Indian Sign Language into understandable text and speech.</p>
          <ul className="mode-steps">
            <li><Camera size={15} /> Live webcam with MediaPipe hand &amp; pose tracking</li>
            <li><Brain size={15} /> Continuous recognition with our own sequence models</li>
            <li><Volume2 size={15} /> Readable English sentence, spoken aloud</li>
          </ul>
          <span className="mode-cta">Start signing <ArrowRight size={16} /></span>
        </Link>
        <Link to="/speech-to-sign" className="mode-card">
          <div className="mode-icon indigo"><MessageSquareText size={26} /></div>
          <h2>Speech to Sign</h2>
          <p>Convert text or spoken communication into animated Indian Sign Language.</p>
          <ul className="mode-steps">
            <li><Mic size={15} /> Type a message or speak into the microphone</li>
            <li><Languages size={15} /> English converted to an ISL gloss sequence</li>
            <li><Hand size={15} /> Avatar plays the signs in order</li>
          </ul>
          <span className="mode-cta">Start typing <ArrowRight size={16} /></span>
        </Link>
      </section>

      <section className="how">
        <h2 className="section-title">How it works</h2>
        <div className="how-grid">
          {[
            { n: '01', t: 'Landmarks, not pixels', d: 'MediaPipe Holistic extracts 75 body and hand landmarks per frame. Only these coordinates are processed and stored, never raw video.' },
            { n: '02', t: 'Our own models', d: 'LSTM, GRU or Transformer classifiers and a BiGRU-CTC continuous recogniser, trained from scratch on our dataset.' },
            { n: '03', t: 'Continuous output', d: 'Segmentation, smoothing, confidence thresholds and duplicate control build up a clean gloss sequence.' },
            { n: '04', t: 'Pluggable NLP & animation', d: 'Translation runs behind a clear interface, and the avatar plays verified sign assets that the CG team can add without code changes.' },
          ].map(s => (
            <div className="how-item" key={s.n}>
              <span className="how-n">{s.n}</span>
              <h3>{s.t}</h3>
              <p>{s.d}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="home-footer-cta">
        <div>
          <h3>Building the dataset?</h3>
          <p className="muted">Record landmark sequences for alphabets, words and continuous sentences, then train from the System page.</p>
        </div>
        <Link to="/dataset" className="btn secondary"><Database size={16} /> Open dataset collection</Link>
      </section>
    </div>
  )
}
