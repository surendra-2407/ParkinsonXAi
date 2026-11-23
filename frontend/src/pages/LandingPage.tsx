import { useState, useEffect, lazy, Suspense } from 'react'
import { useNavigate, Link } from 'react-router-dom'
import { useAuth } from '../contexts/AuthContext'

const AcousticWaveform3D = lazy(() => import('../components/3d/AcousticWaveform3D'))

export default function LandingPage() {
  const navigate = useNavigate()
  const { isAuthenticated } = useAuth()
  const [pulseActive, setPulseActive] = useState(true)

  // Subtle telemetry pulse
  useEffect(() => {
    const timer = setInterval(() => {
      setPulseActive(p => !p)
    }, 2200)
    return () => clearInterval(timer)
  }, [])

  return (
    <div className="landing-page" style={{ minHeight: '100vh', background: 'var(--bg-primary)', transition: 'background 0.3s ease', position: 'relative' }}>

      {/* ── 3D Interactive Hero Section ── */}
      <section className="hero-section-3d" style={{
        position: 'relative',
        padding: '50px 24px 80px',
        maxWidth: 1240,
        margin: '0 auto',
        minHeight: '85vh',
        display: 'flex',
        alignItems: 'center',
      }}>
        {/* Full-bleed 3D Interactive Waveform Background */}
        <Suspense fallback={null}>
          <AcousticWaveform3D />
        </Suspense>

        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))',
          gap: 48,
          alignItems: 'center',
          width: '100%',
          position: 'relative',
          zIndex: 2,
        }}>
          {/* Left Column: Heading, Context, CTAs */}
          <div>
            <div style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 8,
              padding: '6px 14px',
              borderRadius: 30,
              background: 'var(--purple-dim)',
              border: '1px solid var(--border)',
              color: 'var(--text-accent)',
              fontSize: '0.8rem',
              fontWeight: 700,
              letterSpacing: '0.04em',
              marginBottom: 20,
            }}>
              <span style={{ width: 8, height: 8, borderRadius: '50%', background: '#10b981', boxShadow: '0 0 8px #10b981' }} />
              EXPLAINABLE AI · CLINICAL VOICE BIOMARKERS
            </div>

            <h1 style={{
              fontSize: 'clamp(2.2rem, 4.5vw, 3.5rem)',
              fontWeight: 900,
              lineHeight: 1.15,
              color: 'var(--text-primary)',
              letterSpacing: '-0.03em',
              margin: '0 0 20px',
            }}>
              Voice-Based <br />
              <span className="gradient-text">
                Parkinson’s Detection
              </span> <br />
              &amp; Severity Assessment
            </h1>

            <p style={{
              fontSize: '1.05rem',
              lineHeight: 1.7,
              color: 'var(--text-secondary)',
              margin: '0 0 32px',
              maxWidth: 540,
            }}>
              Non-invasive acoustic screening through sustained vowel phonation. Evaluates micro-tremors, frequency perturbation, and harmonic dispersion with dual LightGBM and ExtraTrees models, fully explained by SHAP.
            </p>

            {/* Assessment Action */}
            <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap', alignItems: 'center' }}>
              <button
                onClick={() => navigate(isAuthenticated ? '/analyze' : '/login')}
                className="btn-primary"
                style={{
                  padding: '14px 28px',
                  fontSize: '0.96rem',
                  fontWeight: 700,
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 10,
                  boxShadow: 'var(--shadow-md)',
                }}
              >
                <span>🎙️</span>
                <span>{isAuthenticated ? 'Start Voice Assessment' : 'Sign In to Start Assessment'}</span>
                <span>→</span>
              </button>

              {!isAuthenticated && (
                <Link
                  to="/signup"
                  className="btn-secondary"
                  style={{
                    padding: '14px 24px',
                    fontSize: '0.94rem',
                    fontWeight: 600,
                    textDecoration: 'none',
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 8,
                  }}
                >
                  <span>✨</span>
                  <span>Create Account</span>
                </Link>
              )}
            </div>

            {/* Benchmark Highlights */}
            <div style={{
              display: 'flex',
              gap: 24,
              marginTop: 40,
              paddingTop: 24,
              borderTop: '1px solid var(--border)',
              flexWrap: 'wrap',
            }}>
              <div>
                <div style={{ fontSize: '1.45rem', fontWeight: 800, color: 'var(--text-primary)', lineHeight: 1 }}>96.5%</div>
                <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 4 }}>Detection Accuracy</div>
              </div>
              <div style={{ width: 1, background: 'var(--border)' }} />
              <div>
                <div style={{ fontSize: '1.45rem', fontWeight: 800, color: 'var(--positive)', lineHeight: 1 }}>&lt; 1.2s</div>
                <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 4 }}>Analysis Latency</div>
              </div>
              <div style={{ width: 1, background: 'var(--border)' }} />
              <div>
                <div style={{ fontSize: '1.45rem', fontWeight: 800, color: 'var(--purple)', lineHeight: 1 }}>100%</div>
                <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 4 }}>SHAP Interpretable</div>
              </div>
            </div>
          </div>

          {/* Right Column: Live Clinical Diagnostics Console Card */}
          <div style={{ position: 'relative' }}>
            <div className="glass-card" style={{
              borderRadius: 24,
              padding: '28px',
              boxShadow: 'var(--shadow-lg)',
              background: 'var(--bg-glass)',
              backdropFilter: 'blur(16px)',
              WebkitBackdropFilter: 'blur(16px)',
            }}>
              {/* Header */}
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 20 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <div style={{
                    width: 40,
                    height: 40,
                    borderRadius: 10,
                    background: 'var(--purple-dim)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    fontSize: 20,
                  }}>
                    🩺
                  </div>
                  <div>
                    <div style={{ fontSize: '0.92rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                      Clinical Assessment Console
                    </div>
                    <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                      Sustained Phonation /a/ Task
                    </div>
                  </div>
                </div>

                <span style={{
                  fontSize: '0.72rem',
                  fontWeight: 700,
                  padding: '4px 10px',
                  borderRadius: 14,
                  background: 'var(--positive-dim)',
                  color: 'var(--positive)',
                  border: '1px solid rgba(16, 185, 129, 0.3)',
                }}>
                  ● Live Pipeline Ready
                </span>
              </div>

              {/* Dynamic Sound Waveform Bars */}
              <div style={{
                background: 'var(--bg-secondary)',
                borderRadius: 14,
                padding: '18px 16px',
                border: '1px solid var(--border)',
                marginBottom: 20,
              }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 12 }}>
                  <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em', fontWeight: 700 }}>
                    Acoustic Spectrum Telemetry
                  </span>
                  <span style={{ fontSize: '0.72rem', color: 'var(--text-accent)', fontWeight: 600 }}>
                    44.1 kHz · 16-bit PCM
                  </span>
                </div>

                {/* Sound frequency bars */}
                <div style={{
                  height: 56,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 3,
                }}>
                  {[30, 60, 85, 50, 95, 75, 45, 70, 90, 80, 55, 80, 65, 92, 70, 50, 85, 65, 75, 55, 88, 62, 45, 78, 55].map((h, i) => (
                    <div
                      key={i}
                      style={{
                        flex: 1,
                        height: `${pulseActive ? h : Math.max(18, h * 0.55)}%`,
                        background: i % 2 === 0
                          ? 'linear-gradient(180deg, var(--teal-light) 0%, var(--purple-light) 100%)'
                          : 'linear-gradient(180deg, var(--purple-light) 0%, var(--teal) 100%)',
                        borderRadius: 3,
                        transition: `height 0.4s ease ${i * 0.02}s`,
                      }}
                    />
                  ))}
                </div>
              </div>

              {/* Biomarkers Telemetry Grid */}
              <div style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(2, 1fr)',
                gap: 12,
                marginBottom: 20,
              }}>
                <div style={{
                  padding: '12px 14px',
                  background: 'var(--bg-secondary)',
                  borderRadius: 12,
                  border: '1px solid var(--border)',
                }}>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>
                    Pitch Period Jitter
                  </div>
                  <div style={{ fontSize: '1.05rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: 2 }}>
                    0.0034 <span style={{ fontSize: '0.7rem', color: 'var(--positive)' }}>(Normal)</span>
                  </div>
                </div>

                <div style={{
                  padding: '12px 14px',
                  background: 'var(--bg-secondary)',
                  borderRadius: 12,
                  border: '1px solid var(--border)',
                }}>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>
                    Amplitude Shimmer
                  </div>
                  <div style={{ fontSize: '1.05rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: 2 }}>
                    0.0218 <span style={{ fontSize: '0.7rem', color: 'var(--positive)' }}>(Normal)</span>
                  </div>
                </div>

                <div style={{
                  padding: '12px 14px',
                  background: 'var(--bg-secondary)',
                  borderRadius: 12,
                  border: '1px solid var(--border)',
                }}>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>
                    Harmonics-to-Noise
                  </div>
                  <div style={{ fontSize: '1.05rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: 2 }}>
                    24.6 dB <span style={{ fontSize: '0.7rem', color: 'var(--text-accent)' }}>(High)</span>
                  </div>
                </div>

                <div style={{
                  padding: '12px 14px',
                  background: 'var(--bg-secondary)',
                  borderRadius: 12,
                  border: '1px solid var(--border)',
                }}>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>
                    Primary MFCC Band
                  </div>
                  <div style={{ fontSize: '1.05rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: 2 }}>
                    -182.4 <span style={{ fontSize: '0.7rem', color: 'var(--purple)' }}>(13 coeffs)</span>
                  </div>
                </div>
              </div>

              {/* Action Inside Card */}
              <button
                onClick={() => navigate(isAuthenticated ? '/analyze' : '/login')}
                className="btn-secondary"
                style={{
                  width: '100%',
                  padding: '12px',
                  borderRadius: 10,
                  fontWeight: 700,
                  fontSize: '0.88rem',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: 8,
                }}
              >
                <span>⚡ {isAuthenticated ? 'Open Voice Assessment' : 'Sign In to Assess Audio'}</span>
                <span>→</span>
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* ── Capabilities Section ── */}
      <section style={{
        padding: '50px 24px 70px',
        maxWidth: 1240,
        margin: '0 auto',
      }}>
        <div style={{ textAlign: 'center', marginBottom: 40 }}>
          <p style={{ fontSize: '0.78rem', color: 'var(--text-accent)', fontWeight: 700, letterSpacing: '0.08em', textTransform: 'uppercase', margin: '0 0 8px' }}>
            INTELLIGENT DIAGNOSTIC PIPELINE
          </p>
          <h2 style={{ fontSize: 'clamp(1.7rem, 3.2vw, 2.3rem)', fontWeight: 800, color: 'var(--text-primary)', margin: 0 }}>
            Validated Machine Learning Architecture
          </h2>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 20 }}>
          {/* Card 1 */}
          <div className="glass-card" style={{ padding: '28px 24px' }}>
            <div style={{
              width: 46, height: 46, borderRadius: 12,
              background: 'var(--purple-dim)',
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              fontSize: 22, marginBottom: 16,
            }}>
              🎙️
            </div>
            <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)', margin: '0 0 10px' }}>
              Voice Phonation Analysis
            </h3>
            <p style={{ fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: 1.6, margin: 0 }}>
              Captures subtle micro-tremors, harmonic dispersion, and vocal fold dysregulation from sustained phonation tasks.
            </p>
          </div>

          {/* Card 2 */}
          <div className="glass-card" style={{ padding: '28px 24px' }}>
            <div style={{
              width: 46, height: 46, borderRadius: 12,
              background: 'var(--teal-dim)',
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              fontSize: 22, marginBottom: 16,
            }}>
              🧠
            </div>
            <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)', margin: '0 0 10px' }}>
              Dual Model Engine
            </h3>
            <p style={{ fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: 1.6, margin: 0 }}>
              Combines LightGBM for binary presence screening with ExtraTrees Regressor for motor UPDRS severity score prediction.
            </p>
          </div>

          {/* Card 3 */}
          <div className="glass-card" style={{ padding: '28px 24px' }}>
            <div style={{
              width: 46, height: 46, borderRadius: 12,
              background: 'var(--pink-dim)',
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              fontSize: 22, marginBottom: 16,
            }}>
              🔬
            </div>
            <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)', margin: '0 0 10px' }}>
              SHAP Transparency
            </h3>
            <p style={{ fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: 1.6, margin: 0 }}>
              Generates individual feature attribution waterfall plots, identifying exact biomarker contributions behind each assessment.
            </p>
          </div>
        </div>
      </section>

      {/* ── 4 Step Flow ── */}
      <section style={{
        padding: '50px 24px 70px',
        maxWidth: 1240,
        margin: '0 auto',
        borderTop: '1px solid var(--border)',
      }}>
        <div style={{ textAlign: 'center', marginBottom: 40 }}>
          <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', fontWeight: 700, letterSpacing: '0.08em', textTransform: 'uppercase', margin: '0 0 8px' }}>
            CLINICAL WORKFLOW
          </p>
          <h2 style={{ fontSize: 'clamp(1.7rem, 3.2vw, 2.3rem)', fontWeight: 800, color: 'var(--text-primary)', margin: 0 }}>
            How An Assessment Runs
          </h2>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 20 }}>
          {[
            { step: '01', title: 'Record Voice', desc: 'Hold "ahhh" for 3–5 seconds using your microphone or upload an audio WAV file.', icon: '🎙️' },
            { step: '02', title: 'DSP Feature Extraction', desc: 'The DSP pipeline extracts 220 acoustic features across frequency, pitch, and timbre domains.', icon: '⚡' },
            { step: '03', title: 'Machine Learning Screening', desc: 'LightGBM and ExtraTrees models classify presence and estimate UPDRS motor severity.', icon: '🧠' },
            { step: '04', title: 'Clinical Review & PDF', desc: 'Review SHAP waterfall explanations, confidence gauges, and export a signed diagnostic PDF.', icon: '📑' },
          ].map((item, idx) => (
            <div key={idx} className="glass-card" style={{ padding: '26px 20px' }}>
              <div style={{
                fontFamily: 'var(--font-display)',
                fontSize: '1.8rem',
                fontWeight: 900,
                color: 'var(--purple-light)',
                opacity: 0.5,
                marginBottom: 12,
              }}>
                {item.step}
              </div>
              <div style={{ fontSize: '1.4rem', marginBottom: 8 }}>{item.icon}</div>
              <h4 style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)', margin: '0 0 6px' }}>
                {item.title}
              </h4>
              <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', lineHeight: 1.6, margin: 0 }}>
                {item.desc}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* ── Call To Action ── */}
      <section style={{
        padding: '60px 24px',
        maxWidth: 960,
        margin: '0 auto 60px',
        textAlign: 'center',
      }}>
        <div className="glass-card" style={{
          padding: '48px 32px',
          borderRadius: 24,
          background: 'var(--bg-secondary)',
          border: '1px solid var(--border-hover)',
        }}>
          <h2 style={{ fontSize: 'clamp(1.7rem, 3vw, 2.2rem)', fontWeight: 800, color: 'var(--text-primary)', margin: '0 0 14px' }}>
            Ready to Begin Analysis?
          </h2>
          <p style={{ fontSize: '0.98rem', color: 'var(--text-secondary)', maxWidth: 520, margin: '0 auto 28px', lineHeight: 1.6 }}>
            {isAuthenticated
              ? 'Your session is active. Launch the voice assessment console now.'
              : 'Sign in to access real-time recording, UPDRS estimation, and full SHAP telemetry.'}
          </p>
          <button
            onClick={() => navigate(isAuthenticated ? '/analyze' : '/login')}
            className="btn-primary"
            style={{ padding: '14px 32px', fontSize: '0.98rem', fontWeight: 700 }}
          >
            {isAuthenticated ? 'Open Assessment Console →' : 'Sign In to Proceed →'}
          </button>
        </div>
      </section>

      {/* Footer */}
      <footer style={{
        padding: '24px',
        borderTop: '1px solid var(--border)',
        textAlign: 'center',
        fontSize: '0.82rem',
        color: 'var(--text-muted)',
      }}>
        ParkinsonXAI — Voice-Based Parkinson’s Disease Detection &amp; Severity Assessment with Explainable AI.
      </footer>
    </div>
  )
}
