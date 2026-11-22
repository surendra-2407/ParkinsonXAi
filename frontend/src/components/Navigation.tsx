import { useState } from 'react'
import { NavLink, useNavigate } from 'react-router-dom'
import { useTheme } from '../contexts/ThemeContext'
import { useAuth } from '../contexts/AuthContext'

const NAV_ITEMS = [
  { to: '/analyze',   label: 'Voice Assessment', icon: '🎙️', end: true },
  { to: '/dashboard', label: 'Dashboard',        icon: '📊' },
  { to: '/history',   label: 'History',          icon: '🕒' },
  { to: '/shap',      label: 'Biomarkers & XAI', icon: '🔬' },
]

export default function Navigation() {
  const [menuOpen, setMenuOpen] = useState(false)
  const { theme, toggleTheme } = useTheme()
  const { isAuthenticated, isAdmin, user, logout } = useAuth()
  const navigate = useNavigate()

  return (
    <>
      <nav className="nav">
        <div className="nav-inner">
          {/* Brand Logo */}
          <NavLink to="/" style={{ display: 'flex', alignItems: 'center', gap: 10, textDecoration: 'none', flexShrink: 0 }}>
            <div style={{
              width: 36,
              height: 36,
              borderRadius: 10,
              background: 'linear-gradient(135deg, #2563eb, #38bdf8)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              fontSize: '1.1rem',
              flexShrink: 0,
              boxShadow: '0 4px 14px rgba(37, 99, 235, 0.35)',
            }}>
              🧠
            </div>
            <span>
              <span className="gradient-text" style={{ fontFamily: 'var(--font-display)', fontWeight: 800, fontSize: '1.2rem', letterSpacing: '-0.02em' }}>
                Parkinson
              </span>
              <span style={{ color: 'var(--text-secondary)', fontWeight: 500, fontSize: '1.2rem' }}>
                XAI
              </span>
            </span>
          </NavLink>

          {/* Desktop Nav Links (Active only when authenticated) */}
          {isAuthenticated && (
            <ul className="nav-links">
              {NAV_ITEMS.map(item => (
                <li key={item.to}>
                  <NavLink
                    to={item.to}
                    end={item.end}
                    className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
                  >
                    <span>{item.icon}</span>
                    <span>{item.label}</span>
                  </NavLink>
                </li>
              ))}
            </ul>
          )}

          {/* Actions on right */}
          <div className="nav-actions">
            {/* Theme Toggle (Light / Dark) */}
            <button
              onClick={toggleTheme}
              className="theme-toggle"
              title={`Switch to ${theme === 'light' ? 'dark' : 'light'} mode`}
              aria-label="Toggle theme"
            >
              <span className="theme-toggle-icon">{theme === 'light' ? '🌙' : '☀️'}</span>
            </button>

            {isAuthenticated ? (
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <span className="nav-user-badge">
                  <span>{isAdmin ? '🛡️' : '👤'}</span>
                  <span className="nav-user-name">{user?.name?.split(' ')[0] || user?.email?.split('@')[0]}</span>
                </span>

                {isAdmin && (
                  <NavLink
                    to="/admin"
                    className="nav-admin-btn"
                    style={{ textDecoration: 'none' }}
                  >
                    Admin Portal
                  </NavLink>
                )}

                <button
                  onClick={() => { logout(); navigate('/') }}
                  className="nav-logout-btn"
                >
                  Logout
                </button>
              </div>
            ) : (
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                {/* Single clean access button to avoid redundancy */}
                <NavLink
                  to="/login"
                  className="btn-primary"
                  style={{
                    padding: '8px 18px',
                    fontSize: '0.84rem',
                    textDecoration: 'none',
                    borderRadius: 'var(--radius-sm)',
                  }}
                >
                  Sign In
                </NavLink>

                <NavLink
                  to="/admin-login"
                  className="nav-admin-btn"
                  style={{ textDecoration: 'none' }}
                >
                  🛡️ Admin
                </NavLink>
              </div>
            )}

            {/* Mobile Hamburger */}
            <button
              onClick={() => setMenuOpen(o => !o)}
              aria-label="Toggle menu"
              className="nav-hamburger"
            >
              {menuOpen ? '✕' : '☰'}
            </button>
          </div>
        </div>
      </nav>

      {/* Mobile Menu Drawer */}
      {menuOpen && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            zIndex: 200,
            background: 'rgba(0,0,0,0.65)',
            backdropFilter: 'blur(8px)',
          }}
          onClick={() => setMenuOpen(false)}
        >
          <div
            style={{
              position: 'absolute',
              top: 0,
              left: 0,
              bottom: 0,
              width: 290,
              background: 'var(--bg-card)',
              borderRight: '1px solid var(--border)',
              padding: '24px 18px',
              display: 'flex',
              flexDirection: 'column',
              gap: 8,
              boxShadow: 'var(--shadow-lg)',
            }}
            onClick={e => e.stopPropagation()}
          >
            <div style={{
              marginBottom: 16,
              paddingBottom: 14,
              borderBottom: '1px solid var(--border)',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
            }}>
              <div>
                <p className="gradient-text" style={{ fontFamily: 'var(--font-display)', fontWeight: 800, fontSize: '1.15rem' }}>
                  ParkinsonXAI
                </p>
                <p style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                  Clinical Voice Diagnostics
                </p>
              </div>
              <button onClick={toggleTheme} className="theme-toggle">
                {theme === 'light' ? '🌙' : '☀️'}
              </button>
            </div>

            {isAuthenticated ? (
              <>
                {NAV_ITEMS.map(item => (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.end}
                    onClick={() => setMenuOpen(false)}
                    className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
                    style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '12px 14px' }}
                  >
                    <span style={{ fontSize: '1.1rem' }}>{item.icon}</span>
                    <span>{item.label}</span>
                  </NavLink>
                ))}

                {isAdmin && (
                  <NavLink
                    to="/admin"
                    onClick={() => setMenuOpen(false)}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 10,
                      padding: '12px 14px',
                      borderRadius: 'var(--radius-sm)',
                      background: 'var(--purple-dim)',
                      color: 'var(--purple)',
                      fontWeight: 700,
                      fontSize: '0.88rem',
                      textDecoration: 'none',
                    }}
                  >
                    <span>🛡️</span>
                    <span>Master Admin Portal</span>
                  </NavLink>
                )}

                <button
                  onClick={() => { logout(); navigate('/'); setMenuOpen(false) }}
                  className="nav-logout-btn"
                  style={{ width: '100%', marginTop: 12, padding: '12px 14px', textAlign: 'center' }}
                >
                  Logout
                </button>
              </>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 12, marginTop: 10 }}>
                <NavLink
                  to="/login"
                  onClick={() => setMenuOpen(false)}
                  className="btn-primary"
                  style={{ textAlign: 'center', textDecoration: 'none', padding: '12px' }}
                >
                  Sign In
                </NavLink>
                <NavLink
                  to="/admin-login"
                  onClick={() => setMenuOpen(false)}
                  className="nav-admin-btn"
                  style={{ textAlign: 'center', textDecoration: 'none', padding: '12px' }}
                >
                  🛡️ Admin Access
                </NavLink>
              </div>
            )}
          </div>
        </div>
      )}
    </>
  )
}
