import { useState, useEffect, useCallback } from 'react'
import { useNavigate } from 'react-router-dom'
import { useAuth } from '../contexts/AuthContext'
import { parkinsonApi } from '../api/parkinsonApi'
import type { HistoryItem, StatsResponse, LoginLogItem } from '../api/parkinsonApi'
import { jsPDF } from 'jspdf'

interface FilteredHistoryResponse {
  items: HistoryItem[]
  total: number
  page: number
  page_size: number
  total_pages: number
}

export default function AdminDashboardPage() {
  const { isAdmin, user, logout } = useAuth()
  const navigate = useNavigate()

  const [data, setData] = useState<FilteredHistoryResponse | null>(null)
  const [stats, setStats] = useState<StatsResponse | null>(null)
  const [loginLogs, setLoginLogs] = useState<LoginLogItem[]>([])
  const [loginTotal, setLoginTotal] = useState(0)
  const [page, setPage] = useState(1)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [successMsg, setSuccessMsg] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  const [labelFilter, setLabelFilter] = useState('')
  const [selectedItems, setSelectedItems] = useState<Set<string>>(new Set())
  const [downloading, setDownloading] = useState<string | null>(null)
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [isBulkDeleting, setIsBulkDeleting] = useState(false)

  // Strictly enforce admin authentication
  useEffect(() => {
    if (!isAdmin || user?.email?.toLowerCase() !== 'suripallapothu18@gmail.com') {
      navigate('/admin-login')
    }
  }, [isAdmin, user, navigate])

  const fetchData = useCallback(() => {
    setLoading(true)
    Promise.all([
      parkinsonApi.historyFiltered({
        page,
        page_size: 15,
        search: search || undefined,
        label: labelFilter || undefined,
      }),
      parkinsonApi.stats().catch(() => null),
      parkinsonApi.authLogins(30).catch(() => null),
    ])
      .then(([histRes, statsRes, loginsRes]) => {
        setData(histRes.data as FilteredHistoryResponse)
        if (statsRes?.data) setStats(statsRes.data)
        if (loginsRes?.data) {
          setLoginLogs(loginsRes.data.items || [])
          setLoginTotal(loginsRes.data.total || 0)
        }
        setError(null)
      })
      .catch(e => setError(e.message || 'Failed to connect to database or fetch records.'))
      .finally(() => setLoading(false))
  }, [page, search, labelFilter])

  useEffect(() => {
    fetchData()
  }, [fetchData])

  useEffect(() => {
    setPage(1)
  }, [search, labelFilter])

  function showNotification(msg: string) {
    setSuccessMsg(msg)
    setTimeout(() => setSuccessMsg(null), 3500)
  }

  function toggleSelect(id: string) {
    setSelectedItems(prev => {
      const next = new Set(prev)
      if (next.has(id)) {
        next.delete(id)
      } else {
        next.add(id)
      }
      return next
    })
  }

  function selectAll() {
    if (!data) return
    if (selectedItems.size === data.items.length) {
      setSelectedItems(new Set())
    } else {
      setSelectedItems(new Set(data.items.map(i => i.prediction_id)))
    }
  }

  // Single Record Deletion
  async function handleDeleteSingle(predictionId: string) {
    if (!window.confirm(`Are you sure you want to permanently delete record ${predictionId}?`)) return
    setDeletingId(predictionId)
    try {
      await parkinsonApi.deletePrediction(predictionId)
      setSelectedItems(prev => {
        const next = new Set(prev)
        next.delete(predictionId)
        return next
      })
      showNotification(`Record ${predictionId} deleted successfully.`)
      fetchData()
    } catch (e: any) {
      alert(`Delete failed: ${e.response?.data?.detail || e.message || 'Server error'}`)
    } finally {
      setDeletingId(null)
    }
  }

  // Bulk Deletion
  async function handleDeleteSelected() {
    const count = selectedItems.size
    if (count === 0) return
    if (!window.confirm(`Are you sure you want to delete ${count} selected records? This cannot be undone.`)) return

    setIsBulkDeleting(true)
    try {
      const ids = Array.from(selectedItems)
      await parkinsonApi.deletePredictionsBatch(ids)
      setSelectedItems(new Set())
      showNotification(`Successfully deleted ${count} records.`)
      fetchData()
    } catch (e: any) {
      alert(`Bulk delete failed: ${e.response?.data?.detail || e.message || 'Server error'}`)
    } finally {
      setIsBulkDeleting(false)
    }
  }

  // Export Selected CSV
  function exportSelectedCSV() {
    if (!data) return
    const items = data.items.filter(i => selectedItems.has(i.prediction_id))
    if (items.length === 0) return

    const headers = ['Prediction ID', 'Filename', 'Timestamp', 'Diagnosis', 'Confidence', 'Voice Quality', 'Severity Level', 'Motor UPDRS', 'Processing ms']
    const rows = items.map(item => [
      item.prediction_id,
      item.filename,
      item.timestamp,
      item.detection_label ?? '',
      item.confidence != null ? (item.confidence * 100).toFixed(1) + '%' : '',
      item.voice_quality != null ? (item.voice_quality * 100).toFixed(0) + '%' : '',
      item.severity_level ?? '',
      item.motor_updrs != null ? item.motor_updrs.toFixed(1) : '',
      item.processing_time_ms != null ? item.processing_time_ms.toFixed(0) : '',
    ])
    const csv = [headers, ...rows].map(r => r.map(v => `"${v}"`).join(',')).join('\n')
    downloadBlob(csv, 'text/csv', `parkinsonxai_selected_export_${new Date().toISOString().slice(0, 10)}.csv`)
  }

  // Export All CSV
  function exportAllCSV() {
    if (!data?.items.length) return
    const headers = ['Prediction ID', 'Filename', 'Timestamp', 'Diagnosis', 'Confidence', 'Severity Level', 'Motor UPDRS', 'Processing ms']
    const rows = data.items.map(item => [
      item.prediction_id,
      item.filename,
      item.timestamp,
      item.detection_label ?? '',
      item.confidence != null ? (item.confidence * 100).toFixed(1) + '%' : '',
      item.severity_level ?? '',
      item.motor_updrs != null ? item.motor_updrs.toFixed(1) : '',
      item.processing_time_ms != null ? item.processing_time_ms.toFixed(0) : '',
    ])
    const csv = [headers, ...rows].map(r => r.map(v => `"${v}"`).join(',')).join('\n')
    downloadBlob(csv, 'text/csv', `parkinsonxai_all_records_${new Date().toISOString().slice(0, 10)}.csv`)
  }

  // PDF Report Generation
  async function downloadPredictionPDF(predId: string) {
    setDownloading(predId)
    try {
      const res = await parkinsonApi.predictionDetail(predId)
      const detail = res.data as any
      const doc = new jsPDF()

      // Document Header
      doc.setFontSize(20)
      doc.setTextColor(30, 64, 175)
      doc.text('ParkinsonXAI — Diagnostic Report', 20, 24)

      doc.setFontSize(9)
      doc.setTextColor(100, 116, 139)
      doc.text(`Generated: ${new Date().toLocaleString()} | Administrator Verified Export`, 20, 32)

      doc.setDrawColor(59, 130, 246)
      doc.setLineWidth(0.6)
      doc.line(20, 36, 190, 36)

      let y = 46

      // File Details
      doc.setFontSize(11)
      doc.setTextColor(15, 23, 42)
      doc.text(`Sample Audio: ${detail.filename || 'voice_sample.wav'}`, 20, y); y += 7
      doc.text(`Record ID: ${detail._id || detail.prediction_id || predId}`, 20, y); y += 7
      doc.text(`Timestamp: ${detail.timestamp ? new Date(detail.timestamp).toLocaleString() : 'N/A'}`, 20, y); y += 12

      // Detection
      const det = detail.detection || {}
      doc.setFontSize(14)
      doc.setTextColor(30, 64, 175)
      doc.text('1. Binary Detection Result', 20, y); y += 8

      doc.setFontSize(10)
      doc.setTextColor(51, 65, 85)
      doc.text(`Status: ${det.label || 'Unknown'}`, 25, y); y += 6
      doc.text(`Model Confidence: ${det.confidence != null ? (det.confidence * 100).toFixed(2) + '%' : 'N/A'}`, 25, y); y += 6
      doc.text(`Classifier: ${det.model_used || 'LightGBM Classifier'}`, 25, y); y += 6
      doc.text(`Voice Quality Score: ${det.voice_quality != null ? (det.voice_quality * 100).toFixed(1) + '%' : 'N/A'}`, 25, y); y += 12

      // Severity
      const sev = detail.severity || {}
      doc.setFontSize(14)
      doc.setTextColor(30, 64, 175)
      doc.text('2. Clinical Severity Assessment', 20, y); y += 8

      doc.setFontSize(10)
      doc.setTextColor(51, 65, 85)
      doc.text(`Severity Rating: ${sev.severity_level || 'N/A'}`, 25, y); y += 6
      doc.text(`Predicted Motor UPDRS: ${sev.motor_updrs != null ? sev.motor_updrs.toFixed(2) : 'N/A'}`, 25, y); y += 6
      doc.text(`Predicted Total UPDRS: ${sev.total_updrs != null ? sev.total_updrs.toFixed(2) : 'N/A'}`, 25, y); y += 12

      // SHAP Key Features
      const shapFeats = detail.shap?.top_features || []
      if (shapFeats.length > 0) {
        doc.setFontSize(14)
        doc.setTextColor(30, 64, 175)
        doc.text('3. Key Biomarker Drivers (SHAP Explanations)', 20, y); y += 8

        doc.setFontSize(9)
        doc.setTextColor(71, 85, 105)
        shapFeats.slice(0, 7).forEach((f: any) => {
          const sign = f.value > 0 ? '+' : ''
          doc.text(`• ${f.feature || f.name}: ${sign}${Number(f.value).toFixed(4)}`, 25, y)
          y += 5.5
        })
      }

      // Footer
      doc.setFontSize(8)
      doc.setTextColor(148, 163, 184)
      doc.text('Notice: AI assessment tool for clinical support and medical research. Not a stand-alone diagnosis.', 20, 280)
      doc.text('ParkinsonXAI System — Secure Administrator Record Export', 20, 285)

      doc.save(`parkinsonxai_report_${detail.filename || predId}.pdf`)
    } catch {
      alert('Failed to generate PDF. Please ensure record exists.')
    } finally {
      setDownloading(null)
    }
  }

  function downloadBlob(content: string, mimeType: string, filename: string) {
    const blob = new Blob([content], { type: mimeType })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = filename
    a.click()
    URL.revokeObjectURL(url)
  }

  if (!isAdmin || user?.email?.toLowerCase() !== 'suripallapothu18@gmail.com') {
    return null
  }

  return (
    <div className="page" style={{ minHeight: '100vh', background: 'var(--bg-primary)' }}>
      <div className="container" style={{ maxWidth: 1240, margin: '0 auto', padding: '32px 16px' }}>

        {/* Top Header */}
        <div style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 16,
          marginBottom: 28,
        }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 6 }}>
              <span style={{
                background: 'linear-gradient(135deg, #7c3aed, #a855f7)',
                color: '#ffffff',
                padding: '4px 12px',
                borderRadius: 20,
                fontSize: '0.75rem',
                fontWeight: 700,
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                boxShadow: '0 2px 8px rgba(124, 58, 237, 0.3)',
              }}>
                🛡️ Master Admin Portal
              </span>
              <span style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                Authenticated as <strong style={{ color: '#a855f7' }}>{user.email}</strong>
              </span>
            </div>
            <h1 style={{ fontSize: '1.9rem', fontWeight: 800, margin: 0, letterSpacing: '-0.02em' }}>
              System Management & Clinical Records
            </h1>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <button
              onClick={fetchData}
              className="btn-secondary"
              style={{ display: 'inline-flex', alignItems: 'center', gap: 6, padding: '9px 16px', fontSize: '0.84rem' }}
              title="Refresh database records"
            >
              🔄 Refresh
            </button>
            <button
              onClick={() => { logout(); navigate('/') }}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                padding: '9px 18px',
                fontSize: '0.84rem',
                borderRadius: 'var(--radius-md)',
                background: 'rgba(239, 68, 68, 0.1)',
                border: '1px solid rgba(239, 68, 68, 0.3)',
                color: '#ef4444',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              🚪 Exit Admin
            </button>
          </div>
        </div>

        {/* Success / Alert Toast */}
        {successMsg && (
          <div style={{
            padding: '12px 20px',
            marginBottom: 20,
            borderRadius: 12,
            background: 'rgba(16, 185, 129, 0.15)',
            border: '1px solid rgba(16, 185, 129, 0.35)',
            color: '#34d399',
            fontSize: '0.88rem',
            fontWeight: 600,
            display: 'flex',
            alignItems: 'center',
            gap: 10,
            animation: 'fadeIn 0.3s ease',
          }}>
            <span>✅</span>
            <span>{successMsg}</span>
          </div>
        )}

        {/* System & Records Stats Grid */}
        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
          gap: 16,
          marginBottom: 24,
        }}>
          <div className="glass-card" style={{ padding: '20px 22px' }}>
            <div style={{ fontSize: '0.74rem', textTransform: 'uppercase', color: 'var(--text-muted)', fontWeight: 700, letterSpacing: '0.06em' }}>
              Total Voice Scans
            </div>
            <div style={{ fontSize: '2rem', fontWeight: 800, color: 'var(--text-primary)', marginTop: 4 }}>
              {data ? data.total : '—'}
            </div>
            <div style={{ fontSize: '0.78rem', color: '#38bdf8', marginTop: 4 }}>
              Stored in MongoDB Atlas
            </div>
          </div>

          <div className="glass-card" style={{ padding: '20px 22px' }}>
            <div style={{ fontSize: '0.74rem', textTransform: 'uppercase', color: 'var(--text-muted)', fontWeight: 700, letterSpacing: '0.06em' }}>
              Parkinson Cases
            </div>
            <div style={{ fontSize: '2rem', fontWeight: 800, color: '#f87171', marginTop: 4 }}>
              {stats?.parkinson_count != null ? stats.parkinson_count : '—'}
            </div>
            <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 4 }}>
              Positive screenings
            </div>
          </div>

          <div className="glass-card" style={{ padding: '20px 22px' }}>
            <div style={{ fontSize: '0.74rem', textTransform: 'uppercase', color: 'var(--text-muted)', fontWeight: 700, letterSpacing: '0.06em' }}>
              Healthy Controls
            </div>
            <div style={{ fontSize: '2rem', fontWeight: 800, color: '#34d399', marginTop: 4 }}>
              {stats?.healthy_count != null ? stats.healthy_count : '—'}
            </div>
            <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 4 }}>
              Negative screenings
            </div>
          </div>

          <div className="glass-card" style={{ padding: '20px 22px' }}>
            <div style={{ fontSize: '0.74rem', textTransform: 'uppercase', color: 'var(--text-muted)', fontWeight: 700, letterSpacing: '0.06em' }}>
              ML Engines Active
            </div>
            <div style={{ fontSize: '1.25rem', fontWeight: 700, color: '#a855f7', marginTop: 8 }}>
              LightGBM + ExtraTrees
            </div>
            <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 4 }}>
              Status: Operational (100%)
            </div>
          </div>
        </div>

        {/* Filter and Bulk Action Bar */}
        <div className="glass-card" style={{ padding: '18px 24px', marginBottom: 20 }}>
          <div style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: 14,
            alignItems: 'center',
            justifyContent: 'space-between',
          }}>
            {/* Search & Label filter */}
            <div style={{ display: 'flex', gap: 12, flex: 1, minWidth: 280, flexWrap: 'wrap' }}>
              <div style={{ flex: 1, minWidth: 180 }}>
                <input
                  placeholder="🔍 Search by audio filename..."
                  value={search}
                  onChange={e => setSearch(e.target.value)}
                  style={{
                    width: '100%',
                    padding: '9px 14px',
                    borderRadius: 10,
                    border: '1px solid var(--border)',
                    background: 'var(--bg-secondary)',
                    color: 'var(--text-primary)',
                    fontSize: '0.86rem',
                    outline: 'none',
                  }}
                />
              </div>

              <div>
                <select
                  value={labelFilter}
                  onChange={e => setLabelFilter(e.target.value)}
                  style={{
                    padding: '9px 14px',
                    borderRadius: 10,
                    border: '1px solid var(--border)',
                    background: 'var(--bg-secondary)',
                    color: 'var(--text-primary)',
                    fontSize: '0.86rem',
                    outline: 'none',
                    cursor: 'pointer',
                  }}
                >
                  <option value="">All Diagnoses</option>
                  <option value="Parkinson">Parkinson</option>
                  <option value="Healthy">Healthy</option>
                </select>
              </div>

              {(search || labelFilter) && (
                <button
                  onClick={() => { setSearch(''); setLabelFilter('') }}
                  className="btn-secondary"
                  style={{ padding: '8px 14px', fontSize: '0.82rem' }}
                >
                  ✕ Clear Filter
                </button>
              )}
            </div>

            {/* Export & Bulk Delete Buttons */}
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              <button
                className="btn-secondary"
                onClick={exportAllCSV}
                disabled={!data?.items.length}
                style={{ fontSize: '0.82rem', padding: '9px 16px', display: 'flex', alignItems: 'center', gap: 6 }}
              >
                📊 Export All CSV
              </button>

              {selectedItems.size > 0 && (
                <>
                  <button
                    className="btn-secondary"
                    onClick={exportSelectedCSV}
                    style={{ fontSize: '0.82rem', padding: '9px 16px', display: 'flex', alignItems: 'center', gap: 6 }}
                  >
                    📦 Export Selected ({selectedItems.size})
                  </button>

                  <button
                    onClick={handleDeleteSelected}
                    disabled={isBulkDeleting}
                    style={{
                      fontSize: '0.82rem',
                      padding: '9px 16px',
                      borderRadius: 'var(--radius-sm)',
                      background: 'rgba(239, 68, 68, 0.15)',
                      border: '1px solid rgba(239, 68, 68, 0.35)',
                      color: '#f87171',
                      fontWeight: 600,
                      cursor: isBulkDeleting ? 'not-allowed' : 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      gap: 6,
                    }}
                  >
                    {isBulkDeleting ? '⏳ Deleting...' : `🗑️ Delete Selected (${selectedItems.size})`}
                  </button>
                </>
              )}
            </div>
          </div>
        </div>

        {/* Records Table */}
        <div className="glass-card" style={{ padding: '24px', overflow: 'hidden' }}>
          {loading ? (
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: 220, gap: 12 }}>
              <div className="spinner" style={{ width: 36, height: 36 }} />
              <span style={{ color: 'var(--text-muted)', fontSize: '0.88rem' }}>Loading records from database...</span>
            </div>
          ) : error ? (
            <div style={{ padding: 32, textAlign: 'center', color: 'var(--negative)' }}>
              ⚠️ {error}
            </div>
          ) : !data || data.items.length === 0 ? (
            <div style={{ padding: 60, textAlign: 'center', color: 'var(--text-muted)' }}>
              <div style={{ fontSize: '2.5rem', marginBottom: 12 }}>📋</div>
              <p style={{ fontSize: '1rem', fontWeight: 600, color: 'var(--text-secondary)' }}>No records found</p>
              <p style={{ fontSize: '0.84rem', marginTop: 4 }}>Try clearing search filters or run a new voice analysis from the home page.</p>
            </div>
          ) : (
            <>
              <div style={{ overflowX: 'auto' }}>
                <table className="data-table" style={{ width: '100%' }}>
                  <thead>
                    <tr>
                      <th style={{ width: 44, textAlign: 'center' }}>
                        <input
                          type="checkbox"
                          checked={selectedItems.size === data.items.length && data.items.length > 0}
                          onChange={selectAll}
                          style={{ cursor: 'pointer' }}
                        />
                      </th>
                      <th>Audio File</th>
                      <th>Diagnosis</th>
                      <th style={{ textAlign: 'right' }}>Confidence</th>
                      <th>Severity</th>
                      <th style={{ textAlign: 'right' }}>Motor UPDRS</th>
                      <th>Recorded At</th>
                      <th style={{ textAlign: 'center' }}>Admin Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.items.map(item => {
                      const isParkinson = item.detection_label === 'Parkinson'
                      const date = new Date(item.timestamp)
                      const isDeletingThis = deletingId === item.prediction_id

                      return (
                        <tr key={item.prediction_id}>
                          <td style={{ textAlign: 'center' }}>
                            <input
                              type="checkbox"
                              checked={selectedItems.has(item.prediction_id)}
                              onChange={() => toggleSelect(item.prediction_id)}
                              style={{ cursor: 'pointer' }}
                            />
                          </td>

                          <td style={{ maxWidth: 220, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            <span title={item.filename} style={{ color: 'var(--text-primary)', fontSize: '0.84rem', fontWeight: 500 }}>
                              🎵 {item.filename}
                            </span>
                          </td>

                          <td>
                            {item.detection_label ? (
                              <span
                                className={`badge ${isParkinson ? 'badge-parkinson' : 'badge-healthy'}`}
                                style={{ fontSize: '0.72rem', fontWeight: 600 }}
                              >
                                {item.detection_label}
                              </span>
                            ) : (
                              '—'
                            )}
                          </td>

                          <td style={{ textAlign: 'right' }}>
                            {item.confidence != null ? (
                              <span style={{ color: isParkinson ? '#f87171' : '#34d399', fontWeight: 700, fontSize: '0.84rem' }}>
                                {(item.confidence * 100).toFixed(1)}%
                              </span>
                            ) : (
                              '—'
                            )}
                          </td>

                          <td>
                            {item.severity_level ? (
                              <span style={{
                                fontSize: '0.76rem',
                                fontWeight: 600,
                                color: item.severity_level === 'Mild' ? 'var(--positive)' :
                                  item.severity_level === 'Moderate' ? 'var(--warning)' : 'var(--negative)',
                              }}>
                                {item.severity_level}
                              </span>
                            ) : (
                              '—'
                            )}
                          </td>

                          <td style={{ textAlign: 'right', color: 'var(--text-secondary)', fontSize: '0.84rem' }}>
                            {item.motor_updrs != null ? item.motor_updrs.toFixed(1) : '—'}
                          </td>

                          <td style={{ fontSize: '0.75rem', color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                            {date.toLocaleDateString()} {date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                          </td>

                          <td style={{ textAlign: 'center' }}>
                            <div style={{ display: 'inline-flex', gap: 6, alignItems: 'center' }}>
                              {/* PDF Export */}
                              <button
                                onClick={() => downloadPredictionPDF(item.prediction_id)}
                                disabled={downloading === item.prediction_id}
                                style={{
                                  padding: '5px 10px',
                                  borderRadius: 8,
                                  border: '1px solid rgba(59, 130, 246, 0.3)',
                                  background: 'rgba(59, 130, 246, 0.08)',
                                  color: '#38bdf8',
                                  fontSize: '0.74rem',
                                  fontWeight: 600,
                                  cursor: downloading === item.prediction_id ? 'not-allowed' : 'pointer',
                                  opacity: downloading === item.prediction_id ? 0.6 : 1,
                                  display: 'flex',
                                  alignItems: 'center',
                                  gap: 4,
                                }}
                                title="Download PDF Report"
                              >
                                {downloading === item.prediction_id ? '⏳' : '📥'} PDF
                              </button>

                              {/* View Full Result */}
                              <button
                                onClick={() => {
                                  parkinsonApi.predictionDetail(item.prediction_id)
                                    .then(r => {
                                      localStorage.setItem('xai_last_result', JSON.stringify(r.data))
                                      navigate('/results', { state: { result: r.data } })
                                    })
                                    .catch(() => {
                                      alert('Failed to load prediction details. Please try again.')
                                    })
                                }}
                                style={{
                                  padding: '5px 10px',
                                  borderRadius: 8,
                                  border: '1px solid rgba(124, 58, 237, 0.3)',
                                  background: 'rgba(124, 58, 237, 0.08)',
                                  color: '#a855f7',
                                  fontSize: '0.74rem',
                                  fontWeight: 600,
                                  cursor: 'pointer',
                                }}
                                title="View detailed analysis & SHAP"
                              >
                                👁️ View
                              </button>

                              {/* Delete Record */}
                              <button
                                onClick={() => handleDeleteSingle(item.prediction_id)}
                                disabled={isDeletingThis}
                                style={{
                                  padding: '5px 10px',
                                  borderRadius: 8,
                                  border: '1px solid rgba(239, 68, 68, 0.3)',
                                  background: 'rgba(239, 68, 68, 0.08)',
                                  color: '#f87171',
                                  fontSize: '0.74rem',
                                  fontWeight: 600,
                                  cursor: isDeletingThis ? 'not-allowed' : 'pointer',
                                  opacity: isDeletingThis ? 0.5 : 1,
                                }}
                                title="Delete record from database"
                              >
                                {isDeletingThis ? '⏳' : '🗑️'}
                              </button>
                            </div>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>

              {/* Pagination Controls */}
              {data.total_pages > 1 && (
                <div style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  marginTop: 24,
                  paddingTop: 16,
                  borderTop: '1px solid var(--border)',
                  flexWrap: 'wrap',
                  gap: 12,
                }}>
                  <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', margin: 0 }}>
                    Showing {data.items.length} of {data.total} records · Page {data.page} of {data.total_pages}
                  </p>
                  <div style={{ display: 'flex', gap: 8 }}>
                    <button
                      className="btn-secondary"
                      style={{ padding: '6px 16px', fontSize: '0.8rem' }}
                      disabled={page <= 1}
                      onClick={() => setPage(p => p - 1)}
                    >
                      ← Previous
                    </button>
                    <button
                      className="btn-secondary"
                      style={{ padding: '6px 16px', fontSize: '0.8rem' }}
                      disabled={page >= data.total_pages}
                      onClick={() => setPage(p => p + 1)}
                    >
                      Next →
                    </button>
                  </div>
                </div>
              )}
            </>
          )}
        </div>

        {/* MongoDB Login Activity Logs */}
        <div className="glass-card" style={{ padding: '24px', marginTop: 24, overflow: 'hidden' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16, flexWrap: 'wrap', gap: 10 }}>
            <div>
              <h2 style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)', margin: 0 }}>
                🔐 MongoDB Login Activity Logs
              </h2>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: 4 }}>
                Stored in MongoDB collection <code style={{ color: 'var(--text-accent)' }}>parkinson_xai.logins</code> ({loginTotal} total events)
              </p>
            </div>
          </div>

          {loginLogs.length === 0 ? (
            <div style={{ padding: 32, textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.86rem' }}>
              No login events recorded yet. Sign in or register to view live MongoDB login logs.
            </div>
          ) : (
            <div style={{ overflowX: 'auto' }}>
              <table className="data-table" style={{ width: '100%' }}>
                <thead>
                  <tr>
                    <th>Email</th>
                    <th>Name</th>
                    <th>Type</th>
                    <th>Role</th>
                    <th>Status</th>
                    <th>Details</th>
                    <th>Timestamp</th>
                  </tr>
                </thead>
                <tbody>
                  {loginLogs.map(log => {
                    const isSuccess = log.status === 'success'
                    const dt = new Date(log.timestamp)
                    return (
                      <tr key={log.id}>
                        <td style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                          {log.email}
                        </td>
                        <td style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                          {log.name || '—'}
                        </td>
                        <td style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                          {log.login_type}
                        </td>
                        <td style={{ fontSize: '0.78rem', color: log.role === 'admin' ? '#a855f7' : 'var(--text-secondary)', fontWeight: log.role === 'admin' ? 700 : 500 }}>
                          {log.role || '—'}
                        </td>
                        <td>
                          <span
                            className={`badge ${isSuccess ? 'badge-healthy' : 'badge-parkinson'}`}
                            style={{ fontSize: '0.7rem', fontWeight: 700 }}
                          >
                            {isSuccess ? 'SUCCESS' : 'FAILED'}
                          </span>
                        </td>
                        <td style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                          {log.reason || 'Verified'}
                        </td>
                        <td style={{ fontSize: '0.75rem', color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                          {dt.toLocaleDateString()} {dt.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
