import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import Navigation from './components/Navigation'
import ProtectedRoute from './components/ProtectedRoute'
import LandingPage from './pages/LandingPage'
import HomePage from './pages/HomePage'
import ResultsPage from './pages/ResultsPage'
import DashboardPage from './pages/DashboardPage'
import HistoryPage from './pages/HistoryPage'
import SHAPExplainabilityPage from './pages/SHAPExplainabilityPage'
import ResearchOverviewPage from './pages/ResearchOverviewPage'
import LoginPage from './pages/LoginPage'
import SignUpPage from './pages/SignUpPage'
import AdminLoginPage from './pages/AdminLoginPage'
import AdminDashboardPage from './pages/AdminDashboardPage'
import { ThemeProvider } from './contexts/ThemeContext'
import { AuthProvider } from './contexts/AuthContext'
import './index.css'

export default function App() {
  return (
    <ThemeProvider>
      <AuthProvider>
        <BrowserRouter>
          <Navigation />
          <Routes>
            {/* Public Landing page */}
            <Route path="/" element={<LandingPage />} />

            {/* Public Auth routes */}
            <Route path="/login" element={<LoginPage />} />
            <Route path="/signup" element={<SignUpPage />} />
            <Route path="/admin-login" element={<AdminLoginPage />} />

            {/* Protected Core Analysis routes (Must be signed in) */}
            <Route
              path="/analyze"
              element={
                <ProtectedRoute>
                  <HomePage />
                </ProtectedRoute>
              }
            />
            <Route
              path="/results"
              element={
                <ProtectedRoute>
                  <ResultsPage />
                </ProtectedRoute>
              }
            />
            <Route
              path="/dashboard"
              element={
                <ProtectedRoute>
                  <DashboardPage />
                </ProtectedRoute>
              }
            />
            <Route
              path="/history"
              element={
                <ProtectedRoute>
                  <HistoryPage />
                </ProtectedRoute>
              }
            />
            <Route
              path="/shap"
              element={
                <ProtectedRoute>
                  <SHAPExplainabilityPage />
                </ProtectedRoute>
              }
            />
            <Route
              path="/research"
              element={
                <ProtectedRoute>
                  <ResearchOverviewPage />
                </ProtectedRoute>
              }
            />

            {/* Restricted Admin Route */}
            <Route path="/admin" element={<AdminDashboardPage />} />

            {/* Fallbacks */}
            <Route path="/model-performance" element={<Navigate to="/dashboard" replace />} />
            <Route path="/updrs" element={<Navigate to="/dashboard" replace />} />
            <Route path="/datasets" element={<Navigate to="/dashboard" replace />} />
            <Route path="/features" element={<Navigate to="/shap" replace />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </BrowserRouter>
      </AuthProvider>
    </ThemeProvider>
  )
}
