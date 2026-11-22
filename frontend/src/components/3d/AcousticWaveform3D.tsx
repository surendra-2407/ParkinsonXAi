import { useRef, useMemo } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { useTheme } from '../../contexts/ThemeContext'

/* ── Interactive 3D Audio Frequency Wave Mesh ── */
function DynamicWaveField({ isDark }: { isDark: boolean }) {
  const meshRef = useRef<THREE.Mesh>(null!)
  const wireRef = useRef<THREE.Mesh>(null!)

  const cols = 55
  const rows = 45
  const count = cols * rows

  const { geometry, originalPositions } = useMemo(() => {
    const geo = new THREE.PlaneGeometry(28, 18, cols - 1, rows - 1)
    const pos = geo.attributes.position
    const orig = new Float32Array(pos.array.length)
    orig.set(pos.array)
    return { geometry: geo, originalPositions: orig }
  }, [cols, rows])

  useFrame(({ clock, pointer }) => {
    if (!meshRef.current) return
    const t = clock.getElapsedTime() * 1.5
    const pos = geometry.attributes.position
    const orig = originalPositions

    for (let i = 0; i < count; i++) {
      const u = (i % cols) / cols
      const v = Math.floor(i / cols) / rows

      // Multi-harmonic audio frequency wave simulation
      const w1 = Math.sin(u * 6.5 + t * 1.1) * 0.55
      const w2 = Math.cos(v * 5.0 - t * 0.8) * 0.40
      const w3 = Math.sin((u * 3 + v * 4) + t * 1.4) * 0.30
      const mouseDist = Math.hypot(pointer.x - (u - 0.5) * 2, pointer.y - (v - 0.5) * 2)
      const mouseReaction = Math.max(0, 1 - mouseDist * 0.9) * 0.8

      const zIdx = i * 3 + 2
      pos.array[zIdx] = orig[zIdx] + w1 + w2 + w3 + mouseReaction
    }
    pos.needsUpdate = true

    // Responsive fluid tilt
    const targetRotX = -0.78 + pointer.y * 0.08
    const targetRotZ = pointer.x * 0.10
    const targetRotY = Math.sin(t * 0.25) * 0.06

    meshRef.current.rotation.x = THREE.MathUtils.lerp(meshRef.current.rotation.x, targetRotX, 0.08)
    meshRef.current.rotation.z = THREE.MathUtils.lerp(meshRef.current.rotation.z, targetRotZ, 0.08)
    meshRef.current.rotation.y = THREE.MathUtils.lerp(meshRef.current.rotation.y, targetRotY, 0.08)

    if (wireRef.current) {
      wireRef.current.rotation.x = meshRef.current.rotation.x
      wireRef.current.rotation.z = meshRef.current.rotation.z
      wireRef.current.rotation.y = meshRef.current.rotation.y
    }
  })

  // Theme-aware colors
  const solidColor = isDark ? '#0284c7' : '#93c5fd'
  const emissiveCol = isDark ? '#0369a1' : '#60a5fa'
  const wireColor  = isDark ? '#38bdf8' : '#2563eb'

  return (
    <group position={[0, -0.8, -1]}>
      {/* Translucent depth mesh */}
      <mesh ref={meshRef} geometry={geometry}>
        <meshStandardMaterial
          color={solidColor}
          emissive={emissiveCol}
          emissiveIntensity={isDark ? 0.45 : 0.15}
          roughness={0.3}
          metalness={0.7}
          transparent
          opacity={isDark ? 0.28 : 0.18}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Acoustic frequency grid lines */}
      <mesh ref={wireRef} geometry={geometry}>
        <meshBasicMaterial
          color={wireColor}
          wireframe
          transparent
          opacity={isDark ? 0.35 : 0.22}
        />
      </mesh>
    </group>
  )
}

/* ── Floating Bio-Acoustic Particles ── */
function AmbientParticles({ isDark }: { isDark: boolean }) {
  const pointsRef = useRef<THREE.Points>(null!)
  const count = 450

  const { positions, colors } = useMemo(() => {
    const pos = new Float32Array(count * 3)
    const col = new Float32Array(count * 3)
    const palette = isDark
      ? [new THREE.Color('#38bdf8'), new THREE.Color('#818cf8'), new THREE.Color('#34d399')]
      : [new THREE.Color('#2563eb'), new THREE.Color('#0284c7'), new THREE.Color('#059669')]

    for (let i = 0; i < count; i++) {
      pos[i * 3]     = (Math.random() - 0.5) * 26
      pos[i * 3 + 1] = (Math.random() - 0.5) * 16
      pos[i * 3 + 2] = (Math.random() - 0.5) * 10
      const c = palette[Math.floor(Math.random() * palette.length)]
      col[i * 3]     = c.r
      col[i * 3 + 1] = c.g
      col[i * 3 + 2] = c.b
    }
    return { positions: pos, colors: col }
  }, [isDark])

  useFrame(({ clock }) => {
    if (!pointsRef.current) return
    const t = clock.getElapsedTime() * 0.15
    pointsRef.current.rotation.y = t * 0.2
    pointsRef.current.rotation.x = Math.sin(t * 0.3) * 0.08
  })

  return (
    <points ref={pointsRef}>
      <bufferGeometry>
        <bufferAttribute
          attach="attributes-position"
          count={positions.length / 3}
          array={positions}
          itemSize={3}
        />
        <bufferAttribute
          attach="attributes-color"
          count={colors.length / 3}
          array={colors}
          itemSize={3}
        />
      </bufferGeometry>
      <pointsMaterial
        size={0.09}
        vertexColors
        transparent
        opacity={isDark ? 0.65 : 0.45}
        sizeAttenuation
      />
    </points>
  )
}

export default function AcousticWaveform3D() {
  const { theme } = useTheme()
  const isDark = theme === 'dark'

  return (
    <div
      style={{
        position: 'absolute',
        inset: 0,
        width: '100%',
        height: '100%',
        zIndex: 0,
        pointerEvents: 'none',
        overflow: 'hidden',
        maskImage: 'radial-gradient(ellipse 90% 70% at 50% 40%, black 50%, transparent 100%)',
        WebkitMaskImage: 'radial-gradient(ellipse 90% 70% at 50% 40%, black 50%, transparent 100%)',
      }}
    >
      <Canvas
        camera={{ position: [0, 2.5, 9], fov: 52 }}
        gl={{ antialias: true, alpha: true }}
        style={{ background: 'transparent', width: '100%', height: '100%' }}
      >
        <ambientLight intensity={isDark ? 0.7 : 1.0} />
        <pointLight position={[8, 8, 8]} intensity={isDark ? 2.5 : 2} color="#38bdf8" />
        <pointLight position={[-8, -5, 5]} intensity={isDark ? 2 : 1.5} color="#818cf8" />
        <DynamicWaveField isDark={isDark} />
        <AmbientParticles isDark={isDark} />
      </Canvas>
    </div>
  )
}
