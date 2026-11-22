/**
 * BrainScene3D.tsx
 * Full 3D animated brain neural network using React Three Fiber.
 * Used as the hero visual on the Landing page.
 */
import { useRef, useMemo } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { Sphere, MeshDistortMaterial, Float } from '@react-three/drei'
import * as THREE from 'three'

/* ── Neural node ── */
function NeuralNode({ pos, color, size }: { pos: [number, number, number]; color: string; size: number }) {
  const ref = useRef<THREE.Mesh>(null!)
  useFrame(({ clock }) => {
    if (!ref.current) return
    ref.current.position.y = pos[1] + Math.sin(clock.getElapsedTime() * 1.5 + pos[0]) * 0.15
  })
  return (
    <mesh ref={ref} position={pos}>
      <sphereGeometry args={[size, 10, 10]} />
      <meshStandardMaterial
        color={color}
        emissive={color}
        emissiveIntensity={1.2}
        roughness={0.2}
        metalness={0.6}
        transparent
        opacity={0.9}
      />
    </mesh>
  )
}

/* ── Synaptic connection line ── */
function Synapse({ start, end, color }: { start: [number,number,number]; end: [number,number,number]; color: string }) {
  const ref = useRef<THREE.LineSegments>(null!)

  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(...start),
      new THREE.Vector3(...end),
    ])
    return g
  }, [start, end])

  useFrame(({ clock }) => {
    if (!ref.current?.material) return
    const m = ref.current.material as THREE.LineBasicMaterial
    m.opacity = 0.15 + 0.2 * Math.abs(Math.sin(clock.getElapsedTime() * 1.8))
  })

  return (
    <lineSegments ref={ref} geometry={geometry}>
      <lineBasicMaterial color={color} transparent opacity={0.25} linewidth={1} />
    </lineSegments>
  )
}

/* ── Main brain scene ── */
function BrainMesh() {
  const brainRef = useRef<THREE.Group>(null!)

  useFrame(({ clock }) => {
    if (!brainRef.current) return
    brainRef.current.rotation.y = clock.getElapsedTime() * 0.18
    brainRef.current.rotation.x = Math.sin(clock.getElapsedTime() * 0.3) * 0.08
  })

  const nodes: { pos: [number, number, number]; color: string; size: number }[] = [
    { pos: [0, 0, 0],       color: '#60a5fa', size: 0.55 },
    { pos: [1.8, 0.8, 0.5], color: '#a78bfa', size: 0.35 },
    { pos: [-1.6, 0.5, 0.3],color: '#22d3ee', size: 0.30 },
    { pos: [0.6, -1.5, 0.8],color: '#34d399', size: 0.28 },
    { pos: [-0.8,-1.2, 0.4],color: '#f472b6', size: 0.25 },
    { pos: [2.2,-0.6, 0.0], color: '#fbbf24', size: 0.22 },
    { pos: [-2.0,-0.4,-0.3],color: '#60a5fa', size: 0.22 },
    { pos: [0.4, 1.9,-0.5], color: '#a78bfa', size: 0.20 },
    { pos: [-0.5, 2.1, 0.2],color: '#22d3ee', size: 0.20 },
    { pos: [1.2, 1.4,-0.8], color: '#34d399', size: 0.18 },
    { pos: [-1.4, 1.2,-0.6],color: '#f472b6', size: 0.18 },
    { pos: [2.8, 0.2,-0.5], color: '#fbbf24', size: 0.15 },
    { pos: [-2.5, 0.8, 0.5],color: '#60a5fa', size: 0.15 },
  ]

  const connections = [
    [0,1],[0,2],[0,3],[0,4],[1,5],[2,6],[1,7],[2,8],[7,9],[8,10],[5,11],[6,12],[3,4],[7,8],[1,2]
  ]

  return (
    <group ref={brainRef}>
      {nodes.map((n, i) => (
        <NeuralNode key={i} pos={n.pos} color={n.color} size={n.size} />
      ))}
      {connections.map(([a, b], i) => (
        <Synapse key={i} start={nodes[a].pos} end={nodes[b].pos} color={nodes[Math.min(a,b)].color} />
      ))}
    </group>
  )
}

/* ── Outer glow shell ── */
function GlowShell() {
  const ref = useRef<THREE.Mesh>(null!)
  useFrame(({ clock }) => {
    if (!ref.current) return
    const s = 1 + Math.sin(clock.getElapsedTime() * 0.8) * 0.03
    ref.current.scale.setScalar(s)
  })
  return (
    <Float speed={1.5} rotationIntensity={0.1} floatIntensity={0.4}>
      <Sphere args={[3.2, 32, 32]} ref={ref}>
        <MeshDistortMaterial
          color="#0f172a"
          emissive="#1e3a5f"
          emissiveIntensity={0.4}
          transparent
          opacity={0.12}
          distort={0.25}
          speed={1.5}
          wireframe={false}
        />
      </Sphere>
    </Float>
  )
}

/* ── Exported canvas ── */
export default function BrainScene3D({ height = '420px' }: { height?: string }) {
  return (
    <div style={{ width: '100%', height, position: 'relative' }}>
      <Canvas camera={{ position: [0, 0, 7], fov: 55 }} gl={{ antialias: true, alpha: true }} style={{ background: 'transparent' }}>
        <ambientLight intensity={0.6} />
        <pointLight position={[5, 5, 5]} intensity={2} color="#60a5fa" />
        <pointLight position={[-5, -3, 3]} intensity={1.5} color="#a78bfa" />
        <pointLight position={[0, 5, -5]} intensity={1} color="#22d3ee" />
        <GlowShell />
        <BrainMesh />
      </Canvas>
    </div>
  )
}
