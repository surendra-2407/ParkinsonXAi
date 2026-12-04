/**
 * wavEncoder.ts
 * Converts raw Web Audio PCM samples or browser audio blobs into a valid
 * 16-bit mono PCM WAV File (22050 Hz) with zero external dependencies.
 */

const TARGET_SAMPLE_RATE = 22050

function resampleLinear(samples: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate || samples.length === 0) return samples
  const ratio = fromRate / toRate
  const newLength = Math.max(1, Math.round(samples.length / ratio))
  const result = new Float32Array(newLength)
  for (let i = 0; i < newLength; i++) {
    const pos = i * ratio
    const idx = Math.floor(pos)
    const frac = pos - idx
    const s0 = samples[idx] ?? 0
    const s1 = samples[Math.min(idx + 1, samples.length - 1)] ?? s0
    result[i] = s0 + (s1 - s0) * frac
  }
  return result
}

export function encodePcmToWavFile(
  chunks: Float32Array[],
  inputSampleRate: number,
  filename = 'live_recording.wav',
): File {
  const totalLength = chunks.reduce((sum, c) => sum + c.length, 0)
  if (totalLength === 0) {
    throw new Error('No microphone audio samples were captured.')
  }

  const merged = new Float32Array(totalLength)
  let offset = 0
  for (const chunk of chunks) {
    merged.set(chunk, offset)
    offset += chunk.length
  }

  const resampled = resampleLinear(merged, inputSampleRate, TARGET_SAMPLE_RATE)
  const wavBlob = encodeWav(resampled, TARGET_SAMPLE_RATE)
  return new File([wavBlob], filename, { type: 'audio/wav' })
}

export async function blobToWav(blob: Blob): Promise<File> {
  if (blob.size === 0) {
    throw new Error('Recorded audio blob is empty.')
  }

  // Decode using native AudioContext sample rate (avoids EncodingError on Windows drivers)
  const arrayBuffer = await blob.arrayBuffer()
  const audioCtx = new AudioContext()

  let audioBuffer: AudioBuffer
  try {
    audioBuffer = await audioCtx.decodeAudioData(arrayBuffer)
  } catch (e) {
    await audioCtx.close().catch(() => {})
    throw new Error(`Cannot decode audio: ${e}`)
  }

  // Mix down to mono
  let samples: Float32Array
  if (audioBuffer.numberOfChannels === 1) {
    samples = audioBuffer.getChannelData(0)
  } else {
    const length = audioBuffer.length
    samples = new Float32Array(length)
    for (let ch = 0; ch < audioBuffer.numberOfChannels; ch++) {
      const chData = audioBuffer.getChannelData(ch)
      for (let i = 0; i < length; i++) {
        samples[i] += chData[i] / audioBuffer.numberOfChannels
      }
    }
  }

  const sourceRate = audioBuffer.sampleRate
  await audioCtx.close().catch(() => {})

  const resampled = resampleLinear(samples, sourceRate, TARGET_SAMPLE_RATE)
  const wavBlob = encodeWav(resampled, TARGET_SAMPLE_RATE)
  return new File([wavBlob], 'live_recording.wav', { type: 'audio/wav' })
}

function encodeWav(samples: Float32Array, sampleRate: number): Blob {
  const numChannels = 1
  const bitDepth = 16
  const bytesPerSample = bitDepth / 8
  const blockAlign = numChannels * bytesPerSample
  const byteRate = sampleRate * blockAlign
  const dataSize = samples.length * bytesPerSample
  const headerSize = 44

  const buffer = new ArrayBuffer(headerSize + dataSize)
  const view = new DataView(buffer)

  // RIFF chunk
  writeStr(view, 0, 'RIFF')
  view.setUint32(4, 36 + dataSize, true)
  writeStr(view, 8, 'WAVE')

  // fmt chunk
  writeStr(view, 12, 'fmt ')
  view.setUint32(16, 16, true)          // chunk size
  view.setUint16(20, 1, true)           // PCM format
  view.setUint16(22, numChannels, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, byteRate, true)
  view.setUint16(32, blockAlign, true)
  view.setUint16(34, bitDepth, true)

  // data chunk
  writeStr(view, 36, 'data')
  view.setUint32(40, dataSize, true)

  // Write PCM samples (float → int16)
  let offset = 44
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true)
    offset += 2
  }

  return new Blob([buffer], { type: 'audio/wav' })
}

function writeStr(view: DataView, offset: number, str: string) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i))
  }
}
