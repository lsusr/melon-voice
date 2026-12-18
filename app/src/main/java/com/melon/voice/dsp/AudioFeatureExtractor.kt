package com.melon.voice.dsp

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-Kotlin 16 kHz DSP pipeline:
 * - Pre-emphasis + Hamming window (25 ms frame, 10 ms hop)
 * - Radix-2 Cooley-Tukey FFT (512-point)
 * - 40-band Mel filterbank (80 Hz - 7600 Hz)
 * - Type-II DCT -> 13 MFCCs + Delta + Delta-Delta (39 dims per frame)
 * - Energy + Zero-Crossing Rate Voice Activity Detection (VAD)
 */
object AudioFeatureExtractor {
    const val SAMPLE_RATE = 16000
    const val FRAME_SIZE = 400       // 25 ms at 16 kHz
    const val HOP_SIZE = 160         // 10 ms at 16 kHz
    const val FFT_SIZE = 512
    const val NUM_MEL_FILTERS = 40
    const val NUM_MFCC = 13

    private val hammingWindow: FloatArray by lazy {
        FloatArray(FRAME_SIZE) { n ->
            (0.54 - 0.46 * cos(2.0 * PI * n / (FRAME_SIZE - 1))).toFloat()
        }
    }

    private val melFilterBank: Array<FloatArray> by lazy {
        buildMelFilterBank(NUM_MEL_FILTERS, FFT_SIZE, SAMPLE_RATE, 80.0, 7600.0)
    }

    private val dctMatrix: Array<FloatArray> by lazy {
        Array(NUM_MFCC) { k ->
            FloatArray(NUM_MEL_FILTERS) { m ->
                cos(PI * k * (m + 0.5) / NUM_MEL_FILTERS).toFloat()
            }
        }
    }

    fun computeRms(pcm: ShortArray, count: Int = pcm.size): Float {
        if (count <= 0) return 0f
        var sumSq = 0.0
        for (i in 0 until count) {
            val v = pcm[i] / 32768.0
            sumSq += v * v
        }
        return sqrt(sumSq / count).toFloat()
    }

    fun isSpeechFrame(pcm: ShortArray, start: Int, length: Int, energyThreshold: Float = 0.015f): Boolean {
        var energy = 0.0
        var zeroCrossings = 0
        var prev = pcm[start]
        val end = minOf(pcm.size, start + length)
        val n = end - start
        if (n <= 1) return false
        for (i in start until end) {
            val s = pcm[i]
            val norm = s / 32768.0
            energy += norm * norm

            if ((s >= 0 && prev < 0) || (s < 0 && prev >= 0)) zeroCrossings++
            prev = s
        }
        val rms = sqrt(energy / n).toFloat()
        val zcr = zeroCrossings.toFloat() / n
        return rms >= energyThreshold && zcr in 0.01f..0.45f
    }

    /**
     * Extracts active speech frames as 39-dimensional MFCC (+delta +delta2) vectors.
     * Applies Cepstral Mean Variance Normalization (CMVN) for channel/mic robustness.
     */
    fun extractMfcc39(pcm: ShortArray, vadFilter: Boolean = true): List<FloatArray> {
        if (pcm.size < FRAME_SIZE) return emptyList()

        val staticFrames = ArrayList<FloatArray>()
        val real = DoubleArray(FFT_SIZE)
        val imag = DoubleArray(FFT_SIZE)
        val powerSpec = FloatArray(FFT_SIZE / 2 + 1)

        var offset = 0
        while (offset + FRAME_SIZE <= pcm.size) {
            if (!vadFilter || isSpeechFrame(pcm, offset, FRAME_SIZE)) {
                real.fill(0.0)
                imag.fill(0.0)
                var prev = if (offset > 0) pcm[offset - 1] / 32768.0 else 0.0
                for (i in 0 until FRAME_SIZE) {
                    val cur = pcm[offset + i] / 32768.0
                    val preEmph = cur - 0.97 * prev
                    prev = cur
                    real[i] = preEmph * hammingWindow[i]
                }

                fftInPlace(real, imag)

                for (k in 0..FFT_SIZE / 2) {
                    val magSq = real[k] * real[k] + imag[k] * imag[k]
                    powerSpec[k] = (magSq / FFT_SIZE).toFloat()
                }

                val logMel = FloatArray(NUM_MEL_FILTERS)
                for (m in 0 until NUM_MEL_FILTERS) {
                    var sum = 1e-10f
                    val weights = melFilterBank[m]
                    for (k in weights.indices) {
                        sum += powerSpec[k] * weights[k]
                    }
                    logMel[m] = ln(sum.toDouble()).toFloat()
                }

                val mfcc = FloatArray(NUM_MFCC)
                for (c in 0 until NUM_MFCC) {
                    var acc = 0f
                    val basis = dctMatrix[c]
                    for (m in 0 until NUM_MEL_FILTERS) {
                        acc += logMel[m] * basis[m]
                    }
                    mfcc[c] = acc
                }
                staticFrames.add(mfcc)
            }
            offset += HOP_SIZE
        }

        if (staticFrames.isEmpty()) return emptyList()

        val deltas = computeDeltas(staticFrames)
        val deltaDeltas = computeDeltas(deltas)

        val combined = List(staticFrames.size) { i ->
            FloatArray(NUM_MFCC * 3).also { out ->
                staticFrames[i].copyInto(out, 0)
                deltas[i].copyInto(out, NUM_MFCC)
                deltaDeltas[i].copyInto(out, NUM_MFCC * 2)
            }
        }
        return applyCmvn(combined)
    }

    private fun computeDeltas(frames: List<FloatArray>, span: Int = 2): List<FloatArray> {
        val tCount = frames.size
        val dim = frames[0].size
        var denom = 0f
        for (n in 1..span) denom += 2f * n * n
        return List(tCount) { t ->
            FloatArray(dim) { d ->
                var num = 0f
                for (n in 1..span) {
                    val prev = frames[max(0, t - n)][d]
                    val next = frames[minOf(tCount - 1, t + n)][d]
                    num += n * (next - prev)
                }
                if (denom > 0f) num / denom else 0f
            }
        }
    }

    private fun applyCmvn(frames: List<FloatArray>): List<FloatArray> {
        val count = frames.size
        if (count < 2) return frames
        val dim = frames[0].size
        val mean = FloatArray(dim)
        val variance = FloatArray(dim)
        for (f in frames) {
            for (d in 0 until dim) mean[d] += f[d]
        }
        for (d in 0 until dim) mean[d] /= count
        for (f in frames) {
            for (d in 0 until dim) {
                val diff = f[d] - mean[d]
                variance[d] += diff * diff
            }
        }
        val std = FloatArray(dim) { d -> sqrt((variance[d] / count).toDouble()).toFloat().coerceAtLeast(1e-5f) }
        return frames.map { f ->
            FloatArray(dim) { d -> (f[d] - mean[d]) / std[d] }
        }
    }

    private fun hzToMel(hz: Double): Double = 2595.0 * log10(1.0 + hz / 700.0)
    private fun melToHz(mel: Double): Double = 700.0 * (10.0.pow(mel / 2595.0) - 1.0)

    private fun buildMelFilterBank(
        numFilters: Int,
        fftSize: Int,
        sampleRate: Int,
        lowFreq: Double,
        highFreq: Double
    ): Array<FloatArray> {
        val lowMel = hzToMel(lowFreq)
        val highMel = hzToMel(highFreq)
        val melPoints = DoubleArray(numFilters + 2) { i ->
            lowMel + (highMel - lowMel) * i / (numFilters + 1)
        }
        val binPoints = IntArray(numFilters + 2) { i ->
            ((fftSize + 1) * melToHz(melPoints[i]) / sampleRate).toInt().coerceIn(0, fftSize / 2)
        }
        return Array(numFilters) { m ->
            val filter = FloatArray(fftSize / 2 + 1)
            val left = binPoints[m]
            val center = binPoints[m + 1]
            val right = binPoints[m + 2]
            for (k in left until center) {
                if (center > left) filter[k] = (k - left).toFloat() / (center - left)
            }
            for (k in center..right) {
                if (right > center) filter[k] = (right - k).toFloat() / (right - center)
            }
            filter
        }
    }

    private fun fftInPlace(real: DoubleArray, imag: DoubleArray) {
        val n = real.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = real[i]; real[i] = real[j]; real[j] = tr
                val ti = imag[i]; imag[i] = imag[j]; imag[j] = ti
            }
        }
        var len = 2
        while (len <= n) {
            val ang = -2.0 * PI / len
            val wLenReal = cos(ang)
            val wLenImag = sin(ang)
            var i = 0
            while (i < n) {
                var wReal = 1.0
                var wImag = 0.0
                for (k in 0 until len / 2) {
                    val uReal = real[i + k]
                    val uImag = imag[i + k]
                    val vReal = real[i + k + len / 2] * wReal - imag[i + k + len / 2] * wImag
                    val vImag = real[i + k + len / 2] * wImag + imag[i + k + len / 2] * wReal
                    real[i + k] = uReal + vReal
                    imag[i + k] = uImag + vImag
                    real[i + k + len / 2] = uReal - vReal
                    imag[i + k + len / 2] = uImag - vImag
                    val nextWReal = wReal * wLenReal - wImag * wLenImag
                    wImag = wReal * wLenImag + wImag * wLenReal
                    wReal = nextWReal
                }
                i += len
            }
            len = len shl 1
        }
    }
}
