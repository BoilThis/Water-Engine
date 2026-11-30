package com.example.engine.physics

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.roundToInt

/**
 * 2D wave-equation wake on a camera-snapped patch.
 * Bow and stern stamps drive it. Friction damps the trail.
 * Discrete dispersion spreads a moving pressure into a V rather than a 32-node analytic wake.
 */
class DispersiveWakeField(
    val resolution: Int = 96,
    val worldSize: Float = 128f
) {
    private val cellCount = resolution * resolution
    private val height = FloatArray(cellCount)
    private val velocity = FloatArray(cellCount)
    private val nextH = FloatArray(cellCount)
    val upload = ByteBuffer.allocateDirect(cellCount * 4).order(ByteOrder.nativeOrder())

    var originX = 0f
        private set
    var originZ = 0f
        private set
    private var hasOrigin = false

    val texel: Float get() = worldSize / resolution

    fun heightAt(ix: Int, iz: Int): Float = height[iz * resolution + ix]

    fun clear() {
        height.fill(0f)
        velocity.fill(0f)
        nextH.fill(0f)
        hasOrigin = false
        packUpload()
    }

    fun recenter(camX: Float, camZ: Float) {
        val targetX = floor(camX / texel) * texel - worldSize * 0.5f
        val targetZ = floor(camZ / texel) * texel - worldSize * 0.5f
        if (!hasOrigin) {
            originX = targetX
            originZ = targetZ
            hasOrigin = true
            return
        }
        val sx = ((originX - targetX) / texel).roundToInt()
        val sz = ((originZ - targetZ) / texel).roundToInt()
        if (sx == 0 && sz == 0) return
        val h2 = FloatArray(cellCount)
        val v2 = FloatArray(cellCount)
        for (iz in 0 until resolution) {
            val srcZ = iz + sz
            if (srcZ !in 0 until resolution) continue
            for (ix in 0 until resolution) {
                val srcX = ix + sx
                if (srcX !in 0 until resolution) continue
                val dst = iz * resolution + ix
                val src = srcZ * resolution + srcX
                h2[dst] = height[src]
                v2[dst] = velocity[src]
            }
        }
        h2.copyInto(height)
        v2.copyInto(velocity)
        originX = targetX
        originZ = targetZ
    }

    fun stamp(worldX: Float, worldZ: Float, amplitude: Float) {
        if (!hasOrigin) return
        val cx = (worldX - originX) / texel
        val cz = (worldZ - originZ) / texel
        val radius = 1.35f
        val r2 = radius * radius
        val x0 = (cx - radius).toInt().coerceIn(0, resolution - 1)
        val x1 = (cx + radius).toInt().coerceIn(0, resolution - 1)
        val z0 = (cz - radius).toInt().coerceIn(0, resolution - 1)
        val z1 = (cz + radius).toInt().coerceIn(0, resolution - 1)
        for (iz in z0..z1) {
            for (ix in x0..x1) {
                val dx = ix + 0.5f - cx
                val dz = iz + 0.5f - cz
                val d2 = dx * dx + dz * dz
                if (d2 > r2) continue
                height[iz * resolution + ix] += amplitude * exp(-d2 / (r2 * 0.45f))
            }
        }
    }

    fun step(dt: Float, waveSpeed: Float = 5.4f, friction: Float = 0.993f) {
        val safeDt = dt.coerceIn(0f, 0.033f)
        if (safeDt <= 0f) {
            packUpload()
            return
        }
        val c2 = waveSpeed * waveSpeed
        val invR = 1f / resolution
        val damp = friction.coerceIn(0.9f, 0.999f)
        for (iz in 1 until resolution - 1) {
            val row = iz * resolution
            for (ix in 1 until resolution - 1) {
                val i = row + ix
                val lap = height[i - 1] + height[i + 1] + height[i - resolution] + height[i + resolution] - 4f * height[i]
                velocity[i] = (velocity[i] + c2 * lap * safeDt * invR) * damp
                val hNext = (height[i] + velocity[i] * safeDt) * damp
                // Stay inside the texture's linear range (±0.35 m). Above that the
                // shader reads a flat white wake instead of a trail.
                nextH[i] = hNext.coerceIn(-0.18f, 0.18f)
            }
        }
        for (i in 0 until cellCount) height[i] = nextH[i]
        packUpload()
    }

    private fun packUpload() {
        upload.clear()
        val scale = 0.35f
        for (i in 0 until cellCount) {
            val n = ((height[i] / scale) * 0.5f + 0.5f).coerceIn(0f, 1f)
            val b = (n * 255f + 0.5f).toInt().coerceIn(0, 255)
            upload.put(b.toByte())
            upload.put(b.toByte())
            upload.put(b.toByte())
            upload.put(255.toByte())
        }
        upload.position(0)
    }
}
