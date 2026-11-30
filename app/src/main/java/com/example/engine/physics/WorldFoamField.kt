package com.example.engine.physics

import com.example.engine.model.SimulationParams
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.roundToInt

/**
 * Camera-snapped world foam. Crests inject into a fixed world window, then the
 * field decays and advects downwind. The window scrolls by whole texels so foam
 * stays stuck to the water instead of popping with the FFT tile.
 */
class WorldFoamField(
    val resolution: Int = 160,
    val worldSize: Float = 160f
) {
    private val cellCount = resolution * resolution
    private val current = FloatArray(cellCount)
    private val next = FloatArray(cellCount)
    val upload = ByteBuffer.allocateDirect(cellCount * 4).order(ByteOrder.nativeOrder())

    var originX = 0f
        private set
    var originZ = 0f
        private set
    private var hasOrigin = false

    val texel: Float get() = worldSize / resolution

    fun clear() {
        current.fill(0f)
        next.fill(0f)
        hasOrigin = false
        packUpload()
    }

    fun seed(x: Float, z: Float, amount: Float) {
        val ix = (((x - originX) / worldSize) * resolution).toInt()
        val iz = (((z - originZ) / worldSize) * resolution).toInt()
        if (ix !in 0 until resolution || iz !in 0 until resolution) return
        current[iz * resolution + ix] = amount.coerceIn(0f, 1f)
    }

    fun valueAt(ix: Int, iz: Int): Float = current[iz * resolution + ix]

    fun step(
        dt: Float,
        camX: Float,
        camZ: Float,
        windX: Float,
        windZ: Float,
        params: SimulationParams,
        sampleCrest: (Float, Float) -> Float
    ) {
        val safeDt = dt.coerceIn(0f, 0.05f)
        recenter(camX, camZ)
        val decay = exp(-safeDt / params.foamDecayTime.coerceIn(0.35f, 12f))
        val shiftX = windX * safeDt / texel
        val shiftZ = windZ * safeDt / texel
        val crestGain = params.foamCrestStrength.coerceIn(0f, 1.6f)

        for (iz in 0 until resolution) {
            val row = iz * resolution
            val wz = originZ + (iz + 0.5f) * texel
            for (ix in 0 until resolution) {
                val srcX = ix - shiftX
                val srcZ = iz - shiftZ
                val advected = bilerp(current, srcX, srcZ) * decay
                val wx = originX + (ix + 0.5f) * texel
                val crest = sampleCrest(wx, wz).coerceIn(0f, 1f) * crestGain
                next[row + ix] = maxOf(advected, crest).coerceIn(0f, 1f)
            }
        }
        for (i in 0 until cellCount) current[i] = next[i]
        packUpload()
    }

    private fun recenter(camX: Float, camZ: Float) {
        val targetX = floor(camX / texel) * texel - worldSize * 0.5f
        val targetZ = floor(camZ / texel) * texel - worldSize * 0.5f
        if (!hasOrigin) {
            originX = targetX
            originZ = targetZ
            hasOrigin = true
            return
        }
        val shiftCellsX = ((originX - targetX) / texel).roundToInt()
        val shiftCellsZ = ((originZ - targetZ) / texel).roundToInt()
        if (shiftCellsX == 0 && shiftCellsZ == 0) return
        next.fill(0f)
        for (iz in 0 until resolution) {
            val srcZ = iz + shiftCellsZ
            if (srcZ !in 0 until resolution) continue
            for (ix in 0 until resolution) {
                val srcX = ix + shiftCellsX
                if (srcX !in 0 until resolution) continue
                next[iz * resolution + ix] = current[srcZ * resolution + srcX]
            }
        }
        for (i in 0 until cellCount) current[i] = next[i]
        originX = targetX
        originZ = targetZ
    }

    private fun bilerp(src: FloatArray, x: Float, z: Float): Float {
        if (x < 0f || z < 0f || x >= resolution - 1f || z >= resolution - 1f) return 0f
        val x0 = x.toInt()
        val z0 = z.toInt()
        val fx = x - x0
        val fz = z - z0
        val i00 = z0 * resolution + x0
        val i10 = i00 + 1
        val i01 = i00 + resolution
        val i11 = i01 + 1
        val top = src[i00] + (src[i10] - src[i00]) * fx
        val bot = src[i01] + (src[i11] - src[i01]) * fx
        return top + (bot - top) * fz
    }

    private fun packUpload() {
        upload.clear()
        for (i in 0 until cellCount) {
            val v = (current[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255)
            upload.put(v.toByte())
            upload.put(v.toByte())
            upload.put(v.toByte())
            upload.put(255.toByte())
        }
        upload.position(0)
    }
}
