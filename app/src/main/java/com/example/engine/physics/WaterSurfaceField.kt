package com.example.engine.physics

import com.example.engine.model.RippleEvent
import com.example.engine.model.SimulationMode
import com.example.engine.model.SimulationParams
import com.example.engine.model.WaterSample
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

data class WakeNode(
    var x: Float = 0f,
    var z: Float = 0f,
    var fwdX: Float = 0f,
    var fwdZ: Float = 1f,
    var startTime: Float = -100f,
    var speedNorm: Float = 0f
)

/**
 * Multi-Cascade 2D FFT Ocean Surface Field, crescent tropical island bathymetry,
 * interactive ripple ring buffer, and 32-node downwind-drifting directional Kelvin V-wake buffer.
 *
 * Bridges FftOceanSpectrum directly to both GPU mipmapped FFT textures and exact O(1) bilinear
 * CPU buoyancy queries so vessels and props heave, pitch, and roll in 1:1 sync with FFT swells.
 */
class WaterSurfaceField {

    companion object {
        const val MAX_RIPPLES = 24
        const val MAX_WAKE_NODES = 32
    }

    val fftSpectrum = FftOceanSpectrum()
    val foamField = WorldFoamField()
    val wakeField = DispersiveWakeField()

    // 24-slot ring buffer of touch, rain & splashdown ripples: vec4(x, z, startTime, amplitude)
    private val ripples = Array(MAX_RIPPLES) { RippleEvent() }
    val rippleUniforms = FloatArray(MAX_RIPPLES * 4)
    private var rippleCursor = 0

    // 32-slot ring buffer of downwind-drifting directional boat wake trail nodes
    private val wakeNodes = Array(MAX_WAKE_NODES) { WakeNode() }
    val wakePointUniforms = FloatArray(MAX_WAKE_NODES * 4) // vec4(x, z, startTime, speedNorm)
    val wakeDirUniforms = FloatArray(MAX_WAKE_NODES * 4)   // vec4(fwdX, fwdZ, 0, 0)
    private var wakeCursor = 0

    private val scratchSample = FloatArray(4)

    fun stepFftSpectrum(simTime: Float, params: SimulationParams, dt: Float = 0.016f) {
        fftSpectrum.step(simTime, params, dt)
    }

    fun injectRipple(x: Float, z: Float, simTime: Float, amplitude: Float) {
        val r = ripples[rippleCursor]
        r.x = x
        r.z = z
        r.startTime = simTime
        r.amplitude = amplitude.coerceIn(0.02f, 0.28f)
        rippleCursor = (rippleCursor + 1) % MAX_RIPPLES
    }

    fun injectWakeNode(
        x: Float,
        z: Float,
        fwdX: Float,
        fwdZ: Float,
        simTime: Float,
        speedNorm: Float
    ) {
        val node = wakeNodes[wakeCursor]
        node.x = x
        node.z = z
        val len = sqrt(fwdX * fwdX + fwdZ * fwdZ).coerceAtLeast(0.001f)
        node.fwdX = fwdX / len
        node.fwdZ = fwdZ / len
        node.startTime = simTime
        node.speedNorm = speedNorm.coerceIn(0.1f, 1.2f)
        wakeCursor = (wakeCursor + 1) % MAX_WAKE_NODES
    }

    /**
     * Gently advects active Kelvin V-wake trail nodes downwind so foam ribbons curve
     * and drift naturally across the ocean surface with infinite per-pixel sharpness.
     */
    fun stepWakeDrift(dt: Float, params: SimulationParams) {
        if (dt <= 0f) return
        val windRad = Math.toRadians(params.windDirectionDeg.toDouble()).toFloat()
        val driftSpeed = 0.10f + params.windSpeed * 0.020f
        val dx = cos(windRad) * driftSpeed * dt
        val dz = sin(windRad) * driftSpeed * dt
        for (i in 0 until MAX_WAKE_NODES) {
            val node = wakeNodes[i]
            if (node.speedNorm > 0.01f && node.startTime > -50f) {
                node.x += dx
                node.z += dz
            }
        }
    }

    fun clearRipples() {
        for (i in 0 until MAX_RIPPLES) {
            ripples[i].startTime = -100f
            ripples[i].amplitude = 0f
        }
        fftSpectrum.resetTemporalFoam()
        foamField.clear()
        wakeField.clear()
        clearWakeTrail()
        syncRippleUniforms()
    }

    fun clearWakeTrail() {
        for (i in 0 until MAX_WAKE_NODES) {
            wakeNodes[i].startTime = -100f
            wakeNodes[i].speedNorm = 0f
        }
        syncWakeUniforms()
    }

    fun syncRippleUniforms() {
        for (i in 0 until MAX_RIPPLES) {
            val r = ripples[i]
            val idx = i * 4
            rippleUniforms[idx] = r.x
            rippleUniforms[idx + 1] = r.z
            rippleUniforms[idx + 2] = r.startTime
            rippleUniforms[idx + 3] = r.amplitude
        }
    }

    fun stampWake(x: Float, z: Float, vx: Float, vz: Float, yaw: Float, dt: Float) {
        val speed = sqrt(vx * vx + vz * vz)
        if (speed < 0.35f || dt <= 0f) return
        // Keel axis, same convention as the hull (+Z bow). Velocity can crab a few
        // degrees off the bow and was planting the bright stamp beside the hull.
        val fwdX = sin(yaw)
        val fwdZ = cos(yaw)
        val rate = (0.10f * speed).coerceIn(0.04f, 0.35f)
        val amp = rate * dt.coerceIn(0f, 0.05f)
        // Astern of the transom only. A stamp ahead of the bow reads as side foam.
        wakeField.stamp(x - fwdX * 2.4f, z - fwdZ * 2.4f, amp)
        wakeField.stamp(x - fwdX * 4.8f, z - fwdZ * 4.8f, amp * 0.62f)
        wakeField.stamp(x - fwdX * 7.4f, z - fwdZ * 7.4f, amp * 0.32f)
    }

    fun stepSurfaceFields(dt: Float, camX: Float, camZ: Float, params: SimulationParams) {
        val windRad = Math.toRadians(params.windDirectionDeg.toDouble()).toFloat()
        val windScale = params.windSpeed * params.foamWindwardStrength.coerceIn(0f, 1.5f) * 0.12f
        val wx = cos(windRad) * windScale
        val wz = sin(windRad) * windScale
        foamField.step(dt, camX, camZ, wx, wz, params) { x, z ->
            fftSpectrum.sampleInstantFold(x, z)
        }
        wakeField.recenter(camX, camZ)
        wakeField.step(dt)
    }

    fun syncWakeUniforms() {
        for (i in 0 until MAX_WAKE_NODES) {
            val w = wakeNodes[i]
            val idx = i * 4
            wakePointUniforms[idx] = w.x
            wakePointUniforms[idx + 1] = w.z
            wakePointUniforms[idx + 2] = w.startTime
            wakePointUniforms[idx + 3] = w.speedNorm

            wakeDirUniforms[idx] = w.fwdX
            wakeDirUniforms[idx + 1] = w.fwdZ
            wakeDirUniforms[idx + 2] = 0f
            wakeDirUniforms[idx + 3] = 0f
        }
    }

    /**
     * Analytical seabed height matching GLSL `getSeabedHeight` 1:1.
     * In COASTAL_SHORE mode, forms a bounded crescent tropical cove island surrounded by
     * shallow turquoise reef shelves and deep open ocean extending to the horizon.
     */
    fun getSeabedHeight(x: Float, z: Float, mode: SimulationMode): Float {
        if (mode == SimulationMode.OPEN_OCEAN) {
            return -14.5f + 1.4f * sin(x * 0.08f) * cos(z * 0.07f)
        }

        // Broad shallow reef shelf surrounding the island, sloping into deep blue sea beyond ~28m
        val shelfDx = x / 24.0f
        val shelfDz = (z + 8.5f) / 17.5f
        val reefShelf = 8.4f * exp(-(shelfDx * shelfDx + shelfDz * shelfDz))

        // Main crescent island body centered behind the sheltered bay around (0, -15.5)
        val mainDx = x / 13.8f
        val mainDz = (z + 15.8f) / 6.2f
        val mainIsland = 5.4f * exp(-(mainDx * mainDx + mainDz * mainDz))

        // Twin curved sandy headlands cradling the tropical lagoon
        val leftDx = (x + 11.2f) / 6.6f
        val leftDz = (z + 9.2f) / 5.4f
        val leftHeadland = 3.1f * exp(-(leftDx * leftDx + leftDz * leftDz))

        val rightDx = (x - 11.4f) / 6.4f
        val rightDz = (z + 8.6f) / 5.2f
        val rightHeadland = 3.25f * exp(-(rightDx * rightDx + rightDz * rightDz))

        // Gentle turquoise lagoon carve inside the crescent so the shoreline curves naturally
        val bayDx = x / 7.8f
        val bayDz = (z + 6.8f) / 5.8f
        val bayCarve = 2.55f * exp(-(bayDx * bayDx + bayDz * bayDz))

        // Scenic submerged sandbar ridge for glowing shallow caustics
        val barDx = (x - 1.2f) / 9.5f
        val barDz = (z - 0.5f) / 4.2f
        val sandbar = 1.05f * exp(-(barDx * barDx + barDz * barDz))

        val microSand = 0.08f * sin(x * 0.85f + z * 0.55f) * cos(z * 0.7f)
        return -10.8f + reefShelf + mainIsland + leftHeadland + rightHeadland - bayCarve + sandbar + microSand
    }

    /**
     * Evaluates deterministic 2D FFT surface height, surface normal, water depth, and Jacobian foam
     * with smooth coastal shoaling matching WATER_VERT 1:1.
     */
    fun sampleWater(
        x: Float,
        z: Float,
        simTime: Float,
        params: SimulationParams
    ): WaterSample {
        val seabed = getSeabedHeight(x, z, params.mode)
        val stillDepth = max(0f, -seabed)

        val shoalAtten = if (params.mode == SimulationMode.COASTAL_SHORE) {
            val t = (stillDepth / 2.8f).coerceIn(0f, 1f)
            (0.08f + 0.92f * (t * t * (3f - 2f * t)))
        } else {
            1.0f
        }

        fftSpectrum.sampleHeightSlopeFold(x, z, scratchSample, shoalAtten)
        val dispY = scratchSample[0] * shoalAtten
        val sx = scratchSample[1] * shoalAtten
        val sz = scratchSample[2] * shoalAtten
        val fold = scratchSample[3] * shoalAtten

        var nx = -sx
        var ny = 1f
        var nz = -sz
        val invLen = 1f / max(sqrt(nx * nx + ny * ny + nz * nz), 0.0001f)
        nx *= invLen
        ny *= invLen
        nz *= invLen

        val dynamicDepth = max(0f, dispY - seabed)
        val shoreFoam = if (params.mode == SimulationMode.COASTAL_SHORE) {
            1f - (dynamicDepth / 1.35f).coerceIn(0f, 1f)
        } else {
            0f
        }
        val foam = max(fold, shoreFoam).coerceIn(0f, 1f)

        return WaterSample(
            height = dispY,
            normalX = nx,
            normalY = ny,
            normalZ = nz,
            seabedHeight = seabed,
            waterDepth = dynamicDepth,
            foamFactor = foam
        )
    }
}
