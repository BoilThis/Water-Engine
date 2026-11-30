package com.example.engine.gl

import android.opengl.Matrix
import com.example.engine.model.CameraViewMode
import com.example.engine.model.SimulationMode
import com.example.engine.model.SimulationParams
import com.example.engine.physics.WaterSurfaceField
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/**
 * Damped spherical orbit, split-waterline, and underwater dive camera rig
 * with seabed clearance clamping, smooth transitions, lens wetness decay on surfacing,
 * and screen-to-world raycasting.
 */
class OrbitCamera {

    companion object {
        const val NEAR_PLANE = 0.25f
        const val FAR_PLANE = 320f
    }

    var yawDeg = 32f
        private set
    var pitchDeg = 26f
        private set
    var distance = 21f
        private set

    private var targetYawDeg = 32f
    private var targetPitchDeg = 26f
    private var targetDistance = 21f

    private var targetX = 0f
    private var targetY = 0.2f
    private var targetZ = -1.5f
    private var desiredTargetX = 0f
    private var desiredTargetY = 0.2f
    private var desiredTargetZ = -1.5f

    private var aspectRatio = 1f
    private var viewMode = CameraViewMode.ORBIT
    private var wasUnderwater = false

    /** Smoothly decays from 1 -> 0 over ~2.8s after emerging from underwater for dripping lens droplets. */
    var lensWetness = 0f
        private set

    /** True when the camera eye is currently below the local wave surface. */
    var isUnderwater = false
        private set

    /** Local wave surface Y directly at camera XZ (used for waterline meniscus rendering). */
    var localWaterY = 0f
        private set

    val camPos = FloatArray(3)
    val camRight = floatArrayOf(1f, 0f, 0f)
    val camUp = floatArrayOf(0f, 1f, 0f)
    val viewMatrix = FloatArray(16)
    val projMatrix = FloatArray(16)
    val viewProjMatrix = FloatArray(16)
    val invViewProjMatrix = FloatArray(16)

    // Vertically mirrored planar reflection camera across the y = 0 water plane
    val reflCamPos = FloatArray(3)
    val reflViewMatrix = FloatArray(16)
    val reflViewProjMatrix = FloatArray(16)
    val reflInvViewProjMatrix = FloatArray(16)

    fun setViewport(width: Int, height: Int) {
        aspectRatio = if (height > 0) width.toFloat() / height.toFloat() else 1f
        Matrix.perspectiveM(projMatrix, 0, 48f, aspectRatio, NEAR_PLANE, FAR_PLANE)
    }

    fun applyViewMode(camMode: CameraViewMode, simMode: SimulationMode, immediate: Boolean = false) {
        viewMode = if (simMode == SimulationMode.PARTICLE_TANK) CameraViewMode.ORBIT else camMode
        when (viewMode) {
            CameraViewMode.ORBIT -> frameForMode(simMode, immediate)
            CameraViewMode.WATERLINE_SPLIT -> {
                targetYawDeg = if (simMode == SimulationMode.COASTAL_SHORE) 12f else 28f
                targetPitchDeg = 2.0f
                targetDistance = 12.0f
                desiredTargetX = 0f
                desiredTargetY = 0.05f
                desiredTargetZ = if (simMode == SimulationMode.COASTAL_SHORE) -1.0f else 0f
                if (immediate) snapTargets()
            }
            CameraViewMode.UNDERWATER -> {
                targetYawDeg = if (simMode == SimulationMode.COASTAL_SHORE) 18f else 35f
                targetPitchDeg = -18.5f
                targetDistance = 9.5f
                desiredTargetX = 0f
                desiredTargetY = 0.35f
                desiredTargetZ = if (simMode == SimulationMode.COASTAL_SHORE) 1.5f else 0f
                if (immediate) snapTargets()
            }
        }
    }

    fun frameForMode(mode: SimulationMode, immediate: Boolean = false) {
        viewMode = CameraViewMode.ORBIT
        when (mode) {
            SimulationMode.COASTAL_SHORE -> {
                targetYawDeg = 16f
                targetPitchDeg = 24f
                targetDistance = 19.5f
                desiredTargetX = -0.2f
                desiredTargetY = 0.3f
                desiredTargetZ = -1.2f
            }
            SimulationMode.OPEN_OCEAN -> {
                targetYawDeg = 38f
                targetPitchDeg = 20f
                targetDistance = 22.0f
                desiredTargetX = 0f
                desiredTargetY = 0.4f
                desiredTargetZ = 0f
            }
            SimulationMode.PARTICLE_TANK -> {
                targetYawDeg = 24f
                targetPitchDeg = 22f
                targetDistance = 10.6f
                desiredTargetX = 0f
                desiredTargetY = 1.65f
                desiredTargetZ = 0f
            }
        }
        if (immediate) snapTargets()
    }

    private fun snapTargets() {
        yawDeg = targetYawDeg
        pitchDeg = targetPitchDeg
        distance = targetDistance
        targetX = desiredTargetX
        targetY = desiredTargetY
        targetZ = desiredTargetZ
    }

    fun orbitBy(deltaXNorm: Float, deltaYNorm: Float, mode: SimulationMode = SimulationMode.COASTAL_SHORE) {
        targetYawDeg -= deltaXNorm * 165f
        val minPitch = if (mode == SimulationMode.PARTICLE_TANK) 5f else -28f
        targetPitchDeg = (targetPitchDeg + deltaYNorm * 110f).coerceIn(minPitch, 80f)
    }

    fun zoomBy(scaleFactor: Float, mode: SimulationMode) {
        val minDist = if (mode == SimulationMode.PARTICLE_TANK) 5.2f else 6.5f
        val maxDist = if (mode == SimulationMode.PARTICLE_TANK) 19.0f else 48.0f
        targetDistance = (targetDistance / scaleFactor.coerceIn(0.6f, 1.6f)).coerceIn(minDist, maxDist)
    }

    fun update(dt: Float, simTime: Float, params: SimulationParams, surface: WaterSurfaceField) {
        val lerp = (dt * 7.5f).coerceIn(0.05f, 1f)
        yawDeg += (targetYawDeg - yawDeg) * lerp
        pitchDeg += (targetPitchDeg - pitchDeg) * lerp
        distance += (targetDistance - distance) * lerp
        targetX += (desiredTargetX - targetX) * lerp
        targetY += (desiredTargetY - targetY) * lerp
        targetZ += (desiredTargetZ - targetZ) * lerp

        val yawRad = Math.toRadians(yawDeg.toDouble()).toFloat()
        val pitchRad = Math.toRadians(pitchDeg.toDouble()).toFloat()
        val cosP = cos(pitchRad)

        camPos[0] = targetX + distance * cosP * sin(yawRad)
        camPos[2] = targetZ + distance * cosP * cos(yawRad)

        if (params.mode == SimulationMode.PARTICLE_TANK) {
            camPos[1] = (targetY + distance * sin(pitchRad)).coerceAtLeast(0.8f)
            localWaterY = -10f
            isUnderwater = false
            lensWetness = 0f
        } else {
            val sample = surface.sampleWater(camPos[0], camPos[2], simTime, params)
            localWaterY = sample.height
            val rawY = when (viewMode) {
                CameraViewMode.WATERLINE_SPLIT -> sample.height + 0.04f + sin(pitchRad) * 2.2f
                CameraViewMode.UNDERWATER -> (sample.height - 2.35f).coerceAtMost(-1.45f)
                CameraViewMode.ORBIT -> targetY + distance * sin(pitchRad)
            }
            val minSafeY = sample.seabedHeight + 0.72f
            camPos[1] = rawY.coerceAtLeast(minSafeY)

            val currentlySubmerged = camPos[1] < sample.height - 0.02f
            if (wasUnderwater && !currentlySubmerged) {
                lensWetness = 1.0f
            } else if (currentlySubmerged) {
                lensWetness = 0.0f
            } else if (lensWetness > 0f) {
                lensWetness = (lensWetness - dt * 0.34f).coerceAtLeast(0f)
            }
            wasUnderwater = currentlySubmerged
            isUnderwater = currentlySubmerged
        }

        val lookTargetY = if (viewMode == CameraViewMode.WATERLINE_SPLIT) {
            localWaterY + 0.06f
        } else {
            targetY
        }

        Matrix.setLookAtM(
            viewMatrix, 0,
            camPos[0], camPos[1], camPos[2],
            targetX, lookTargetY, targetZ,
            0f, 1f, 0f
        )
        Matrix.multiplyMM(viewProjMatrix, 0, projMatrix, 0, viewMatrix, 0)
        Matrix.invertM(invViewProjMatrix, 0, viewProjMatrix, 0)

        // Extract camera right & up basis vectors from row 0 and row 1 of viewMatrix (column-major)
        camRight[0] = viewMatrix[0]; camRight[1] = viewMatrix[4]; camRight[2] = viewMatrix[8]
        camUp[0] = viewMatrix[1]; camUp[1] = viewMatrix[5]; camUp[2] = viewMatrix[9]

        // Mirrored planar reflection matrices across y = 0 for live island/palm/rock/boat reflections
        reflCamPos[0] = camPos[0]
        reflCamPos[1] = -camPos[1]
        reflCamPos[2] = camPos[2]
        Matrix.setLookAtM(
            reflViewMatrix, 0,
            reflCamPos[0], reflCamPos[1], reflCamPos[2],
            targetX, -lookTargetY, targetZ,
            0f, 1f, 0f
        )
        Matrix.multiplyMM(reflViewProjMatrix, 0, projMatrix, 0, reflViewMatrix, 0)
        Matrix.invertM(reflInvViewProjMatrix, 0, reflViewProjMatrix, 0)
    }

    /**
     * Unprojects normalized screen coordinates [0..1] onto a horizontal plane y = planeY.
     * Returns FloatArray(3) = (worldX, planeY, worldZ) or null if ray points away from plane.
     */
    fun raycastToPlaneY(screenNormX: Float, screenNormY: Float, planeY: Float): FloatArray? {
        val ndcX = screenNormX * 2f - 1f
        val ndcY = 1f - screenNormY * 2f

        val nearClip = floatArrayOf(ndcX, ndcY, -1f, 1f)
        val farClip = floatArrayOf(ndcX, ndcY, 1f, 1f)
        val nearWorld = FloatArray(4)
        val farWorld = FloatArray(4)

        Matrix.multiplyMV(nearWorld, 0, invViewProjMatrix, 0, nearClip, 0)
        Matrix.multiplyMV(farWorld, 0, invViewProjMatrix, 0, farClip, 0)
        if (abs(nearWorld[3]) < 1e-5f || abs(farWorld[3]) < 1e-5f) return null

        val ox = nearWorld[0] / nearWorld[3]
        val oy = nearWorld[1] / nearWorld[3]
        val oz = nearWorld[2] / nearWorld[3]

        val fx = farWorld[0] / farWorld[3]
        val fy = farWorld[1] / farWorld[3]
        val fz = farWorld[2] / farWorld[3]

        val dx = fx - ox
        val dy = fy - oy
        val dz = fz - oz
        if (abs(dy) < 1e-4f) return null

        val t = (planeY - oy) / dy
        if (t <= 0f || t > 250f) return null

        return floatArrayOf(ox + dx * t, planeY, oz + dz * t)
    }
}
