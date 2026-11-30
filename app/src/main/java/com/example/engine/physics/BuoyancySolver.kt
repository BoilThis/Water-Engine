package com.example.engine.physics

import com.example.engine.model.PropKind
import com.example.engine.model.SimulationMode
import com.example.engine.model.SimulationParams
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

data class BuoyantBody(
    val id: Int,
    val kind: PropKind,
    var x: Float,
    var y: Float,
    var z: Float,
    var vx: Float = 0f,
    var vy: Float = 0f,
    var vz: Float = 0f,
    var pitch: Float = 0f,
    var roll: Float = 0f,
    var yaw: Float = 0f,
    var vPitch: Float = 0f,
    var vRoll: Float = 0f,
    val radius: Float,
    val halfLength: Float,
    val halfWidth: Float,
    val buoyancyOffset: Float,
    var wasSubmerged: Boolean = false,
    var wakeTimer: Float = 0f,
    var patrolAngle: Float = 0f
)

data class SprayParticle(
    var x: Float = 0f,
    var y: Float = 0f,
    var z: Float = 0f,
    var vx: Float = 0f,
    var vy: Float = 0f,
    var vz: Float = 0f,
    var life: Float = 0f,
    var maxLife: Float = 1f,
    var size: Float = 1f,
    var isBubble: Boolean = false
)

/**
 * Multi-point 6-DOF buoyancy solver + Kelvin wake, sunlit volumetric plumes & 3D underwater bubbles.
 * Samples 4 corners of each floating hull against WaterSurfaceField for natural heave, pitch, roll,
 * impact splashdowns, and underwater caustic shadow positions.
 */
class BuoyancySolver {

    companion object {
        const val MAX_PROPS = 12
        const val MAX_SHADOW_CASTERS = 8
        const val MAX_SPRAY = 420
    }

    val bodies = mutableListOf<BuoyantBody>()
    val sprayParticles = Array(MAX_SPRAY) { SprayParticle() }
    val shadowCasters = FloatArray(MAX_SHADOW_CASTERS * 4) // vec4(x, z, radius, active)
    var shadowCasterCount: Int = 0
        private set

    private var nextId = 1
    private var sprayCursor = 0
    private var randState = 0x5A3F1927

    private fun nextRand(): Float {
        var x = randState
        x = x xor (x shl 13)
        x = x xor (x ushr 17)
        x = x xor (x shl 5)
        randState = x
        return ((x ushr 8) and 0xFFFFFF) / 16777216f
    }

    fun resetForMode(mode: SimulationMode, boatAutopilot: Boolean) {
        bodies.clear()
        for (p in sprayParticles) p.life = 0f

        if (mode == SimulationMode.COASTAL_SHORE) {
            spawnBody(PropKind.BOAT, x = -2.0f, z = 4.2f, dropHeight = 0.45f)
            spawnBody(PropKind.BUOY, x = 4.6f, z = 0.4f, dropHeight = 0.25f)
            spawnBody(PropKind.CRATE, x = -4.8f, z = -1.2f, dropHeight = 0.20f)
            spawnBody(PropKind.CRATE, x = 1.4f, z = -3.4f, dropHeight = 0.20f)
        } else if (mode == SimulationMode.OPEN_OCEAN) {
            spawnBody(PropKind.BOAT, x = 0f, z = 3.5f, dropHeight = 0.45f)
            spawnBody(PropKind.BUOY, x = -5.2f, z = -2.4f, dropHeight = 0.25f)
            spawnBody(PropKind.BUOY, x = 6.0f, z = -1.5f, dropHeight = 0.25f)
            spawnBody(PropKind.CRATE, x = -1.8f, z = -5.0f, dropHeight = 0.20f)
            spawnBody(PropKind.CRATE, x = 3.6f, z = 4.2f, dropHeight = 0.20f)
        }

        if (!boatAutopilot) {
            bodies.firstOrNull { it.kind == PropKind.BOAT }?.let {
                it.vx = 0f
                it.vz = 0f
            }
        }
        syncShadowCasters()
    }

    fun spawnBody(
        kind: PropKind,
        x: Float,
        z: Float,
        dropHeight: Float = 4.8f
    ): BuoyantBody {
        if (bodies.size >= MAX_PROPS) {
            val removeIdx = bodies.indexOfFirst { it.kind != PropKind.BOAT }.takeIf { it >= 0 } ?: 0
            bodies.removeAt(removeIdx)
        }
        val body = when (kind) {
            PropKind.BUOY -> BuoyantBody(
                id = nextId++,
                kind = PropKind.BUOY,
                x = x,
                y = dropHeight,
                z = z,
                yaw = nextRand() * 6.28f,
                radius = 0.72f,
                halfLength = 0.55f,
                halfWidth = 0.55f,
                buoyancyOffset = 0.24f
            )
            PropKind.CRATE -> BuoyantBody(
                id = nextId++,
                kind = PropKind.CRATE,
                x = x,
                y = dropHeight,
                z = z,
                yaw = nextRand() * 6.28f,
                radius = 0.85f,
                halfLength = 0.65f,
                halfWidth = 0.65f,
                buoyancyOffset = 0.16f
            )
            PropKind.BOAT -> BuoyantBody(
                id = nextId++,
                kind = PropKind.BOAT,
                x = x,
                y = dropHeight,
                z = z,
                yaw = 0.4f,
                radius = 1.65f,
                halfLength = 1.65f,
                halfWidth = 0.72f,
                buoyancyOffset = 0.42f,
                patrolAngle = nextRand() * 6.28f
            )
        }
        bodies.add(body)
        return body
    }

    fun clearAll() {
        bodies.clear()
        syncShadowCasters()
    }

    fun step(
        dt: Float,
        simTime: Float,
        params: SimulationParams,
        surface: WaterSurfaceField
    ) {
        val gravity = -9.81f
        val windRad = Math.toRadians(params.windDirectionDeg.toDouble()).toFloat()
        val windX = cos(windRad) * params.windSpeed * 0.032f
        val windZ = sin(windRad) * params.windSpeed * 0.032f

        for (body in bodies) {
            if (body.kind == PropKind.BOAT && params.boatAutopilot) {
                body.patrolAngle += dt * 0.36f
                val targetX = cos(body.patrolAngle) * 7.2f
                val centerZ = if (params.mode == SimulationMode.COASTAL_SHORE) 3.6f else 0.0f
                val radiusZ = if (params.mode == SimulationMode.COASTAL_SHORE) 3.4f else 6.8f
                val targetZ = centerZ + sin(body.patrolAngle) * radiusZ

                val dx = targetX - body.x
                val dz = targetZ - body.z
                val dist = sqrt(dx * dx + dz * dz).coerceAtLeast(0.001f)
                val cruiseSpeed = 3.1f
                val desiredVx = (dx / dist) * cruiseSpeed
                val desiredVz = (dz / dist) * cruiseSpeed
                body.vx += (desiredVx - body.vx) * (dt * 2.2f).coerceAtMost(1f)
                body.vz += (desiredVz - body.vz) * (dt * 2.2f).coerceAtMost(1f)
                val targetYaw = atan2(body.vx, body.vz)
                var yawDiff = targetYaw - body.yaw
                while (yawDiff > Math.PI) yawDiff -= (2.0 * Math.PI).toFloat()
                while (yawDiff < -Math.PI) yawDiff += (2.0 * Math.PI).toFloat()
                body.yaw += yawDiff * (dt * 3.5f).coerceAtMost(1f)
            } else {
                body.vx += windX * dt * 0.35f
                body.vz += windZ * dt * 0.35f
                val arenaCenterZ = if (params.mode == SimulationMode.COASTAL_SHORE) 1.5f else 0f
                val rX = body.x
                val rZ = body.z - arenaCenterZ
                val rDist = sqrt(rX * rX + rZ * rZ)
                if (rDist > 12.5f) {
                    body.vx -= (rX / rDist) * 1.4f * dt
                    body.vz -= (rZ / rDist) * 1.4f * dt
                }
                if (params.mode == SimulationMode.COASTAL_SHORE) {
                    val seabed = surface.getSeabedHeight(body.x, body.z, params.mode)
                    if (seabed > -0.55f) {
                        body.vz += 2.2f * dt
                    }
                }
            }

            // 4-point buoyancy sampling (bow, stern, port, starboard)
            val cosY = cos(body.yaw)
            val sinY = sin(body.yaw)
            val fx = sinY * body.halfLength
            val fz = cosY * body.halfLength
            val rx = cosY * body.halfWidth
            val rz = -sinY * body.halfWidth

            val bow = surface.sampleWater(body.x + fx, body.z + fz, simTime, params)
            val stern = surface.sampleWater(body.x - fx, body.z - fz, simTime, params)
            val starb = surface.sampleWater(body.x + rx, body.z + rz, simTime, params)
            val port = surface.sampleWater(body.x - rx, body.z - rz, simTime, params)

            val avgWaterY = (bow.height + stern.height + starb.height + port.height) * 0.25f
            val submergence = (avgWaterY + body.buoyancyOffset) - body.y

            if (submergence > 0f) {
                if (!body.wasSubmerged && body.vy < -1.8f) {
                    surface.injectRipple(body.x, body.z, simTime, amplitude = (0.10f + (-body.vy) * 0.02f).coerceAtMost(0.20f))
                    if (params.sprayEnabled) {
                        emitSplashBurst(body.x, avgWaterY + 0.12f, body.z, count = 14, strength = 2.4f)
                    }
                }
                body.wasSubmerged = true

                val lift = submergence * 26.0f
                body.vy += (gravity + lift) * dt
                body.vy *= (1f - 3.6f * dt).coerceAtLeast(0.2f)
                body.vx *= (1f - 0.85f * dt).coerceAtLeast(0.2f)
                body.vz *= (1f - 0.85f * dt).coerceAtLeast(0.2f)

                val targetPitch = atan2(bow.height - stern.height, body.halfLength * 2f) * 0.78f
                val targetRoll = atan2(port.height - starb.height, body.halfWidth * 2f) * 0.78f

                body.vPitch += (targetPitch - body.pitch) * 18f * dt
                body.vRoll += (targetRoll - body.roll) * 18f * dt
                body.vPitch *= (1f - 4.2f * dt).coerceAtLeast(0.2f)
                body.vRoll *= (1f - 4.2f * dt).coerceAtLeast(0.2f)
                body.pitch = (body.pitch + body.vPitch * dt).coerceIn(-0.62f, 0.62f)
                body.roll = (body.roll + body.vRoll * dt).coerceIn(-0.62f, 0.62f)

                // Directional Kelvin V-wake breadcrumb + delicate bow spray
                val horizSpeed = sqrt(body.vx * body.vx + body.vz * body.vz)
                body.wakeTimer += dt
                if (horizSpeed > 0.75f && body.wakeTimer >= 0.21f) {
                    body.wakeTimer = 0f
                    val sternX = body.x - fx * 0.75f
                    val sternZ = body.z - fz * 0.75f
                    val speedNorm = (horizSpeed / 3.4f).coerceIn(0.2f, 1.15f)
                    surface.injectWakeNode(sternX, sternZ, sinY, cosY, simTime, speedNorm)
                    if (params.sprayEnabled && body.kind == PropKind.BOAT) {
                        val bowX = body.x + fx * 0.92f
                        val bowZ = body.z + fz * 0.92f
                        emitSplashBurst(bowX, bow.height + 0.16f, bowZ, count = 3, strength = 1.65f + horizSpeed * 0.22f)
                        emitUnderwaterBubbles(sternX, stern.height - 0.55f, sternZ, count = 4)
                    }
                }
            } else {
                body.vy += gravity * dt
            }

            body.x += body.vx * dt
            body.y += body.vy * dt
            body.z += body.vz * dt

            // Never clip below seabed
            val floorY = surface.getSeabedHeight(body.x, body.z, params.mode) + body.radius * 0.45f
            if (body.y < floorY) {
                body.y = floorY
                if (body.vy < 0f) body.vy = -body.vy * 0.2f
            }
        }

        // Ambient whitecap crest spray during high winds / storms
        if (params.sprayEnabled && params.windSpeed > 14f) {
            val stormStrength = ((params.windSpeed - 14f) / 16f).coerceIn(0f, 1f)
            if (nextRand() < stormStrength * 0.75f) {
                val sx = (nextRand() - 0.5f) * 24f
                val sz = (nextRand() - 0.5f) * 24f
                val sample = surface.sampleWater(sx, sz, simTime, params)
                if (sample.foamFactor > 0.35f) {
                    emitSplashBurst(sx, sample.height + 0.15f, sz, count = 3, strength = 2.0f + stormStrength * 2.2f)
                }
            }
        }

        // Integrate active volumetric spray plumes & rising 3D underwater bubbles
        for (p in sprayParticles) {
            if (p.life <= 0f) continue
            p.life -= dt
            if (p.isBubble) {
                // Buoyant upward rise with gentle helical water-current wobble
                p.vy += (1.15f - p.vy) * (dt * 2.4f).coerceAtMost(1f)
                p.vx += sin(simTime * 5.0f + p.z * 2.1f) * 0.35f * dt
                p.vz += cos(simTime * 4.5f + p.x * 2.1f) * 0.35f * dt
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.z += p.vz * dt
                if (p.y > -0.04f) {
                    p.life = 0f
                }
            } else {
                p.vy -= 5.8f * dt
                // Mild aerodynamic drag + downwind mist drift
                val drag = (1f - 0.55f * dt).coerceAtLeast(0.4f)
                p.vx = p.vx * drag + windX * dt * 2.4f
                p.vz = p.vz * drag + windZ * dt * 2.4f
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.z += p.vz * dt
            }
        }

        syncShadowCasters()
    }

    fun emitSplashBurst(x: Float, y: Float, z: Float, count: Int, strength: Float) {
        for (i in 0 until count) {
            val p = sprayParticles[sprayCursor]
            sprayCursor = (sprayCursor + 1) % MAX_SPRAY
            val angle = nextRand() * 6.28318f
            val radial = (0.3f + nextRand() * 0.9f) * strength
            p.x = x + (nextRand() - 0.5f) * 0.38f
            p.y = y
            p.z = z + (nextRand() - 0.5f) * 0.38f
            p.vx = cos(angle) * radial * 0.65f
            p.vy = (0.72f + nextRand() * 0.95f) * strength
            p.vz = sin(angle) * radial * 0.65f
            p.maxLife = 0.52f + nextRand() * 0.72f
            p.life = p.maxLife
            p.size = 0.24f + nextRand() * 0.26f
            p.isBubble = false
        }
    }

    /**
     * Emits a billowing upward-and-shoreward surf splash plume when an incoming wave crest
     * crashes against coastal boulders or headland reef ledges.
     */
    fun emitDirectionalPlume(
        x: Float,
        y: Float,
        z: Float,
        dirX: Float,
        dirZ: Float,
        count: Int,
        strength: Float
    ) {
        for (i in 0 until count) {
            val p = sprayParticles[sprayCursor]
            sprayCursor = (sprayCursor + 1) % MAX_SPRAY
            val spreadAngle = nextRand() * 6.28318f
            val spread = (0.28f + nextRand() * 0.72f) * strength
            p.x = x + (nextRand() - 0.5f) * 0.95f
            p.y = y + nextRand() * 0.26f
            p.z = z + (nextRand() - 0.5f) * 0.95f
            p.vx = dirX * (0.58f + nextRand() * 0.72f) * strength + cos(spreadAngle) * spread * 0.48f
            p.vy = (1.05f + nextRand() * 1.25f) * strength
            p.vz = dirZ * (0.58f + nextRand() * 0.72f) * strength + sin(spreadAngle) * spread * 0.48f
            p.maxLife = 0.75f + nextRand() * 0.88f
            p.life = p.maxLife
            p.size = 0.38f + nextRand() * 0.44f
            p.isBubble = false
        }
    }

    /**
     * Emits rising buoyant 3D underwater bubbles from boat stern propellers or breaking coastal surf.
     */
    fun emitUnderwaterBubbles(x: Float, y: Float, z: Float, count: Int) {
        for (i in 0 until count) {
            val p = sprayParticles[sprayCursor]
            sprayCursor = (sprayCursor + 1) % MAX_SPRAY
            p.x = x + (nextRand() - 0.5f) * 1.15f
            p.y = (y - nextRand() * 0.85f).coerceAtMost(-0.18f)
            p.z = z + (nextRand() - 0.5f) * 1.15f
            p.vx = (nextRand() - 0.5f) * 0.45f
            p.vy = 0.28f + nextRand() * 0.52f
            p.vz = (nextRand() - 0.5f) * 0.45f
            p.maxLife = 1.6f + nextRand() * 2.2f
            p.life = p.maxLife
            p.size = 0.055f + nextRand() * 0.085f
            p.isBubble = true
        }
    }

    private fun syncShadowCasters() {
        val count = bodies.size.coerceAtMost(MAX_SHADOW_CASTERS)
        shadowCasterCount = count
        for (i in 0 until MAX_SHADOW_CASTERS) {
            val idx = i * 4
            if (i < count) {
                val b = bodies[i]
                shadowCasters[idx] = b.x
                shadowCasters[idx + 1] = b.z
                shadowCasters[idx + 2] = b.radius * 1.45f
                shadowCasters[idx + 3] = 1f
            } else {
                shadowCasters[idx] = 0f
                shadowCasters[idx + 1] = 0f
                shadowCasters[idx + 2] = 0f
                shadowCasters[idx + 3] = 0f
            }
        }
    }
}
