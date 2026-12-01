package com.example.engine.physics

import com.example.engine.model.PropKind
import com.example.engine.model.SimulationMode
import com.example.engine.model.SimulationParams
import com.example.engine.model.VesselType
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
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
    var vYaw: Float = 0f,
    var mass: Float = 1.0f,
    var radius: Float,
    var halfLength: Float,
    var halfWidth: Float,
    var buoyancyOffset: Float,
    var vesselType: VesselType = VesselType.PATROL_CRUISER,
    var wasSubmerged: Boolean = false,
    var isGrounded: Boolean = false,
    var isAirborne: Boolean = false,
    var airTime: Float = 0f,
    var planingFactor: Float = 0f,
    var anchored: Boolean = false,
    var anchorX: Float = 0f,
    var anchorY: Float = -3f,
    var anchorZ: Float = 0f,
    var anchorRodeLength: Float = 4.5f,
    var wakeTimer: Float = 0f,
    var lastWakeX: Float = Float.NaN,
    var lastWakeZ: Float = Float.NaN,
    var sprayCooldown: Float = 0f,
    var roosterCooldown: Float = 0f,
    var sideSprayCooldown: Float = 0f,
    var prevBowWaveY: Float = 0f,
    var hasPrevBowWave: Boolean = false,
    var bowSliceZ: Float = 1.12f,
    var bowSliceIntensity: Float = 0f,
    var patrolAngle: Float = 0f,
    var helmSteerSmoothed: Float = 0f,
    var helmThrottleSmoothed: Float = 0f
) {
    val prevStationWaveY: FloatArray = FloatArray(BoatHullProfile.SPRAY_STATION_COUNT * 2)
    var hasPrevStationWaves: Boolean = false
    val spraySheetStations: Array<Array<SpraySheetStation>> = Array(2) {
        Array(BoatHullProfile.SPRAY_STATION_COUNT) { SpraySheetStation() }
    }

    fun applyVesselSpec(type: VesselType) {
        val spec = BoatHullProfile.specFor(type)
        vesselType = type
        radius = spec.radius
        halfLength = spec.halfLength
        halfWidth = spec.halfWidth
        buoyancyOffset = spec.baseBuoyancyOffset
        mass = spec.baseMass
        planingFactor = 0f
        bowSliceIntensity = 0f
        bowSliceZ = spec.sprayStations.first().z * 0.65f
        helmSteerSmoothed = 0f
        helmThrottleSmoothed = 0f
        lastWakeX = Float.NaN
        lastWakeZ = Float.NaN
        hasPrevBowWave = false
        hasPrevStationWaves = false
        for (sideArr in spraySheetStations) {
            for (st in sideArr) {
                st.alpha = 0f
                st.reach = 0f
                st.peakHeight = 0f
                st.aftSweep = 0f
                st.jetSpeed = 0f
            }
        }
    }
}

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
    var isBubble: Boolean = false,
    var isDroplet: Boolean = false
)

/**
 * Multi-point 6-DOF buoyancy solver with manual boat helm propulsion/steering, anchor rode tether,
 * realistic wind + wave-slope + Stokes drift, object-to-object & rock collisions, coastal sand
 * beaching, path-aligned Kelvin wakes, and physics-gated spray/bubbles.
 */
class BuoyancySolver {

    companion object {
        const val MAX_PROPS = 12
        const val MAX_SHADOW_CASTERS = 8
        const val MAX_SPRAY = 960
    }

    val bodies = mutableListOf<BuoyantBody>()
    val sprayParticles = Array(MAX_SPRAY) { SprayParticle() }
    private val scratchKeelWorld = FloatArray(3)
    private val scratchChineWorld = FloatArray(3)
    private val scratchOuterWorld = FloatArray(3)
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

    fun primaryBoat(): BuoyantBody? = bodies.firstOrNull { it.kind == PropKind.BOAT }

    fun resetForMode(
        mode: SimulationMode,
        boatAutopilot: Boolean,
        vesselType: VesselType = VesselType.PATROL_CRUISER
    ) {
        bodies.clear()
        for (p in sprayParticles) p.life = 0f

        if (mode == SimulationMode.COASTAL_SHORE) {
            val startZ = when (vesselType) {
                VesselType.CONTAINER_FREIGHTER -> 34.0f
                VesselType.LUXURY_YACHT -> 16.5f
                else -> 4.2f
            }
            val spawned = spawnBody(PropKind.BOAT, x = -2.0f, z = startZ, dropHeight = 0.45f, vesselType = vesselType)
            if (vesselType == VesselType.CONTAINER_FREIGHTER) {
                spawned.yaw = 1.15f
            } else if (vesselType == VesselType.LUXURY_YACHT) {
                spawned.yaw = 0.85f
            }
            spawnBody(PropKind.BUOY, x = 5.4f, z = 2.4f, dropHeight = 0.25f)
            spawnBody(PropKind.CRATE, x = -5.4f, z = 1.6f, dropHeight = 0.20f)
            spawnBody(PropKind.CRATE, x = 1.6f, z = -0.8f, dropHeight = 0.20f)
        } else if (mode == SimulationMode.OPEN_OCEAN) {
            spawnBody(PropKind.BOAT, x = 0f, z = 3.5f, dropHeight = 0.45f, vesselType = vesselType)
            spawnBody(PropKind.BUOY, x = -5.2f, z = -2.4f, dropHeight = 0.25f)
            spawnBody(PropKind.BUOY, x = 6.0f, z = -1.5f, dropHeight = 0.25f)
            spawnBody(PropKind.CRATE, x = -1.8f, z = -5.0f, dropHeight = 0.20f)
            spawnBody(PropKind.CRATE, x = 3.6f, z = 4.2f, dropHeight = 0.20f)
        }

        if (!boatAutopilot) {
            primaryBoat()?.let {
                it.vx = 0f
                it.vz = 0f
            }
        }
        syncShadowCasters()
    }

    /**
     * Hot-swaps the active primary boat's vessel class in place, preserving position and heading
     * while gently shifting seaward if a deeper-draft ship would clip shallow Coastal Cove sand.
     */
    fun setPrimaryBoatVessel(
        vesselType: VesselType,
        params: SimulationParams,
        surface: WaterSurfaceField
    ) {
        val boat = primaryBoat() ?: return
        if (boat.vesselType == vesselType) return
        val spec = BoatHullProfile.specFor(vesselType)
        boat.applyVesselSpec(vesselType)
        boat.isAirborne = false
        boat.airTime = 0f
        boat.vx *= 0.45f
        boat.vz *= 0.45f
        boat.vy = 0f
        boat.vPitch = 0f
        boat.vRoll = 0f
        boat.vYaw = 0f
        if (params.mode == SimulationMode.COASTAL_SHORE) {
            // Ensure deeper-draft hulls (16.6m Yacht / 41.5m Freighter) sit in deep offshore water instead of clipping shallow cove sand
            val requiredDepth = spec.draftDepth + 0.85f
            var tries = 0
            while (tries < 30 && -surface.getSeabedHeight(boat.x, boat.z, params.mode) < requiredDepth) {
                boat.z += 1.6f
                tries++
            }
            val minOffshoreZ = when (vesselType) {
                VesselType.CONTAINER_FREIGHTER -> 28.0f
                VesselType.LUXURY_YACHT -> 13.5f
                else -> Float.NEGATIVE_INFINITY
            }
            if (boat.z < minOffshoreZ) {
                boat.z = minOffshoreZ
            }
        }
        val waterSample = surface.sampleWater(boat.x, boat.z, 0f, params)
        val eqSub = 9.81f / (26.0f * spec.heaveSpringScale)
        boat.y = max(waterSample.height + spec.baseBuoyancyOffset - eqSub, waterSample.seabedHeight + spec.seabedClearance)
        syncShadowCasters()
    }

    fun spawnBody(
        kind: PropKind,
        x: Float,
        z: Float,
        dropHeight: Float = 4.8f,
        vesselType: VesselType = VesselType.PATROL_CRUISER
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
                mass = 1.35f,
                radius = 0.68f,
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
                mass = 0.85f,
                radius = 0.78f,
                halfLength = 0.65f,
                halfWidth = 0.65f,
                buoyancyOffset = 0.16f
            )
            PropKind.BOAT -> {
                val spec = BoatHullProfile.specFor(vesselType)
                BuoyantBody(
                    id = nextId++,
                    kind = PropKind.BOAT,
                    x = x,
                    y = dropHeight,
                    z = z,
                    yaw = 0.4f,
                    mass = spec.baseMass,
                    radius = spec.radius,
                    halfLength = spec.halfLength,
                    halfWidth = spec.halfWidth,
                    buoyancyOffset = spec.baseBuoyancyOffset,
                    vesselType = vesselType,
                    bowSliceZ = spec.sprayStations.first().z * 0.65f,
                    patrolAngle = nextRand() * 6.28f
                )
            }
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
        surface: WaterSurfaceField,
        boatControl: BoatControlInput = BoatControlInput(),
        rockObstacles: List<RockObstacle> = emptyList()
    ) {
        val safeDt = dt.coerceAtLeast(0.0001f)
        val gravity = -9.81f
        val windRad = Math.toRadians(params.windDirectionDeg.toDouble()).toFloat()
        val windDirX = cos(windRad)
        val windDirZ = sin(windRad)
        // Wind leeway + Stokes wave drift direction (waves propagate along windDir)
        val stokesMag = params.waveHeight * params.waveHeight * 0.24f
        val primaryBoatId = primaryBoat()?.id ?: -1

        for (body in bodies) {
            val isPrimaryBoat = body.id == primaryBoatId
            val isBoat = body.kind == PropKind.BOAT
            val spec = if (isBoat) BoatHullProfile.specFor(body.vesselType) else null
            val weightScale = if (isBoat) params.boatWeightScale.coerceIn(0.5f, 3.0f) else 1.0f
            val massRatio = if (spec != null) (spec.baseMass / 8.5f).coerceIn(0.45f, 12.0f) else 1.0f
            val weightInertia = if (isBoat) sqrt(weightScale) * massRatio.pow(0.24f) else 1.0f
            val enginePower = params.boatEnginePower.coerceIn(0.6f, 4.0f)
            if (spec != null) {
                body.mass = spec.baseMass * weightScale
            }

            val cosY = cos(body.yaw)
            val sinY = sin(body.yaw)
            val fx = sinY * body.halfLength
            val fz = cosY * body.halfLength
            val rx = cosY * body.halfWidth
            val rz = -sinY * body.halfWidth

            // 4-point buoyancy sampling (bow +Z, stern -Z, port +X local, starboard -X local).
            // Non-boat floating props (buoys, crates) couple to the live 3D physical wake field so passing ship wakes heave & rock them.
            val coupleWake = !isBoat
            val bow = surface.sampleWater(body.x + fx, body.z + fz, simTime, params, includeWake = coupleWake)
            val stern = surface.sampleWater(body.x - fx, body.z - fz, simTime, params, includeWake = coupleWake)
            val portSide = surface.sampleWater(body.x + rx, body.z + rz, simTime, params, includeWake = coupleWake)
            val starbSide = surface.sampleWater(body.x - rx, body.z - rz, simTime, params, includeWake = coupleWake)

            val bowWaveRise = if (body.hasPrevBowWave) (bow.height - body.prevBowWaveY) / safeDt else 0f
            body.prevBowWaveY = bow.height
            body.hasPrevBowWave = true
            body.sprayCooldown = (body.sprayCooldown - dt).coerceAtLeast(0f)
            body.roosterCooldown = (body.roosterCooldown - dt).coerceAtLeast(0f)
            body.sideSprayCooldown = (body.sideSprayCooldown - dt).coerceAtLeast(0f)

            val avgWaterY = (bow.height + stern.height + portSide.height + starbSide.height) * 0.25f
            val avgNx = (bow.normalX + stern.normalX + portSide.normalX + starbSide.normalX) * 0.25f
            val avgNz = (bow.normalZ + stern.normalZ + portSide.normalZ + starbSide.normalZ) * 0.25f

            // Savitsky (1964) Beam Froude Number: Cv = V / sqrt(g * beam), gated by vessel planing capability
            val fwdSpeedPre = body.vx * sinY + body.vz * cosY
            val hullBeam = (body.halfWidth * 2f).coerceAtLeast(0.5f)
            val canPlane = spec?.canPlane == true
            val cvRaw = if (canPlane) max(0f, fwdSpeedPre) / sqrt(9.81f * hullBeam) else 0f
            val cvEff = if (canPlane) cvRaw / (0.72f + 0.28f * sqrt(weightScale)) else 0f
            val planingEdge0 = if (spec != null && spec.vesselType == VesselType.RACING_HYDROPLANE) 0.78f else 1.15f
            val planingEdge1 = if (spec != null && spec.vesselType == VesselType.RACING_HYDROPLANE) 1.68f else 2.25f
            val humpCenter = (planingEdge0 + 0.13f)
            val humpDelta = (cvEff - humpCenter) / 0.44f
            val humpFactor = if (canPlane && !body.anchored && !body.isGrounded) exp(-humpDelta * humpDelta) else 0f
            val planingRaw = if (canPlane && !body.anchored && !body.isGrounded) {
                smoothstep01(planingEdge0, planingEdge1, cvEff)
            } else {
                0f
            }
            // Smooth hull planing state so lift & HUD indicator transition naturally without jitter
            body.planingFactor += (planingRaw - body.planingFactor) * (dt * 7.5f).coerceAtMost(1f)
            if (!canPlane) body.planingFactor = 0f

            // Static weight displacement offset + Savitsky hydrodynamic planing & hydroplane ram-air lift
            val staticOffset = if (spec != null) {
                val draftScale = (spec.draftDepth / 0.44f).coerceIn(0.65f, 1.85f)
                (spec.baseBuoyancyOffset - (weightScale - 1.0f) * (0.135f * draftScale))
                    .coerceIn(spec.baseBuoyancyOffset - 0.42f, spec.baseBuoyancyOffset + 0.14f)
            } else {
                body.buoyancyOffset
            }
            val planingLiftRise = if (spec != null && canPlane) {
                val liftScale = (spec.planingLiftMax / 0.36f).coerceIn(0f, 1.2f)
                val basePlanLift = (body.planingFactor * (0.24f + 0.036f * min(max(cvEff - planingEdge0, 0f), 3.4f)) / (0.78f + 0.22f * sqrt(weightScale))) * liftScale
                val ramAirLift = spec.ramAirLiftGain * (max(0f, fwdSpeedPre) / 22f).coerceIn(0f, 1.35f).pow(2f)
                (basePlanLift + ramAirLift).coerceIn(0f, spec.planingLiftMax + spec.ramAirLiftGain)
            } else {
                0f
            }
            val effectiveBuoyancyOffset = staticOffset + planingLiftRise
            val submergence = (avgWaterY + effectiveBuoyancyOffset) - body.y

            // Sync drop/weigh anchor state for the primary boat
            if (isPrimaryBoat && spec != null) {
                val wantAnchor = params.boatAnchored && !params.boatAutopilot
                if (wantAnchor && !body.anchored) {
                    val ax = body.x + sinY * spec.bowAnchorZ
                    val az = body.z + cosY * spec.bowAnchorZ
                    val seabedY = surface.getSeabedHeight(ax, az, params.mode)
                    val waterDepth = max(0.3f, avgWaterY - seabedY)
                    body.anchored = true
                    body.anchorX = ax
                    body.anchorZ = az
                    body.anchorY = max(seabedY, avgWaterY - 9.5f)
                    body.anchorRodeLength = (2.1f + spec.halfLength * 0.45f + waterDepth * 0.95f).coerceIn(2.4f, 14.0f)
                } else if (!wantAnchor && body.anchored) {
                    body.anchored = false
                }
            } else {
                body.anchored = false
            }

            var dynamicTrimPitch = 0f
            var turnBankRoll = 0f

            if (body.kind == PropKind.BOAT && params.boatAutopilot) {
                // Vessel-scaled scenic patrol autopilot loop (stately offshore loops for 16.6m Yacht & 41.5m Freighter)
                val orbitSpec = spec ?: BoatHullProfile.specFor(body.vesselType)
                val orbitR = orbitSpec.autopilotOrbitRadius
                val cruiseSpeed = orbitSpec.autopilotCruiseSpeed
                val angVel = (cruiseSpeed / orbitR).coerceIn(0.08f, 0.52f)
                body.patrolAngle += dt * angVel
                val targetX = cos(body.patrolAngle) * orbitR
                val centerZ = if (params.mode == SimulationMode.COASTAL_SHORE) {
                    when (body.vesselType) {
                        VesselType.CONTAINER_FREIGHTER -> 42.0f
                        VesselType.LUXURY_YACHT -> 18.0f
                        else -> 3.6f
                    }
                } else {
                    0.0f
                }
                val radiusZ = if (params.mode == SimulationMode.COASTAL_SHORE) {
                    when (body.vesselType) {
                        VesselType.CONTAINER_FREIGHTER -> 14.0f
                        VesselType.LUXURY_YACHT -> 8.5f
                        else -> 3.4f
                    }
                } else {
                    orbitR * 0.94f
                }
                val targetZ = centerZ + sin(body.patrolAngle) * radiusZ

                val dx = targetX - body.x
                val dz = targetZ - body.z
                val dist = sqrt(dx * dx + dz * dz).coerceAtLeast(0.001f)
                val desiredVx = (dx / dist) * cruiseSpeed
                val desiredVz = (dz / dist) * cruiseSpeed
                val accelRate = (2.2f / (0.65f + 0.35f * weightInertia)).coerceIn(0.65f, 2.6f)
                body.vx += (desiredVx - body.vx) * (dt * accelRate).coerceAtMost(1f)
                body.vz += (desiredVz - body.vz) * (dt * accelRate).coerceAtMost(1f)
                val targetYaw = atan2(body.vx, body.vz)
                var yawDiff = targetYaw - body.yaw
                while (yawDiff > Math.PI) yawDiff -= (2.0 * Math.PI).toFloat()
                while (yawDiff < -Math.PI) yawDiff += (2.0 * Math.PI).toFloat()
                val turnRate = (3.5f / (0.60f + 0.40f * weightInertia)).coerceIn(0.9f, 4.0f)
                body.yaw += yawDiff * (dt * turnRate).coerceAtMost(1f)
                body.vYaw *= (1f - 5f * dt).coerceAtLeast(0f)

                val controlBlend = (dt * 7.5f).coerceIn(0.05f, 1f)
                val targetAutoSteer = (-yawDiff * 1.4f).coerceIn(-0.85f, 0.85f)
                val targetAutoThrottle = (cruiseSpeed / 8.5f).coerceIn(0.28f, 0.72f)
                body.helmSteerSmoothed += (targetAutoSteer - body.helmSteerSmoothed) * controlBlend
                body.helmThrottleSmoothed += (targetAutoThrottle - body.helmThrottleSmoothed) * controlBlend
            } else {
                // 1. Realistic Environmental Drift (Wind leeway + Live FFT wave-slope surfing + Stokes drift)
                // Heavier boats resist wind leeway and chop deflection more than light hulls.
                val windage = when (body.kind) {
                    PropKind.CRATE -> 0.085f
                    PropKind.BUOY -> 0.068f
                    PropKind.BOAT -> 0.056f / weightInertia
                }
                val waveSlopePush = when (body.kind) {
                    PropKind.CRATE -> 3.6f
                    PropKind.BUOY -> 2.8f
                    PropKind.BOAT -> 1.90f / weightInertia
                }
                val driftScale = if (body.isGrounded) 0.25f else 1.0f
                val stokesForBody = if (isBoat) stokesMag / (0.72f + 0.28f * weightInertia) else stokesMag
                val windAccelX = windDirX * (params.windSpeed * windage + stokesForBody) * driftScale
                val windAccelZ = windDirZ * (params.windSpeed * windage + stokesForBody) * driftScale
                // Water normal points up-and-downslope (Nx = -dh/dx), so floating objects surf along +normalXZ
                val slopeAccelX = avgNx * waveSlopePush * driftScale
                val slopeAccelZ = avgNz * waveSlopePush * driftScale

                if (submergence > 0f && !body.isAirborne) {
                    body.vx += (windAccelX + slopeAccelX) * dt
                    body.vz += (windAccelZ + slopeAccelZ) * dt
                } else if (body.wasSubmerged && !isBoat) {
                    body.vx += (windAccelX + slopeAccelX) * dt
                    body.vz += (windAccelZ + slopeAccelZ) * dt
                }

                // 2. Manual Helm Propulsion & Rudder Steering for primary boat (props only push while in water!)
                if (isPrimaryBoat && spec != null) {
                    val throttle = boatControl.throttle.coerceIn(-1f, 1f)
                    val steer = boatControl.steer.coerceIn(-1f, 1f)
                    val controlBlend = (dt * 9.0f).coerceIn(0.05f, 1f)
                    body.helmSteerSmoothed += (steer - body.helmSteerSmoothed) * controlBlend
                    body.helmThrottleSmoothed += (throttle - body.helmThrottleSmoothed) * controlBlend

                    if (submergence > -0.06f && !body.isAirborne) {
                        val fwdSpeed = body.vx * sinY + body.vz * cosY

                        // Vessel-specific propulsion: Hydroplane rockets on ram-air, Cruiser planes briskly,
                        // Yacht accelerates smoothly, Container Freighter builds momentum slowly with huge inertia.
                        if (abs(throttle) > 0.04f) {
                            val massAccelScale = 1f / (0.60f + 0.40f * weightInertia)
                            val accel = if (throttle > 0f) {
                                throttle * (if (body.anchored) 2.2f else 6.2f * spec.thrustScale * enginePower * massAccelScale)
                            } else {
                                val revPower = 0.65f + 0.35f * min(enginePower, 2.5f)
                                throttle * (if (body.anchored) 1.6f else 4.6f * spec.reverseThrustScale * revPower * massAccelScale)
                            }
                            body.vx += sinY * accel * dt
                            body.vz += cosY * accel * dt
                        }

                        // Rudder / skid-fin / twin-outboard steering scaled by vessel yawTorque & inertia
                        if (abs(steer) > 0.03f) {
                            val reverseSign = if (fwdSpeed < -0.35f && throttle < -0.05f) -1f else 1f
                            val speedCurve = (abs(fwdSpeed) / 4.2f).coerceAtMost(1.35f) / (1f + max(0f, abs(fwdSpeed) - 12f) * 0.032f)
                            val flowAuthority = (0.48f + speedCurve + abs(throttle) * 0.42f).coerceIn(0.45f, 1.65f)
                            val turnInertiaScale = 1f / (0.76f + 0.24f * weightInertia)
                            val yawAuthority = spec.yawTorque / 3.8f
                            val desiredTurnRate = -steer * reverseSign * 1.48f * yawAuthority * flowAuthority * turnInertiaScale
                            body.vYaw += (desiredTurnRate - body.vYaw) * (dt * (6.5f * yawAuthority.coerceIn(0.45f, 1.4f) / (0.75f + 0.25f * weightInertia))).coerceAtMost(1f)
                        }

                        // Running trim pitch: Cruisers climb over hump, Hydroplanes ride flat on 3 points, Freighters stay dead-level
                        val trimScale = (spec.maxTrimPitchRad / 0.145f).coerceIn(0.12f, 1.25f)
                        dynamicTrimPitch = if (fwdSpeed >= 0f) {
                            val humpPitch = humpFactor * 0.19f * trimScale
                            val planePitch = body.planingFactor * (0.095f + 0.015f * min(max(cvEff - 1.5f, 0f), 3.2f)) * trimScale
                            val lowSpeedTrim = (fwdSpeed * 0.014f).coerceAtMost(0.06f) * (1f - body.planingFactor) * trimScale
                            ((humpPitch + planePitch + lowSpeedTrim) / (0.76f + 0.24f * weightInertia)).coerceIn(0f, 0.26f)
                        } else {
                            (fwdSpeed * 0.022f * trimScale).coerceIn(-0.08f, 0f)
                        }
                        val bankScale = (spec.turnBankFactor * (0.75f + body.planingFactor * 0.25f)) / (0.75f + 0.25f * weightInertia)
                        turnBankRoll = (-body.vYaw * (fwdSpeed / 6.0f).coerceIn(-0.6f, 1.45f) * bankScale).coerceIn(-0.30f, 0.30f)
                    }
                }

                // 3. Drop Anchor Rode Tether (catenary pull + bow weathervaning into wind/rode)
                if (body.anchored && spec != null) {
                    val bowX = body.x + sinY * spec.bowAnchorZ
                    val bowZ = body.z + cosY * spec.bowAnchorZ
                    val toAnchorX = body.anchorX - bowX
                    val toAnchorZ = body.anchorZ - bowZ
                    val horizDist = sqrt(toAnchorX * toAnchorX + toAnchorZ * toAnchorZ)
                    val depthSpan = abs(avgWaterY - body.anchorY)
                    val maxHorizRode = sqrt(max(0.64f, body.anchorRodeLength * body.anchorRodeLength - depthSpan * depthSpan * 0.65f))
                        .coerceIn(1.1f, 5.2f)

                    if (horizDist > maxHorizRode) {
                        val invDist = 1f / horizDist.coerceAtLeast(0.001f)
                        val dirX = toAnchorX * invDist
                        val dirZ = toAnchorZ * invDist
                        val stretch = horizDist - maxHorizRode
                        // Smooth elastic catenary chain restoring force + damping
                        val pull = (stretch * 14.5f).coerceAtMost(24f)
                        body.vx += dirX * pull * dt
                        body.vz += dirZ * pull * dt
                        val vAway = -(body.vx * dirX + body.vz * dirZ)
                        if (vAway > 0f) {
                            body.vx += dirX * vAway * (dt * 5.0f).coerceAtMost(0.85f)
                            body.vz += dirZ * vAway * (dt * 5.0f).coerceAtMost(0.85f)
                        }
                        // Weathervane bow smoothly toward the anchor rode direction
                        val rodeYaw = atan2(dirX, dirZ)
                        var yawDiff = rodeYaw - body.yaw
                        while (yawDiff > Math.PI) yawDiff -= (2.0 * Math.PI).toFloat()
                        while (yawDiff < -Math.PI) yawDiff += (2.0 * Math.PI).toFloat()
                        body.vYaw += yawDiff * 2.4f * dt
                    } else if (params.windSpeed > 1.5f) {
                        // Gentle weathervaning into incoming wind while riding on slack rode
                        val intoWindYaw = atan2(-windDirX, -windDirZ)
                        var yawDiff = intoWindYaw - body.yaw
                        while (yawDiff > Math.PI) yawDiff -= (2.0 * Math.PI).toFloat()
                        while (yawDiff < -Math.PI) yawDiff += (2.0 * Math.PI).toFloat()
                        body.vYaw += yawDiff * 0.55f * dt
                    }
                    // Extra chain drag dampens jitter while riding at anchor
                    body.vx *= (1f - 1.35f * dt).coerceAtLeast(0.2f)
                    body.vz *= (1f - 1.35f * dt).coerceAtLeast(0.2f)
                }

                // 4. Expanded open-water cruising arena (220m Open Ocean, 140m Coastal for 45 kt runs; 34m for loose props)
                val arenaCenterZ = if (params.mode == SimulationMode.COASTAL_SHORE) -4.0f else 0f
                val maxArenaRadius = when {
                    !isBoat -> 34.0f
                    params.mode == SimulationMode.OPEN_OCEAN -> 220.0f
                    else -> 140.0f
                }
                val rX = body.x
                val rZ = body.z - arenaCenterZ
                val rDist = sqrt(rX * rX + rZ * rZ)
                if (rDist > maxArenaRadius) {
                    val push = ((rDist - maxArenaRadius) * 0.65f).coerceAtMost(5.5f)
                    body.vx -= (rX / rDist) * push * dt
                    body.vz -= (rZ / rDist) * push * dt
                }
            }

            // 5. Buoyancy lift, Savitsky planing drag, wave-crest launch, and airborne ballistic physics
            var beachPitchHint = 0f
            if (submergence > 0f) {
                val reEnteringFromJump = body.isAirborne || (!body.wasSubmerged && body.vy < -1.75f)
                val splashThreshold = if (isBoat) -1.75f else -2.1f
                if (reEnteringFromJump && body.vy < splashThreshold) {
                    val impactSpeed = (-body.vy).coerceIn(1.75f, 12.5f)
                    val impactScale = ((impactSpeed - 1.5f) / 6.5f).coerceIn(0.28f, 1.35f)
                    val massSplashBoost = if (isBoat) (0.82f + weightScale * 0.18f) else 1.0f
                    surface.injectRipple(
                        body.x,
                        body.z,
                        simTime,
                        amplitude = ((0.06f + impactScale * 0.12f) * massSplashBoost).coerceAtMost(0.24f)
                    )
                    if (params.sprayEnabled) {
                        if (isBoat) {
                            emitHullSplashdownSheets(
                                body = body,
                                sinY = sinY,
                                cosY = cosY,
                                waterY = avgWaterY,
                                impactSpeed = impactSpeed,
                                weightScale = weightScale
                            )
                            surface.foamField.stampFoam(
                                body.x,
                                body.z,
                                (0.65f + impactScale * 0.30f).coerceAtMost(0.96f),
                                radiusMeters = (1.6f + impactScale * 0.85f).coerceAtMost(2.8f)
                            )
                        } else {
                            emitSplashBurst(
                                body.x,
                                avgWaterY + 0.14f,
                                body.z,
                                count = (6 + (impactScale * 11f * massSplashBoost).toInt()).coerceIn(6, 22),
                                strength = (1.25f + impactScale * 1.55f) * (0.9f + weightScale * 0.08f)
                            )
                        }
                    }
                    // Absorb part of vertical impact energy with realistic bow slap
                    if (isBoat) {
                        body.vPitch -= (impactScale * 0.35f / weightInertia).coerceAtMost(0.45f)
                    }
                }
                body.wasSubmerged = true
                body.isAirborne = false
                body.airTime = 0f

                val heaveSpring = if (spec != null) (26.0f * spec.heaveSpringScale) / (0.76f + 0.24f * sqrt(weightScale)) else 26.0f
                val heaveDamp = if (spec != null) (3.6f * (0.85f + 0.15f * weightInertia)) else 3.6f
                val lift = submergence * heaveSpring
                body.vy += (gravity + lift) * dt
                // When cresting a steep wave at planing speed, avoid artificially sucking the hull back down
                val effectiveHeaveDamp = if (spec != null && spec.waveJumpGain > 0.05f && body.planingFactor > 0.35f && body.vy > 1.2f && submergence < 0.26f) {
                    heaveDamp * 0.30f
                } else {
                    heaveDamp
                }
                body.vy *= (1f - effectiveHeaveDamp * dt).coerceAtLeast(0.2f)

                // Wave-crest ramp launching when hydroplaning at high speed over steep swells (0 for Freighter!)
                if (spec != null && spec.waveJumpGain > 0.05f && !params.boatAutopilot && !body.anchored && !body.isGrounded && body.planingFactor > 0.25f && fwdSpeedPre > 6.2f) {
                    val waveRampSlope = (bow.height - stern.height) / (body.halfLength * 2f)
                    if (waveRampSlope > 0.040f) {
                        val rampVy = (fwdSpeedPre * waveRampSlope * 0.78f + max(0f, bowWaveRise) * 0.35f) *
                            body.planingFactor * spec.waveJumpGain / (0.72f + 0.28f * weightInertia)
                        if (rampVy > body.vy && rampVy > 0.85f) {
                            body.vy += (rampVy - body.vy) * (dt * 10.5f).coerceAtMost(0.85f)
                        }
                    }
                }

                if (spec != null && !params.boatAutopilot) {
                    // Vessel-tuned drag model: planing reduction + hump resistance + quadratic spray/aero/wave drag
                    val fwdV = body.vx * sinY + body.vz * cosY
                    val latV = body.vx * cosY - body.vz * sinY
                    val headingDotWind = sinY * windDirX + cosY * windDirZ
                    val headSeaDrag = if (fwdV > 0.2f && headingDotWind < 0f) {
                        (-headingDotWind) * (params.windSpeed * 0.012f + params.waveHeight * 0.14f) / (0.72f + 0.28f * weightInertia)
                    } else {
                        0f
                    }
                    val wettedDragBase = spec.baseDrag * (1f - 0.39f * body.planingFactor) * (0.86f + 0.14f * sqrt(weightScale))
                    val humpDrag = if (fwdV > 0f && spec.canPlane) humpFactor * (0.34f * (0.55f + 0.45f * sqrt(weightScale))) else 0f
                    val linearFwdDrag = wettedDragBase + humpDrag + headSeaDrag + spec.quadDrag * abs(fwdV)
                    val newFwd = fwdV * (1f - linearFwdDrag * dt).coerceAtLeast(0.18f)
                    val latDrag = (spec.latDrag * (1f - 0.18f * body.planingFactor)) / (0.82f + 0.18f * sqrt(weightScale))
                    val newLat = latV * (1f - latDrag * dt).coerceAtLeast(0.15f)
                    body.vx = sinY * newFwd + cosY * newLat
                    body.vz = cosY * newFwd - sinY * newLat
                    body.vYaw *= (1f - (spec.yawDamp / (0.80f + 0.20f * sqrt(weightScale))) * dt).coerceAtLeast(0.2f)
                } else {
                    val waterDrag = if (body.kind == PropKind.CRATE) 1.05f else 0.92f
                    body.vx *= (1f - waterDrag * dt).coerceAtLeast(0.2f)
                    body.vz *= (1f - waterDrag * dt).coerceAtLeast(0.2f)
                    body.vYaw *= (1f - 2.4f * dt).coerceAtLeast(0.2f)
                }

                // Sand beaching friction, inland stop, and reverse-off recovery
                beachPitchHint = MarineCollisionSolver.applyShoreBeaching(body, dt, avgWaterY, params, surface)

                // Large displacement ships and gyro-stabilized yachts filter ocean chop for a commanding ride
                val waveTiltScale = if (spec != null) (spec.waveTiltDamping / (0.74f + 0.26f * sqrt(weightScale))) else 0.78f
                val wavePitch = atan2(bow.height - stern.height, body.halfLength * 2f) * waveTiltScale
                val targetPitch = if (body.isGrounded && isBoat) {
                    wavePitch * 0.35f + beachPitchHint + dynamicTrimPitch * 0.3f
                } else {
                    wavePitch + dynamicTrimPitch
                }
                // Positive OpenGL rotateM(+roll, Z) lifts local +X (portSide) and lowers local -X (starbSide)
                val targetRoll = atan2(portSide.height - starbSide.height, body.halfWidth * 2f) * waveTiltScale + turnBankRoll

                val rotSpring = if (spec != null) (18f * spec.rotSpringScale) / sqrt(weightScale) else 18f
                val rotDamp = if (spec != null) 4.2f * (0.85f + 0.15f * weightInertia) else 4.2f
                body.vPitch += (targetPitch - body.pitch) * rotSpring * dt
                body.vRoll += (targetRoll - body.roll) * rotSpring * dt
                body.vPitch *= (1f - rotDamp * dt).coerceAtLeast(0.2f)
                body.vRoll *= (1f - rotDamp * dt).coerceAtLeast(0.2f)
                body.pitch = (body.pitch + body.vPitch * dt).coerceIn(-0.62f, 0.62f)
                body.roll = (body.roll + body.vRoll * dt).coerceIn(-0.62f, 0.62f)

                if (!(isBoat && params.boatAutopilot)) {
                    body.yaw += body.vYaw * dt
                }

                // Boat-only path-aligned Kelvin V-wake, rooster-tail planing spray & physics-gated bow spray
                if (spec != null) {
                    val horizSpeed = sqrt(body.vx * body.vx + body.vz * body.vz)
                    val hydro = WaterSurfaceField.computeHydroWakeMetrics(
                        spec = spec,
                        speed = horizSpeed,
                        weightScale = weightScale,
                        planingFactor = body.planingFactor,
                        yawRate = body.vYaw
                    )
                    val sternDist = abs(spec.sternZ)
                    val sternX = body.x - sinY * sternDist
                    val sternZ = body.z - cosY * sternDist
                    val distMoved = if (body.lastWakeX.isNaN()) {
                        hydro.sternStepMeters + 1f
                    } else {
                        val dx = sternX - body.lastWakeX
                        val dz = sternZ - body.lastWakeZ
                        sqrt(dx * dx + dz * dz)
                    }
                    body.wakeTimer += dt
                    if (horizSpeed > 0.55f && (distMoved >= hydro.sternStepMeters || body.wakeTimer >= 0.24f)) {
                        body.wakeTimer = 0f
                        body.lastWakeX = sternX
                        body.lastWakeZ = sternZ
                        val pathX = body.vx / horizSpeed
                        val pathZ = body.vz / horizSpeed
                        surface.injectWakeNode(
                            x = sternX,
                            z = sternZ,
                            fwdX = pathX,
                            fwdZ = pathZ,
                            simTime = simTime,
                            speedNorm = hydro.foamEnergy,
                            widthScale = hydro.widthScale,
                            persistScale = hydro.persistScale
                        )
                        if (params.sprayEnabled && horizSpeed > 1.2f && !body.isGrounded) {
                            emitUnderwaterBubbles(sternX, stern.height - spec.draftDepth * 1.05f, sternZ, count = spec.sternBubbleCount)
                        }
                    }

                    // Vessel-specific transom rooster-tail plume (dense atomized jet fan for Hydroplane, crisp for Cruiser, 0 for Freighter)
                    val roosterMinSpeed = if (spec.roosterTailScale > 2.0f) 5.2f else 8.5f
                    val roosterMinPlan = if (spec.roosterTailScale > 2.0f) 0.20f else 0.45f
                    if (params.sprayEnabled && spec.roosterTailScale > 0.05f && body.planingFactor > roosterMinPlan &&
                        horizSpeed > roosterMinSpeed && !body.isGrounded && body.roosterCooldown <= 0f
                    ) {
                        val sternDist = abs(spec.sternZ) + (if (spec.roosterTailScale > 2.0f) 0.02f else 0.16f)
                        val sternX = body.x - sinY * sternDist
                        val sternZ = body.z - cosY * sternDist
                        val pathX = body.vx / horizSpeed
                        val pathZ = body.vz / horizSpeed
                        val baseStrength = (0.68f + (horizSpeed - roosterMinSpeed) * 0.075f).coerceIn(0.68f, 2.05f)
                        val plumeStrength = (baseStrength * (0.65f + 0.35f * spec.roosterTailScale)).coerceIn(0.45f, 3.85f)
                        val plumeCount = when {
                            spec.roosterTailScale > 2.0f -> if (horizSpeed > 13f) 14 else 9
                            horizSpeed > 15f -> 3
                            else -> 2
                        }
                        emitRoosterTail(
                            x = sternX,
                            y = stern.height + 0.02f,
                            z = sternZ,
                            fwdX = pathX,
                            fwdZ = pathZ,
                            boatVx = body.vx,
                            boatVz = body.vz,
                            count = plumeCount,
                            strength = plumeStrength,
                            roosterScale = spec.roosterTailScale
                        )
                        val baseCooldown = if (spec.roosterTailScale > 2.0f) 0.020f else (0.11f - body.planingFactor * 0.04f)
                        body.roosterCooldown = baseCooldown.coerceIn(0.018f, 0.12f)
                    }

                    // Multi-station V-hull hydrodynamic spray & bow-shoulder slicing calculation
                    // driven by VesselHullSpec (stations, deadrise, flare, beam), weight, speed, turns, and live FFT waves
                    evaluateHullStationSpray(
                        body = body,
                        spec = spec,
                        sinY = sinY,
                        cosY = cosY,
                        fwdSpeed = fwdSpeedPre,
                        weightScale = weightScale,
                        safeDt = safeDt,
                        simTime = simTime,
                        params = params,
                        surface = surface
                    )

                    // Natural physics-gated bow spray on real wave crest impacts
                    if (params.sprayEnabled && horizSpeed > 1.8f && !body.isGrounded && body.sprayCooldown <= 0f) {
                        val bowVertVel = body.vy + body.vPitch * body.halfLength
                        val relativePlunge = max(0f, bowWaveRise - bowVertVel)
                        val waveSlopeBump = max(0f, bow.height - avgWaterY)
                        val seaStateEnergy = params.waveHeight * 0.65f + params.windSpeed * 0.025f
                        val plungeImpact = relativePlunge + waveSlopeBump * 1.6f
                        if (seaStateEnergy > 0.42f && plungeImpact > 0.92f) {
                            val bowX = body.x + sinY * spec.bowAnchorZ
                            val bowZ = body.z + cosY * spec.bowAnchorZ
                            val pathX = body.vx / horizSpeed
                            val pathZ = body.vz / horizSpeed
                            val sprayStrength = ((0.75f + (plungeImpact - 0.85f) * 0.55f + seaStateEnergy * 0.25f) *
                                (0.85f + weightScale * 0.12f) * spec.sprayHeightScale)
                                .coerceIn(0.8f, 2.8f)
                            val count = (2 + ((plungeImpact - 0.85f) * 3.5f * spec.sprayFluxScale).toInt()).coerceIn(2, 9)
                            emitBowSpray(
                                x = bowX,
                                y = bow.height + 0.10f,
                                z = bowZ,
                                fwdX = pathX,
                                fwdZ = pathZ,
                                boatVx = body.vx,
                                boatVz = body.vz,
                                count = count,
                                strength = sprayStrength
                            )
                            body.sprayCooldown = (0.28f + nextRand() * 0.34f).coerceIn(0.24f, 0.70f)
                        }
                    }
                }
            } else {
                // Airborne ballistic arc (wave jump or initial drop): pure gravity + mild aerodynamic stability
                body.vy += gravity * dt
                body.isGrounded = false
                body.bowSliceIntensity = 0f
                val airborneClearance = if (spec != null) {
                    if (spec.waveJumpGain <= 0.01f) {
                        // Full-displacement heavy ships (e.g. Container Freighter) only go airborne if dropped completely clear of water
                        -(spec.draftDepth + 0.35f)
                    } else {
                        -(0.10f + max(0f, spec.draftDepth - 0.48f))
                    }
                } else {
                    -0.10f
                }
                val isClearOfWater = !isBoat || submergence < airborneClearance
                if (isBoat && isClearOfWater) {
                    val sheetFade = (1f - dt * 14f).coerceAtLeast(0f)
                    for (sideArr in body.spraySheetStations) {
                        for (st in sideArr) {
                            st.alpha *= sheetFade
                            st.reach *= sheetFade
                            st.peakHeight *= sheetFade
                        }
                    }
                }
                body.airTime += dt
                if (isBoat && body.airTime > 0.06f && submergence < airborneClearance) {
                    body.isAirborne = true
                    if (body.airTime > 0.08f && submergence < airborneClearance - 0.06f) {
                        body.wasSubmerged = false // re-arm full splashdown ripple + spray on landing
                    }
                    // Minimal air drag and smooth aerodynamic pitch/roll leveling during flight
                    val airDrag = (1f - 0.07f * dt).coerceAtLeast(0.85f)
                    body.vx *= airDrag
                    body.vz *= airDrag
                    body.vPitch += (0.04f - body.pitch) * 2.2f * dt
                    body.vRoll += (0f - body.roll) * 2.5f * dt
                    body.vPitch *= (1f - 1.8f * dt).coerceAtLeast(0.4f)
                    body.vRoll *= (1f - 2.0f * dt).coerceAtLeast(0.4f)
                    body.vYaw *= (1f - 1.2f * dt).coerceAtLeast(0.4f)
                    body.pitch = (body.pitch + body.vPitch * dt).coerceIn(-0.62f, 0.62f)
                    body.roll = (body.roll + body.vRoll * dt).coerceIn(-0.62f, 0.62f)
                    body.yaw += body.vYaw * dt
                } else if (isBoat && spec != null && !isClearOfWater) {
                    // Deep keel still immersed in wave trough: gently damp heave & settle back without airborne snap
                    body.vy *= (1f - 1.8f * dt).coerceAtLeast(0.4f)
                    val waveTiltScale = spec.waveTiltDamping / (0.74f + 0.26f * sqrt(weightScale))
                    val targetPitch = atan2(bow.height - stern.height, body.halfLength * 2f) * waveTiltScale
                    val targetRoll = atan2(portSide.height - starbSide.height, body.halfWidth * 2f) * waveTiltScale
                    val rotSpring = (12f * spec.rotSpringScale) / sqrt(weightScale)
                    body.vPitch += (targetPitch - body.pitch) * rotSpring * dt
                    body.vRoll += (targetRoll - body.roll) * rotSpring * dt
                    body.vPitch *= (1f - 3.6f * dt).coerceAtLeast(0.3f)
                    body.vRoll *= (1f - 3.6f * dt).coerceAtLeast(0.3f)
                    body.pitch = (body.pitch + body.vPitch * dt).coerceIn(-0.62f, 0.62f)
                    body.roll = (body.roll + body.vRoll * dt).coerceIn(-0.62f, 0.62f)
                }
            }

            body.x += body.vx * dt
            body.y += body.vy * dt
            body.z += body.vz * dt
        }

        // 6. Multi-body rigid collisions (Boat <-> Crates/Buoys/Boats & Objects <-> Coastal Rocks)
        MarineCollisionSolver.resolveAll(
            bodies = bodies,
            rocks = rockObstacles,
            simTime = simTime,
            params = params,
            surface = surface
        ) { ix, iy, iz, impactSpeed ->
            val scale = ((impactSpeed - 1.0f) / 3.5f).coerceIn(0.25f, 1.0f)
            surface.injectRipple(ix, iz, simTime, amplitude = (0.04f + scale * 0.08f).coerceAtMost(0.13f))
            if (params.sprayEnabled) {
                emitSplashBurst(ix, iy + 0.08f, iz, count = (3 + (scale * 5f).toInt()).coerceIn(3, 8), strength = 0.85f + scale * 0.9f)
            }
        }

        // 7. Enforce open-water containment for buoys/crates and clamp every body cleanly above the seabed
        for (body in bodies) {
            MarineCollisionSolver.enforcePropOpenWater(body, params, surface)
            val seabed = surface.getSeabedHeight(body.x, body.z, params.mode)
            val clearance = if (body.kind == PropKind.BOAT) {
                BoatHullProfile.specFor(body.vesselType).seabedClearance
            } else {
                body.radius * 0.45f
            }
            val floorY = seabed + clearance
            if (body.y < floorY) {
                body.y = floorY
                if (body.vy < 0f) body.vy = -body.vy * 0.18f
            }
        }

        // 8. Ambient wind-sheared spindrift mist off steep breaking crests only in gale/storm winds
        if (params.sprayEnabled && params.windSpeed > 16f) {
            val stormStrength = ((params.windSpeed - 16f) / 14f).coerceIn(0f, 1f)
            if (nextRand() < stormStrength * 0.45f) {
                val sx = (nextRand() - 0.5f) * 24f
                val sz = (nextRand() - 0.5f) * 24f
                val sample = surface.sampleWater(sx, sz, simTime, params)
                if (sample.foamFactor > 0.55f && sample.height > 0.35f) {
                    emitDirectionalPlume(
                        x = sx,
                        y = sample.height + 0.08f,
                        z = sz,
                        dirX = windDirX,
                        dirZ = windDirZ,
                        count = 2,
                        strength = 1.0f + stormStrength * 1.1f
                    )
                }
            }
        }

        // 9. Integrate active fine spray droplets & rising 3D underwater bubbles
        val windX = windDirX * params.windSpeed * 0.032f
        val windZ = windDirZ * params.windSpeed * 0.032f
        for (p in sprayParticles) {
            if (p.life <= 0f) continue
            p.life -= dt
            if (p.isBubble) {
                p.vy += (1.15f - p.vy) * (dt * 2.4f).coerceAtMost(1f)
                p.vx += sin(simTime * 5.0f + p.z * 2.1f) * 0.35f * dt
                p.vz += cos(simTime * 4.5f + p.x * 2.1f) * 0.35f * dt
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.z += p.vz * dt
                if (p.y > -0.04f) p.life = 0f
            } else if (p.isDroplet) {
                // Crisp water droplet clusters follow snappier ballistic arcs with lighter air drag
                p.vy -= 8.8f * dt
                val drag = (1f - 0.72f * dt).coerceAtLeast(0.45f)
                p.vx = p.vx * drag + windX * dt * 2.2f
                p.vz = p.vz * drag + windZ * dt * 2.2f
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.z += p.vz * dt
                if (p.y < -1.45f && p.vy < 0f) p.life = 0f
            } else {
                // Billowing V-wing mist clouds hang airily and shear smoothly downwind
                p.vy -= 5.2f * dt
                val drag = (1f - 1.45f * dt).coerceAtLeast(0.30f)
                p.vx = p.vx * drag + windX * dt * 4.4f
                p.vz = p.vz * drag + windZ * dt * 4.4f
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.z += p.vz * dt
                if (p.y < -1.45f && p.vy < 0f) p.life = 0f
            }
        }

        syncShadowCasters()
    }

    fun emitSplashBurst(x: Float, y: Float, z: Float, count: Int, strength: Float) {
        for (i in 0 until count) {
            val p = sprayParticles[sprayCursor]
            sprayCursor = (sprayCursor + 1) % MAX_SPRAY
            val angle = nextRand() * 6.28318f
            val radial = (0.45f + nextRand() * 0.85f) * strength
            p.x = x + cos(angle) * (0.14f + nextRand() * 0.24f)
            p.y = y + nextRand() * 0.08f
            p.z = z + sin(angle) * (0.14f + nextRand() * 0.24f)
            p.vx = cos(angle) * radial * 0.85f
            p.vy = (0.55f + nextRand() * 0.85f) * strength
            p.vz = sin(angle) * radial * 0.85f
            p.maxLife = 0.34f + nextRand() * 0.38f
            p.life = p.maxLife
            p.size = 0.09f + nextRand() * 0.13f
            p.isBubble = false
            p.isDroplet = (i and 1) == 1
        }
    }

    fun emitBowSpray(
        x: Float,
        y: Float,
        z: Float,
        fwdX: Float,
        fwdZ: Float,
        boatVx: Float,
        boatVz: Float,
        count: Int,
        strength: Float
    ) {
        val rightX = -fwdZ
        val rightZ = fwdX
        for (i in 0 until count) {
            val p = sprayParticles[sprayCursor]
            sprayCursor = (sprayCursor + 1) % MAX_SPRAY
            val side = if ((i and 1) == 0) 1f else -1f
            val lateral = (0.85f + nextRand() * 0.75f) * strength * side
            val aft = -(0.20f + nextRand() * 0.45f) * strength
            p.x = x + rightX * (0.28f * side) + (nextRand() - 0.5f) * 0.18f
            p.y = y + nextRand() * 0.06f
            p.z = z + rightZ * (0.28f * side) + (nextRand() - 0.5f) * 0.18f
            p.vx = boatVx * 0.35f + rightX * lateral + fwdX * aft
            p.vy = (0.48f + nextRand() * 0.68f) * strength
            p.vz = boatVz * 0.35f + rightZ * lateral + fwdZ * aft
            p.maxLife = 0.28f + nextRand() * 0.32f
            p.life = p.maxLife
            p.size = 0.08f + nextRand() * 0.11f
            p.isBubble = false
            p.isDroplet = (i and 1) == 1
        }
    }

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
            val spread = (0.30f + nextRand() * 0.65f) * strength
            p.x = x + (nextRand() - 0.5f) * 0.55f
            p.y = y + nextRand() * 0.16f
            p.z = z + (nextRand() - 0.5f) * 0.55f
            p.vx = dirX * (0.55f + nextRand() * 0.75f) * strength + cos(spreadAngle) * spread * 0.42f
            p.vy = (0.68f + nextRand() * 0.85f) * strength
            p.vz = dirZ * (0.55f + nextRand() * 0.75f) * strength + sin(spreadAngle) * spread * 0.42f
            p.maxLife = 0.42f + nextRand() * 0.48f
            p.life = p.maxLife
            p.size = 0.12f + nextRand() * 0.18f
            p.isBubble = false
            p.isDroplet = false
        }
    }

    /**
     * Emits an energetic two-layer backlit surf plume when an incoming swell slams a coastal rock:
     *  - Billowing luminous sea-mist veil rising high above the boulder face
     *  - Fast arcing sunlit water droplets fanning outward and upward from the impact crest
     */
    fun emitRockSurfPlume(
        x: Float,
        y: Float,
        z: Float,
        dirX: Float,
        dirZ: Float,
        mistCount: Int,
        dropletCount: Int,
        strength: Float
    ) {
        val rightX = -dirZ
        val rightZ = dirX
        for (i in 0 until mistCount) {
            val p = sprayParticles[sprayCursor]
            sprayCursor = (sprayCursor + 1) % MAX_SPRAY
            val fan = (nextRand() - 0.5f) * 1.45f
            p.x = x + rightX * (fan * 0.42f) + (nextRand() - 0.5f) * 0.35f
            p.y = y + nextRand() * 0.24f
            p.z = z + rightZ * (fan * 0.42f) + (nextRand() - 0.5f) * 0.35f
            p.vx = (dirX * (0.55f + nextRand() * 0.85f) + rightX * fan * 0.52f) * strength
            p.vy = (1.15f + nextRand() * 1.25f) * strength
            p.vz = (dirZ * (0.55f + nextRand() * 0.85f) + rightZ * fan * 0.52f) * strength
            p.maxLife = 0.58f + nextRand() * 0.56f
            p.life = p.maxLife
            p.size = (0.28f + nextRand() * 0.26f) * (0.85f + strength * 0.14f)
            p.isBubble = false
            p.isDroplet = false
        }
        for (i in 0 until dropletCount) {
            val d = sprayParticles[sprayCursor]
            sprayCursor = (sprayCursor + 1) % MAX_SPRAY
            val fan = (nextRand() - 0.5f) * 1.85f
            d.x = x + rightX * (fan * 0.35f) + (nextRand() - 0.5f) * 0.28f
            d.y = y + 0.08f + nextRand() * 0.22f
            d.z = z + rightZ * (fan * 0.35f) + (nextRand() - 0.5f) * 0.28f
            d.vx = (dirX * (0.80f + nextRand() * 1.05f) + rightX * fan * 0.68f) * strength
            d.vy = (1.55f + nextRand() * 1.45f) * strength
            d.vz = (dirZ * (0.80f + nextRand() * 1.05f) + rightZ * fan * 0.68f) * strength
            d.maxLife = 0.48f + nextRand() * 0.44f
            d.life = d.maxLife
            d.size = 0.14f + nextRand() * 0.12f
            d.isBubble = false
            d.isDroplet = true
        }
    }

    fun emitUnderwaterBubbles(x: Float, y: Float, z: Float, count: Int) {
        for (i in 0 until count) {
            val p = sprayParticles[sprayCursor]
            sprayCursor = (sprayCursor + 1) % MAX_SPRAY
            p.x = x + (nextRand() - 0.5f) * 0.85f
            p.y = (y - nextRand() * 0.75f).coerceAtMost(-0.18f)
            p.z = z + (nextRand() - 0.5f) * 0.85f
            p.vx = (nextRand() - 0.5f) * 0.35f
            p.vy = 0.28f + nextRand() * 0.50f
            p.vz = (nextRand() - 0.5f) * 0.35f
            p.maxLife = 1.4f + nextRand() * 1.8f
            p.life = p.maxLife
            p.size = 0.048f + nextRand() * 0.068f
            p.isBubble = true
            p.isDroplet = false
        }
    }

    private fun emitRoosterTail(
        x: Float,
        y: Float,
        z: Float,
        fwdX: Float,
        fwdZ: Float,
        boatVx: Float,
        boatVz: Float,
        count: Int,
        strength: Float,
        roosterScale: Float = 1.0f
    ) {
        val rightX = -fwdZ
        val rightZ = fwdX
        val isHydro = roosterScale > 2.0f
        for (i in 0 until count) {
            val p = sprayParticles[sprayCursor]
            sprayCursor = (sprayCursor + 1) % MAX_SPRAY
            val spread = (nextRand() - 0.5f) * (if (isHydro) 0.18f else 0.60f)
            val nozzleTaper = nextRand()
            p.x = x + rightX * spread * 0.22f - fwdX * nozzleTaper * 0.18f
            p.y = y + nextRand() * 0.05f
            p.z = z + rightZ * spread * 0.22f - fwdZ * nozzleTaper * 0.18f
            val aftThrow = if (isHydro) (1.60f + nextRand() * 1.75f) else (1.15f + nextRand() * 0.85f)
            val vertLift = if (isHydro) (1.30f + nextRand() * 2.05f) else (0.70f + nextRand() * 0.72f)
            p.vx = boatVx * 0.18f - fwdX * aftThrow * strength + rightX * spread * 0.40f
            p.vy = vertLift * strength
            p.vz = boatVz * 0.18f - fwdZ * aftThrow * strength + rightZ * spread * 0.40f
            p.maxLife = if (isHydro) (0.42f + nextRand() * 0.38f) else (0.28f + nextRand() * 0.22f)
            p.life = p.maxLife
            val isStreak = if (isHydro) (i % 4 != 0) else ((i and 1) == 1)
            p.isBubble = false
            p.isDroplet = isStreak
            p.size = if (isHydro) {
                if (isStreak) (0.068f + nextRand() * 0.068f) else (0.115f + nextRand() * 0.085f)
            } else {
                0.11f + nextRand() * 0.10f
            }
        }
    }

    /**
     * Multi-station Wagner/Savitsky V-hull spray jet engine.
     * Samples live 2D FFT wave heights at each of the 5 lofted hull stations on both port (+X local)
     * and starboard (-X local) sides using the exact 3D hull transform, computing local immersion depth,
     * normal entry speed, spray volume flux, outward throw velocity, and bow-shoulder slicing point.
     */
    private fun evaluateHullStationSpray(
        body: BuoyantBody,
        spec: VesselHullSpec,
        sinY: Float,
        cosY: Float,
        fwdSpeed: Float,
        weightScale: Float,
        safeDt: Float,
        simTime: Float,
        params: SimulationParams,
        surface: WaterSurfaceField
    ) {
        val sinP = sin(body.pitch)
        val cosP = cos(body.pitch)
        val sinR = sin(body.roll)
        val cosR = cos(body.roll)
        val windRad = Math.toRadians(params.windDirectionDeg.toDouble()).toFloat()
        val windDirX = cos(windRad)
        val windDirZ = sin(windRad)
        val weightSqrt = sqrt(weightScale)
        val massFactor = (0.70f + 0.30f * weightScale) * spec.sprayFluxScale

        val stations = spec.sprayStations
        val shouldEmitMist = params.sprayEnabled && !body.isGrounded && !body.isAirborne && body.sideSprayCooldown <= 0f
        val smoothRate = (safeDt * 12f).coerceAtMost(1f)
        var maxEmitFlux = 0f
        var sliceZAccum = 0f
        var sliceWeightAccum = 0f
        var sliceEnergyMax = 0f

        for (i in stations.indices) {
            val s = stations[i]
            val bottomHeight = (s.chineY - s.keelY).coerceAtLeast(0.12f)
            // Keel centerline world height at this longitudinal station
            BoatHullProfile.localToWorld(
                0f, s.keelY, s.z,
                body.x, body.y, body.z,
                sinY, cosY, sinP, cosP, sinR, cosR,
                scratchKeelWorld
            )
            val keelWorldY = scratchKeelWorld[1]

            // Evaluate both port (+1 -> local +X, sideIdx=0) and starboard (-1 -> local -X, sideIdx=1)
            for (sideIdx in 0..1) {
                val localSideSign = if (sideIdx == 0) 1f else -1f
                val slot = i * 2 + sideIdx
                val sheetSt = body.spraySheetStations[sideIdx][i]

                BoatHullProfile.localToWorld(
                    localSideSign * s.chineHalfW, s.chineY, s.z,
                    body.x, body.y, body.z,
                    sinY, cosY, sinP, cosP, sinR, cosR,
                    scratchChineWorld
                )
                val wSample = surface.sampleWater(scratchChineWorld[0], scratchChineWorld[2], simTime, params)
                val waveRiseVel = if (body.hasPrevStationWaves) {
                    ((wSample.height - body.prevStationWaveY[slot]) / safeDt).coerceIn(-4.5f, 6.5f)
                } else {
                    0f
                }
                body.prevStationWaveY[slot] = wSample.height

                // Outward world unit vector for this hull side: R_y(yaw) * (localSideSign, 0, 0)
                val outX = cosY * localSideSign
                val outZ = -sinY * localSideSign

                // Exact waterline intersection beam along the V-hull bottom (keelY -> chineY -> deckY)
                // so the curling spray sheet anchors directly AT the water surface right against the wet hull skin
                val chineWorldY = scratchChineWorld[1]
                val waterlineHalfW = if (wSample.height < chineWorldY) {
                    val vFrac = ((wSample.height - keelWorldY) / (chineWorldY - keelWorldY).coerceAtLeast(0.08f))
                        .coerceIn(0.22f, 1.0f)
                    s.chineHalfW * vFrac
                } else {
                    val flareFrac = ((wSample.height - chineWorldY) / (s.deckY - s.chineY).coerceAtLeast(0.12f))
                        .coerceIn(0f, 1f)
                    s.chineHalfW + (s.deckHalfW - s.chineHalfW) * flareFrac
                }
                BoatHullProfile.localToWorld(
                    localSideSign * (waterlineHalfW + 0.02f), s.chineY, s.z,
                    body.x, body.y, body.z,
                    sinY, cosY, sinP, cosP, sinR, cosR,
                    scratchOuterWorld
                )
                // Always lock sheet root strictly to the live wave surface at the wet hull intersection
                sheetSt.rootX = scratchOuterWorld[0]
                sheetSt.rootY = wSample.height + 0.015f
                sheetSt.rootZ = scratchOuterWorld[2]
                sheetSt.outX = outX
                sheetSt.outZ = outZ
                sheetSt.aftX = -sinY
                sheetSt.aftZ = -cosY

                // Exact local immersion depth of the V-bottom on this side beneath the live wave surface:
                // includes roll-coupled chine drop and Wagner stagnation pile-up, without subtracting dry upper chine height
                val rollDrop = -localSideSign * s.chineHalfW * sinR
                val sideBottomY = keelWorldY - rollDrop * 0.58f
                val wagnerPileUp = 0.04f + min(max(0f, fwdSpeed), 20f) * 0.0055f
                val bottomImmersion = max(0f, (wSample.height + wagnerPileUp) - sideBottomY)
                val chineOverwash = max(0f, wSample.height - chineWorldY) * 0.65f
                val wettedRatio = ((bottomImmersion + chineOverwash) / bottomHeight).coerceIn(0f, 1.95f)

                // Normal water-entry velocity V_n = forward parting + turn lateral slip + vertical wave slam
                val fwdEntry = max(0f, fwdSpeed) * (s.entrySin * 0.56f + 0.14f + body.planingFactor * 0.16f)
                val stationLatVel = (body.vx * outX + body.vz * outZ) + (body.vYaw * s.z * localSideSign)
                val latEntry = max(0f, stationLatVel) * 0.62f
                val stationVy = body.vy + body.vPitch * s.z + body.vRoll * (localSideSign * s.chineHalfW)
                val vertSlam = max(0f, waveRiseVel - stationVy) * 0.55f
                val vn = fwdEntry + latEntry + vertSlam

                // Track forward-most actively immersed hull shoulder for surface bow-slicing waves & foam
                if (wettedRatio > 0.06f && fwdSpeed > 1.2f && s.z >= 0.0f && !body.isGrounded) {
                    val forwardBias = 0.55f + (s.z / 2.0f).coerceIn(0f, 0.9f)
                    val sliceSignal = (fwdSpeed * 0.14f) * wettedRatio * forwardBias * (0.78f + 0.22f * weightScale)
                    if (sliceSignal > 0.06f) {
                        sliceZAccum += s.z * sliceSignal
                        sliceWeightAccum += sliceSignal
                        if (sliceSignal > sliceEnergyMax) sliceEnergyMax = sliceSignal
                    }
                }

                // Respect calm slow-drift stillness: require real forward headway (~4.8+ kt) or genuine wave slam
                val hasJetSeparation = fwdSpeed > 2.45f || vertSlam > 1.35f
                val flux = if (wettedRatio > 0.06f && hasJetSeparation && vn > 0.55f && !body.isGrounded && !body.isAirborne) {
                    vn * wettedRatio * (0.45f + s.chineHalfW) * massFactor
                } else {
                    0f
                }

                if (flux > 0.30f && params.sprayEnabled) {
                    if (flux > maxEmitFlux) maxEmitFlux = flux

                    val jetSpeed = (
                        0.76f * vn * (0.54f + 0.46f * s.cotDeadrise) *
                            (1f + 0.22f * s.flareTan) * (0.84f + 0.16f * weightSqrt)
                        ).coerceIn(1.15f, 9.6f)

                    val vyJet = (
                        (0.42f + s.flareTan * 0.65f) * (0.58f + vn * 0.24f) *
                            (0.76f + min(wettedRatio, 1.35f) * 0.24f) + max(0f, waveRiseVel) * 0.24f
                        ).coerceIn(0.55f, 2.85f)

                    // Ballistic flight arc determines horizontal reach, curl height, and hull-proportional aft sweep
                    val isHydro = spec.vesselType == VesselType.RACING_HYDROPLANE
                    val hullLen = spec.halfLength * 2f
                    val maxReach = (hullLen * 0.62f * spec.sprayReachScale).coerceIn(0.55f, 5.2f)
                    val maxAft = (hullLen * 0.72f * spec.sprayAftScale).coerceIn(0.42f, 5.8f)
                    val hydroSideTrim = if (isHydro) (1f - body.planingFactor * 0.42f) else 1f

                    val flightTime = (vyJet / 4.1f).coerceIn(0.15f, if (isHydro) 0.34f else 0.62f)
                    val targetReach = (jetSpeed * flightTime * 1.05f * spec.sprayReachScale * hydroSideTrim)
                        .coerceIn(0.24f, maxReach)
                    val targetHeight = ((vyJet * vyJet) / (2f * 6.0f) * (0.92f + s.flareTan * 0.36f) * spec.sprayHeightScale)
                        .coerceIn(0.08f, if (isHydro) 0.48f else 1.38f)
                    val targetAftSweep = (max(0f, fwdSpeed) * flightTime * 0.84f * spec.sprayAftScale)
                        .coerceIn(0.20f, maxAft)
                    val targetAlpha = (((flux - 0.25f) / 1.95f) * (if (isHydro) 0.62f else 1.0f))
                        .coerceIn(0.10f, if (isHydro) 0.64f else 1.0f)

                    sheetSt.reach += (targetReach - sheetSt.reach) * smoothRate
                    sheetSt.peakHeight += (targetHeight - sheetSt.peakHeight) * smoothRate
                    sheetSt.aftSweep += (targetAftSweep - sheetSt.aftSweep) * smoothRate
                    sheetSt.alpha += (targetAlpha - sheetSt.alpha) * smoothRate
                    sheetSt.jetSpeed += (jetSpeed - sheetSt.jetSpeed) * smoothRate

                    // Layer 1: Waterline root boil & sweeping V-wing splashdown surface foam flanking the wake
                    val windDrift = params.windSpeed * 0.036f * flightTime
                    val landX = sheetSt.rootX + outX * (sheetSt.reach * 1.06f) + sheetSt.aftX * (sheetSt.aftSweep * 1.04f) + windDirX * windDrift
                    val landZ = sheetSt.rootZ + outZ * (sheetSt.reach * 1.06f) + sheetSt.aftZ * (sheetSt.aftSweep * 1.04f) + windDirZ * windDrift
                    sheetSt.splashLandX = landX
                    sheetSt.splashLandZ = landZ
                    if (sheetSt.alpha > 0.14f && !body.isGrounded && !body.isAirborne) {
                        val rootBoil = (0.20f + sheetSt.alpha * 0.34f).coerceAtMost(0.60f)
                        surface.foamField.stampFoam(
                            sheetSt.rootX + outX * 0.14f,
                            sheetSt.rootZ + outZ * 0.14f,
                            rootBoil,
                            radiusMeters = if (isHydro) 0.28f else 0.44f
                        )
                        val splashFoam = (0.22f + sheetSt.alpha * 0.44f).coerceAtMost(if (isHydro) 0.46f else 0.74f)
                        val splashRadius = (0.42f + sheetSt.reach * 0.14f).coerceIn(0.36f, if (isHydro) 0.64f else 1.18f)
                        surface.foamField.stampFoam(landX, landZ, splashFoam, radiusMeters = splashRadius)
                        if (fwdSpeed > 6.5f && spec.sprayAftScale > 0.5f) {
                            // Mid-wing splashdown bridge keeps V-wing foam continuous at 25-45+ kt planing speeds
                            val midX = sheetSt.rootX + outX * (sheetSt.reach * 0.78f) + sheetSt.aftX * (sheetSt.aftSweep * 0.70f)
                            val midZ = sheetSt.rootZ + outZ * (sheetSt.reach * 0.78f) + sheetSt.aftZ * (sheetSt.aftSweep * 0.70f)
                            surface.foamField.stampFoam(midX, midZ, splashFoam * 0.72f, radiusMeters = splashRadius * 0.86f)
                        }
                    }

                    // Layer 4: Dual airborne emission off the breaking curl -> billowing V-wing mist + crisp sunlit droplets
                    val mistFluxThresh = if (isHydro) 0.72f else 0.42f
                    if (shouldEmitMist && flux > mistFluxThresh) {
                        val mistCount = when {
                            isHydro -> if (nextRand() < 0.36f) 1 else 0
                            flux > 2.8f -> 2
                            flux > 1.05f -> if (nextRand() < 0.78f) 2 else 1
                            else -> if (nextRand() < (flux / 1.05f)) 1 else 0
                        }
                        for (k in 0 until mistCount) {
                            val p = sprayParticles[sprayCursor]
                            sprayCursor = (sprayCursor + 1) % MAX_SPRAY
                            val uLip = 0.46f + nextRand() * 0.44f
                            val zJitter = (nextRand() - 0.5f) * (if (isHydro) 0.24f else 0.42f)
                            val lipOut = sheetSt.reach * (0.92f + uLip * 0.36f) * uLip
                            val lipAft = sheetSt.aftSweep * (uLip * uLip * 1.18f)
                            val lipArcY = sheetSt.peakHeight * (1.28f * sin(uLip * 2.55f) - 0.16f * uLip * uLip).coerceAtLeast(0.04f)

                            p.x = sheetSt.rootX + outX * lipOut + sheetSt.aftX * lipAft + sinY * zJitter
                            p.y = sheetSt.rootY + lipArcY
                            p.z = sheetSt.rootZ + outZ * lipOut + sheetSt.aftZ * lipAft + cosY * zJitter

                            val spreadScale = (if (isHydro) 0.42f else 0.68f) + nextRand() * 0.36f
                            val aftPeel = (0.45f + nextRand() * 0.65f) * (0.55f + min(fwdSpeed, 18f) * 0.05f)
                            p.vx = body.vx * (if (isHydro) 0.10f else 0.24f) + outX * (jetSpeed * 0.72f * spreadScale) - sinY * aftPeel
                            p.vy = vyJet * (0.48f + nextRand() * 0.34f)
                            p.vz = body.vz * (if (isHydro) 0.10f else 0.24f) + outZ * (jetSpeed * 0.72f * spreadScale) - cosY * aftPeel

                            p.maxLife = if (isHydro) {
                                (0.18f + nextRand() * 0.16f).coerceIn(0.18f, 0.36f)
                            } else {
                                (0.40f + jetSpeed * 0.046f + nextRand() * 0.22f).coerceIn(0.38f, 0.94f)
                            }
                            p.life = p.maxLife
                            p.size = if (isHydro) {
                                (0.12f + nextRand() * 0.08f).coerceIn(0.12f, 0.22f)
                            } else {
                                (0.20f + min(flux, 4.5f) * 0.052f + nextRand() * 0.09f).coerceIn(0.20f, 0.48f)
                            }
                            p.isBubble = false
                            p.isDroplet = false
                        }

                        // Crisp sunlit water droplet bursts shooting off the turbulent breaking crest
                        val dropletCount = when {
                            isHydro -> if (nextRand() < 0.30f) 1 else 0
                            flux > 2.4f -> 2
                            flux > 0.85f -> 1
                            else -> if (nextRand() < 0.55f) 1 else 0
                        }
                        for (k in 0 until dropletCount) {
                            val d = sprayParticles[sprayCursor]
                            sprayCursor = (sprayCursor + 1) % MAX_SPRAY
                            val uCrest = 0.32f + nextRand() * 0.50f
                            val zJitter = (nextRand() - 0.5f) * (if (isHydro) 0.20f else 0.34f)
                            val crestOut = sheetSt.reach * uCrest * (1.02f + nextRand() * 0.24f)
                            val crestAft = sheetSt.aftSweep * (uCrest * uCrest * 1.05f)
                            val crestY = sheetSt.peakHeight * (1.12f * sin(uCrest * 2.65f)).coerceAtLeast(0.05f)

                            d.x = sheetSt.rootX + outX * crestOut + sheetSt.aftX * crestAft + sinY * zJitter
                            d.y = sheetSt.rootY + crestY
                            d.z = sheetSt.rootZ + outZ * crestOut + sheetSt.aftZ * crestAft + cosY * zJitter

                            val speedBurst = (if (isHydro) 0.52f else 0.88f) + nextRand() * 0.36f
                            val aftBurst = (0.25f + nextRand() * 0.42f) * (0.45f + min(fwdSpeed, 18f) * 0.04f)
                            d.vx = body.vx * (if (isHydro) 0.14f else 0.32f) + outX * (jetSpeed * 0.94f * speedBurst) - sinY * aftBurst
                            d.vy = vyJet * (0.58f + nextRand() * 0.42f)
                            d.vz = body.vz * (if (isHydro) 0.14f else 0.32f) + outZ * (jetSpeed * 0.94f * speedBurst) - cosY * aftBurst

                            d.maxLife = if (isHydro) {
                                (0.14f + nextRand() * 0.12f).coerceIn(0.14f, 0.28f)
                            } else {
                                (0.28f + jetSpeed * 0.032f + nextRand() * 0.14f).coerceIn(0.26f, 0.64f)
                            }
                            d.life = d.maxLife
                            d.size = if (isHydro) {
                                (0.10f + nextRand() * 0.06f).coerceIn(0.10f, 0.18f)
                            } else {
                                (0.16f + min(flux, 4.5f) * 0.026f + nextRand() * 0.07f).coerceIn(0.16f, 0.32f)
                            }
                            d.isBubble = false
                            d.isDroplet = true
                        }
                    }
                } else {
                    // Smoothly retract sheet back to zero when dry, slow, or spray disabled
                    sheetSt.alpha += (0f - sheetSt.alpha) * smoothRate
                    sheetSt.reach += (0f - sheetSt.reach) * smoothRate
                    sheetSt.peakHeight += (0f - sheetSt.peakHeight) * smoothRate
                    sheetSt.aftSweep += (0f - sheetSt.aftSweep) * smoothRate
                    sheetSt.jetSpeed *= (1f - smoothRate)
                }
            }
        }

        body.hasPrevStationWaves = true
        if (sliceWeightAccum > 0.01f) {
            body.bowSliceZ = (sliceZAccum / sliceWeightAccum).coerceIn(0.20f, spec.stations.first().z * 0.90f)
            body.bowSliceIntensity = sliceEnergyMax.coerceIn(0f, 1.45f)
        } else {
            body.bowSliceIntensity = 0f
        }

        if (shouldEmitMist && maxEmitFlux > 0.42f) {
            body.sideSprayCooldown = (0.044f - min(maxEmitFlux, 4.5f) * 0.0045f).coerceIn(0.022f, 0.048f)
        }
    }

    /**
     * Emits wide twin port-and-starboard V-hull splashdown sheets along forward-to-midship stations
     * when the boat lands back onto the water after catching air off a steep wave crest.
     */
    private fun emitHullSplashdownSheets(
        body: BuoyantBody,
        sinY: Float,
        cosY: Float,
        waterY: Float,
        impactSpeed: Float,
        weightScale: Float
    ) {
        val sinP = sin(body.pitch)
        val cosP = cos(body.pitch)
        val sinR = sin(body.roll)
        val cosR = cos(body.roll)
        val weightSqrt = sqrt(weightScale)
        val impactNorm = ((impactSpeed - 1.5f) / 6.5f).coerceIn(0.30f, 1.45f)
        val perStationCount = (2 + (impactNorm * 2.2f).toInt()).coerceIn(2, 5)

        val landingStations = BoatHullProfile.specFor(body.vesselType).sprayStations.subList(0, 4) // forward flare -> mid-aft
        for (s in landingStations) {
            for (sideIdx in 0..1) {
                val localSideSign = if (sideIdx == 0) 1f else -1f
                val outX = cosY * localSideSign
                val outZ = -sinY * localSideSign
                val clearanceW = max(s.chineHalfW, s.deckHalfW) + 0.18f
                BoatHullProfile.localToWorld(
                    localSideSign * clearanceW, s.chineY + 0.06f, s.z,
                    body.x, body.y, body.z,
                    sinY, cosY, sinP, cosP, sinR, cosR,
                    scratchOuterWorld
                )
                val baseThrow = (2.4f + impactSpeed * 0.72f) * (0.58f + 0.42f * s.cotDeadrise) * (0.85f + 0.15f * weightSqrt)
                for (k in 0 until perStationCount) {
                    val p = sprayParticles[sprayCursor]
                    sprayCursor = (sprayCursor + 1) % MAX_SPRAY
                    val zOff = (nextRand() - 0.5f) * 0.55f
                    p.x = scratchOuterWorld[0] + sinY * zOff + outX * (nextRand() * 0.22f)
                    p.y = max(waterY, scratchOuterWorld[1]) + 0.14f + nextRand() * 0.10f
                    p.z = scratchOuterWorld[2] + cosY * zOff + outZ * (nextRand() * 0.22f)

                    val spread = 0.72f + nextRand() * 0.56f
                    p.vx = body.vx * 0.25f + outX * (baseThrow * spread)
                    p.vy = (1.65f + impactSpeed * 0.38f + nextRand() * 1.15f) * (0.85f + s.flareTan * 0.35f)
                    p.vz = body.vz * 0.25f + outZ * (baseThrow * spread)

                    p.maxLife = (0.48f + impactNorm * 0.24f + nextRand() * 0.22f).coerceIn(0.45f, 0.98f)
                    p.life = p.maxLife
                    p.size = (0.28f + impactNorm * 0.16f + nextRand() * 0.12f).coerceIn(0.28f, 0.56f)
                    p.isBubble = false
                    p.isDroplet = (k and 1) == 1
                }
            }
        }
    }

    private fun smoothstep01(edge0: Float, edge1: Float, x: Float): Float {
        val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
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
