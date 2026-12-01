package com.example.engine.gl

import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import com.example.engine.model.CameraViewMode
import com.example.engine.model.CloudType
import com.example.engine.model.EngineTelemetry
import com.example.engine.model.PropKind
import com.example.engine.model.QualityTier
import com.example.engine.model.SimulationMode
import com.example.engine.model.SimulationParams
import com.example.engine.model.SimulationPreset
import com.example.engine.model.VesselType
import com.example.engine.model.WaterColorMode
import com.example.engine.physics.AdaptiveFrameGovernor
import com.example.engine.physics.BoatControlInput
import com.example.engine.physics.BoatHullProfile
import com.example.engine.physics.BuoyancySolver
import com.example.engine.physics.CoastalSwashField
import com.example.engine.physics.FftOceanSpectrum
import com.example.engine.physics.PbfFluidSolver
import com.example.engine.physics.RockObstacle
import com.example.engine.physics.WaterSurfaceField
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.ConcurrentLinkedQueue
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

sealed interface EngineCommand {
    data class Orbit(val dxNorm: Float, val dyNorm: Float) : EngineCommand
    data class Zoom(val scale: Float) : EngineCommand
    data class Stir(val normX: Float, val normY: Float, val dxNorm: Float, val dyNorm: Float) : EngineCommand
    data class SpawnProp(val kind: PropKind) : EngineCommand
    data class SetCameraViewMode(val mode: CameraViewMode) : EngineCommand
    data object ClearProps : EngineCommand
    data object ResetScene : EngineCommand
    data object ResetCamera : EngineCommand
}

private data class PalmPlacement(val x: Float, val z: Float, val scale: Float, val yawDeg: Float, val phase: Float, val variant: Int = 0)
private data class GrassPlacement(val x: Float, val z: Float, val scaleXZ: Float, val scaleY: Float, val yawDeg: Float, val phase: Float, val tone: Float)
private data class RockPlacement(val x: Float, val z: Float, val sx: Float, val sy: Float, val sz: Float, val yawDeg: Float, val variant: Int = 0, val tone: Float = 0.5f)

/**
 * High-FPS Native-Resolution OpenGL ES 3.0 Water & Fluid Engine Renderer.
 * Direct native 24-bit framebuffer pipeline for Ocean & Coastal modes (full mobile Early-Z):
 * - Vivid sunlit azure sky with sculpted cumulus & wispy cirrus clouds
 * - Multi-Cascade 2D FFT Tessendorf ocean (64x64 swell + 64x64 chop + dual 256x256 mipmapped
 *   capillary normal maps), GGX sun glitter path & underwater Snell's Window
 * - Clipmap rings to the horizon, world-locked foam, dispersive wake, Jerlov color, SSR
 * - GPU butterfly IFFT for cascade height when RGBA16F is available, else the CPU grids
 * - Swaying coconut palms, smooth coastal granite boulders & detailed patrol cruiser
 * - Underwater volumetric god rays, waterline split meniscus & surfacing lens droplets
 * - Screen-Space Fluid Rendering (SSFR) with narrow-range bilateral smoothing for the 3D Particle Tank
 * - Adaptive 60 FPS Frame Governor
 */
class WaterEngineRenderer(
    private val onTelemetry: (EngineTelemetry) -> Unit
) : GLSurfaceView.Renderer {

    @Volatile
    private var latestParams: SimulationParams = SimulationParams.forPreset(SimulationPreset.TROPICAL_COVE)
    private var appliedMode: SimulationMode? = null
    private var appliedEffectiveQuality: QualityTier? = null
    private var appliedPreset: SimulationPreset? = null
    private var appliedCamView: CameraViewMode = CameraViewMode.ORBIT
    private var appliedVesselType: VesselType = VesselType.PATROL_CRUISER

    private val commands = ConcurrentLinkedQueue<EngineCommand>()

    private val camera = OrbitCamera()
    private val waterSurface = WaterSurfaceField()
    private val buoyancy = BuoyancySolver()
    private val pbfSolver = PbfFluidSolver()
    private val governor = AdaptiveFrameGovernor(QualityTier.HIGH)
    private val targets = GlRenderTargets()

    private var viewportWidth = 1
    private var viewportHeight = 1

    // Shader programs
    private var skyProg = 0
    private var seabedProg = 0
    private var foliageProg = 0
    private var waterProg = 0
    private var solidProg = 0
    private var pbfProg = 0
    private var particleProg = 0
    private var sprayBillboardProg = 0
    private var spraySheetProg = 0
    private var underwaterPostProg = 0
    private var sceneCopyProg = 0
    private var bloomExtractProg = 0
    private var bloomBlurProg = 0
    private var bloomCompositeProg = 0
    private var crepuscularProg = 0
    private var crepuscularAddProg = 0
    private var ssfrDepthProg = 0
    private var ssfrBlurProg = 0
    private var ssfrCompositeProg = 0
    private var shadowProg = 0
    private var shadowFoliageProg = 0

    // Meshes
    private var quadMesh: GlMesh? = null
    private var ssfrBillboardMesh: GlMesh? = null
    private var sprayQuadMesh: GlMesh? = null
    private var waterMesh: GlMesh? = null
    private var seabedMesh: GlMesh? = null
    private var cubeMesh: GlMesh? = null
    private var sphereMesh: GlMesh? = null
    private var cylinderMesh: GlMesh? = null
    private var buoyMesh: GlMesh? = null
    private var vesselMeshes: VesselMeshBundle? = null
    private var palmTrunkMeshes: Array<GlMesh?> = arrayOfNulls(3)
    private var palmFrondMeshes: Array<GlMesh?> = arrayOfNulls(3)
    private var duneGrassMesh: GlMesh? = null
    private var coastalStoneMeshes: Array<GlMesh?> = arrayOfNulls(2)
    private var coastalRockMesh: GlMesh? = null
    private var pierMeshes: ArchipelagoProps.PierMeshes? = null
    private var reefFishMesh: GlMesh? = null
    private val reefFishFlock = ArchipelagoProps.ReefFishFlock()
    private var tankWireMesh: GlMesh? = null

    // Multi-Cascade 2D FFT GPU textures (seamless GL_REPEAT + hardware mipmaps)
    private var fftDispTex0 = 0
    private var fftNormTex0 = 0
    private var fftNormTex1 = 0
    private var fftMicroTexA = 0
    private var fftMicroTexB = 0
    private var fftMacroDispTex = 0
    private var maxAnisotropy = 1f
    private val gpuFft = GpuButterflyFft()
    private var foamTex = 0
    private var wakeTex = 0
    private var coastalTex = 0
    private var swashTex = 0
    private var cloudVolTex = 0
    private var clipOuter = 80f
    private val clipSnap = 2.2f

    // Dynamic GPU streaming buffers
    private var pbfInstanceVbo = 0
    private lateinit var pbfInstanceBuffer: FloatBuffer

    private var sprayInstanceVbo = 0
    private val sprayInstanceData = FloatArray(BuoyancySolver.MAX_SPRAY * 8)
    private lateinit var sprayInstanceBuffer: FloatBuffer

    // Dual-layer waterline-anchored 3D curling hull spray sheets (2 layers x 2 sides x 11 bow-to-stern rows x 9 outward cols)
    private val sheetLayers = 2
    private val sheetRows = 11
    private val sheetCols = 9
    private val sheetVertFloats = 9 // xyz(3), u/v/alpha/jetSpeed(4), layerId/curlSlope(2)
    private var spraySheetVao = 0
    private var spraySheetVbo = 0
    private var spraySheetEbo = 0
    private var spraySheetIndexCount = 0
    private val spraySheetVertData = FloatArray(sheetLayers * 2 * sheetRows * sheetCols * sheetVertFloats)
    private lateinit var spraySheetVertBuffer: FloatBuffer

    private var weatherVao = 0
    private var weatherVbo = 0
    private val maxWeatherPts = 420
    private val weatherData = FloatArray(maxWeatherPts * 5)
    private lateinit var weatherBuffer: FloatBuffer

    // Rain state
    private val rainCount = 150
    private val rainPos = FloatArray(rainCount * 3)

    // Expanded ~115m crescent tropical island palms, dune grass tufts, headland boulders & scattered stones
    private val covePalms = listOf(
        // Front gentle beach berm & swaying shoreline fringe
        PalmPlacement(-22.5f, -16.8f, 0.98f, 28f, 0.3f, variant = 1),
        PalmPlacement(-16.2f, -18.2f, 1.06f, 72f, 1.1f, variant = 0),
        PalmPlacement(-10.4f, -17.6f, 0.92f, 140f, 2.2f, variant = 2),
        PalmPlacement(-4.2f, -18.5f, 1.14f, 195f, 0.8f, variant = 1),
        PalmPlacement(3.6f, -18.2f, 1.08f, 312f, 1.7f, variant = 0),
        PalmPlacement(9.8f, -17.4f, 0.94f, 54f, 2.9f, variant = 1),
        PalmPlacement(16.4f, -17.8f, 1.02f, 240f, 3.6f, variant = 0),
        PalmPlacement(23.0f, -16.2f, 0.88f, 118f, 4.4f, variant = 2),
        // Mid-island dune ridge & groves
        PalmPlacement(-27.0f, -23.5f, 1.16f, 46f, 1.5f, variant = 0),
        PalmPlacement(-18.5f, -25.0f, 1.22f, 165f, 3.1f, variant = 1),
        PalmPlacement(-9.2f, -26.5f, 1.12f, 285f, 4.2f, variant = 0),
        PalmPlacement(-1.5f, -25.8f, 1.25f, 92f, 0.5f, variant = 1),
        PalmPlacement(6.8f, -27.2f, 1.08f, 205f, 2.4f, variant = 0),
        PalmPlacement(15.2f, -25.4f, 1.18f, 340f, 5.0f, variant = 1),
        PalmPlacement(25.4f, -23.0f, 1.05f, 124f, 1.9f, variant = 2),
        // Sweeping left & right headland palm groves
        PalmPlacement(-35.5f, -16.8f, 1.04f, 55f, 0.9f, variant = 1),
        PalmPlacement(-40.2f, -20.5f, 0.96f, 188f, 2.6f, variant = 0),
        PalmPlacement(-33.0f, -22.2f, 0.86f, 274f, 4.8f, variant = 2),
        PalmPlacement(36.0f, -15.8f, 1.06f, 220f, 1.3f, variant = 1),
        PalmPlacement(41.0f, -19.6f, 0.95f, 305f, 3.4f, variant = 0),
        PalmPlacement(33.5f, -21.5f, 0.85f, 82f, 5.5f, variant = 2),
        // Upper highland palm crown
        PalmPlacement(-21.0f, -35.0f, 1.20f, 12f, 2.1f, variant = 0),
        PalmPlacement(-11.5f, -38.5f, 1.28f, 152f, 3.8f, variant = 1),
        PalmPlacement(-2.0f, -41.0f, 1.24f, 248f, 0.7f, variant = 0),
        PalmPlacement(8.5f, -39.0f, 1.22f, 326f, 4.6f, variant = 1),
        PalmPlacement(19.5f, -34.5f, 1.14f, 95f, 1.6f, variant = 0),
        PalmPlacement(0.8f, -32.0f, 0.96f, 178f, 5.2f, variant = 2),
        // Reshaped wide irregular West Islet palms along ridge & cove margins
        PalmPlacement(-55.8f, 14.2f, 1.02f, 34f, 1.4f, variant = 1),
        PalmPlacement(-61.2f, 11.4f, 0.94f, 118f, 2.3f, variant = 0),
        PalmPlacement(-51.4f, 16.8f, 0.90f, 185f, 3.5f, variant = 2),
        PalmPlacement(-48.6f, 22.8f, 0.86f, 265f, 4.1f, variant = 1),
        PalmPlacement(-58.8f, 15.8f, 0.84f, 312f, 0.7f, variant = 2),
        PalmPlacement(-53.5f, 13.0f, 0.98f, 76f, 5.1f, variant = 0),
        // Reshaped wide irregular East Islet palms along ridge & spur
        PalmPlacement(58.4f, 12.8f, 0.98f, 210f, 0.9f, variant = 1),
        PalmPlacement(64.8f, 9.6f, 0.92f, 76f, 3.3f, variant = 0),
        PalmPlacement(53.2f, 13.4f, 0.88f, 148f, 2.1f, variant = 2),
        PalmPlacement(50.0f, 11.8f, 0.82f, 294f, 4.4f, variant = 1),
        PalmPlacement(61.6f, 11.2f, 0.86f, 28f, 1.8f, variant = 2)
    )

    private val coveGrasses: List<GrassPlacement> by lazy {
        val list = ArrayList<GrassPlacement>(96)
        // Deterministic coastal sea-oat & dune grass clusters along upper beach berms and palm bases
        var seed = 0x5A17C0DE
        fun rnd(): Float {
            seed = seed xor (seed shl 13)
            seed = seed xor (seed ushr 17)
            seed = seed xor (seed shl 5)
            return ((seed ushr 8) and 0xFFFFFF) / 16777216f
        }
        // Cluster around palms on upper sand
        for (p in covePalms) {
            val tufts = 2 + (rnd() * 2f).toInt()
            for (k in 0 until tufts) {
                val ang = rnd() * 6.283f
                val rad = 0.65f + rnd() * 2.1f
                val gx = p.x + cos(ang) * rad
                val gz = p.z + sin(ang) * rad
                val gy = waterSurface.getSeabedHeight(gx, gz, SimulationMode.COASTAL_SHORE)
                if (gy > 0.92f) {
                    list.add(
                        GrassPlacement(
                            x = gx,
                            z = gz,
                            scaleXZ = 0.82f + rnd() * 0.62f,
                            scaleY = 0.78f + rnd() * 0.58f,
                            yawDeg = rnd() * 360f,
                            phase = rnd() * 6.28f,
                            tone = rnd()
                        )
                    )
                }
            }
        }
        // Additional natural dune grass patches across the wide crescent ridges
        for (i in 0 until 75) {
            val gx = (rnd() - 0.5f) * 86f
            val gz = -13.5f - rnd() * 30f
            val gy = waterSurface.getSeabedHeight(gx, gz, SimulationMode.COASTAL_SHORE)
            if (gy > 1.05f) {
                list.add(
                    GrassPlacement(
                        x = gx,
                        z = gz,
                        scaleXZ = 0.75f + rnd() * 0.70f,
                        scaleY = 0.72f + rnd() * 0.65f,
                        yawDeg = rnd() * 360f,
                        phase = rnd() * 6.28f,
                        tone = rnd()
                    )
                )
            }
        }
        // Natural dune grass tufts across the reshaped wide West & East offshore islet ridges
        for (i in 0 until 32) {
            val isWest = i < 16
            val gx = if (isWest) (-68f + rnd() * 24f) else (46f + rnd() * 24f)
            val gz = if (isWest) (7f + rnd() * 19f) else (3f + rnd() * 17f)
            val gy = waterSurface.getSeabedHeight(gx, gz, SimulationMode.COASTAL_SHORE)
            if (gy > 0.95f) {
                list.add(
                    GrassPlacement(
                        x = gx,
                        z = gz,
                        scaleXZ = 0.72f + rnd() * 0.62f,
                        scaleY = 0.70f + rnd() * 0.58f,
                        yawDeg = rnd() * 360f,
                        phase = rnd() * 6.28f,
                        tone = rnd()
                    )
                )
            }
        }
        list
    }

    // Large headland basalt boulders + active surf-zone rocks around headlands and reshaped islets
    // (All kept clear of the central bay cruising & beaching lane |x| < 22m)
    private val coveRocks = listOf(
        // Headland coastal boulders
        RockPlacement(-33.5f, -7.2f, 2.20f, 1.35f, 1.85f, 18f),
        RockPlacement(-38.8f, -9.4f, 2.65f, 1.60f, 2.15f, 74f),
        RockPlacement(-43.5f, -12.6f, 2.10f, 1.28f, 1.75f, 132f),
        RockPlacement(34.2f, -6.8f, 2.25f, 1.38f, 1.90f, 142f),
        RockPlacement(39.6f, -8.8f, 2.70f, 1.65f, 2.20f, 210f),
        RockPlacement(44.2f, -12.2f, 2.05f, 1.24f, 1.70f, 265f),
        RockPlacement(-22.5f, -12.8f, 1.45f, 0.88f, 1.25f, 45f),
        RockPlacement(23.5f, -12.2f, 1.55f, 0.94f, 1.30f, 300f),
        // Active surf-zone boulders off West & East main headlands (seated right in wave-wash depth)
        RockPlacement(-27.8f, -5.6f, 1.85f, 1.25f, 1.65f, 35f),
        RockPlacement(-32.8f, -4.4f, 2.25f, 1.48f, 1.95f, 112f),
        RockPlacement(28.2f, -5.4f, 1.90f, 1.28f, 1.70f, 224f),
        RockPlacement(33.2f, -4.2f, 2.30f, 1.50f, 2.00f, 308f),
        // Reshaped wide West Islet coastal ledges & seaward surf-zone rocks
        RockPlacement(-47.2f, 23.8f, 2.45f, 1.55f, 2.05f, 42f),
        RockPlacement(-63.4f, 10.6f, 2.55f, 1.58f, 2.15f, 195f),
        RockPlacement(-43.2f, 17.8f, 2.05f, 1.38f, 1.80f, 88f),
        RockPlacement(-45.8f, 26.8f, 2.15f, 1.45f, 1.85f, 156f),
        RockPlacement(-64.2f, 19.2f, 2.20f, 1.42f, 1.90f, 250f),
        // Reshaped wide East Islet coastal ledges & seaward surf-zone rocks
        RockPlacement(49.2f, 12.2f, 2.25f, 1.45f, 1.90f, 115f),
        RockPlacement(66.2f, 9.4f, 2.40f, 1.52f, 2.05f, 280f),
        RockPlacement(45.4f, 14.6f, 2.00f, 1.35f, 1.78f, 64f),
        RockPlacement(52.4f, 20.6f, 2.20f, 1.44f, 1.88f, 174f),
        RockPlacement(68.2f, 15.6f, 2.10f, 1.38f, 1.82f, 322f)
    )

    // Small-to-medium natural coastal cobbles and shore rocks scattered along the beach & island slopes
    private val coveSmallRocks: List<RockPlacement> by lazy {
        val list = ArrayList<RockPlacement>(72)
        var seed = 0x3B9ACA07
        fun rnd(): Float {
            seed = seed xor (seed shl 13)
            seed = seed xor (seed ushr 17)
            seed = seed xor (seed shl 5)
            return ((seed ushr 8) and 0xFFFFFF) / 16777216f
        }
        // Scatter small & medium stones around headland toes and gentle beach margins
        for (i in 0 until 64) {
            val side = if (i % 3 == 0) 0 else if (i % 2 == 0) 1 else -1
            val rx = when (side) {
                0 -> (rnd() - 0.5f) * 44f
                -1 -> -18f - rnd() * 28f
                else -> 18f + rnd() * 28f
            }
            val rz = if (side == 0) (-12.2f - rnd() * 22f) else (-6.5f - rnd() * 22f)
            val gy = waterSurface.getSeabedHeight(rx, rz, SimulationMode.COASTAL_SHORE)
            if (gy in -0.55f..4.6f) {
                val isMed = rnd() > 0.64f
                val baseS = if (isMed) (0.48f + rnd() * 0.44f) else (0.18f + rnd() * 0.28f)
                list.add(
                    RockPlacement(
                        x = rx,
                        z = rz,
                        sx = baseS * (0.88f + rnd() * 0.35f),
                        sy = baseS * (0.52f + rnd() * 0.32f),
                        sz = baseS * (0.85f + rnd() * 0.35f),
                        yawDeg = rnd() * 360f,
                        variant = if (rnd() > 0.45f) 0 else 1,
                        tone = rnd()
                    )
                )
            }
        }
        // Scatter coastal cobbles along the reshaped West & East offshore islet shorelines
        for (i in 0 until 28) {
            val isWest = i < 14
            val rx = if (isWest) (-69f + rnd() * 27f) else (45f + rnd() * 26f)
            val rz = if (isWest) (6f + rnd() * 22f) else (2f + rnd() * 20f)
            val gy = waterSurface.getSeabedHeight(rx, rz, SimulationMode.COASTAL_SHORE)
            if (gy in -0.45f..3.8f) {
                val baseS = 0.24f + rnd() * 0.42f
                list.add(
                    RockPlacement(
                        x = rx,
                        z = rz,
                        sx = baseS * (0.88f + rnd() * 0.35f),
                        sy = baseS * (0.52f + rnd() * 0.32f),
                        sz = baseS * (0.85f + rnd() * 0.35f),
                        yawDeg = rnd() * 360f,
                        variant = if (rnd() > 0.45f) 0 else 1,
                        tone = rnd()
                    )
                )
            }
        }
        list
    }

    private val coveRockObstacles: List<RockObstacle> = coveRocks.map {
        RockObstacle(it.x, it.z, maxOf(it.sx, it.sz) * 0.74f)
    } + ArchipelagoProps.pierCollisionObstacles()
    private val rockPrevWaveY = FloatArray(coveRocks.size)
    private val rockHasPrevWave = BooleanArray(coveRocks.size)
    private val rockSplashCooldown = FloatArray(coveRocks.size)

    // Real-time manual boat helm inputs streamed lock-free from Compose thumbstick
    @Volatile
    private var boatThrottle = 0f
    @Volatile
    private var boatSteer = 0f
    private var wasFollowBoat = false

    // Reusable matrices
    private val modelMatrix = FloatArray(16)
    private val tempMatrix = FloatArray(16)
    private val invProjMatrix = FloatArray(16)
    private val invViewMatrix = FloatArray(16)
    private val sunClipVec = FloatArray(4)
    private val lightViewMatrix = FloatArray(16)
    private val lightProjMatrix = FloatArray(16)
    private val lightViewProjMatrix = FloatArray(16)
    private val lightCenterVec = FloatArray(4)
    private var hasActiveSunShadow = false
    private var swashFrameCounter = 0
    private var swashDtAccum = 0f

    // Cached GL uniform locations per program to eliminate per-frame JNI string lookups
    private val uniformCache = HashMap<Int, HashMap<String, Int>>()

    private fun uLoc(program: Int, name: String): Int {
        val map = uniformCache.getOrPut(program) { HashMap(32) }
        return map.getOrPut(name) { GLES30.glGetUniformLocation(program, name) }
    }

    // Simulation clock & telemetry
    private var simTime = 0f
    private var simTick = 0L
    private var lastFrameNanos = 0L
    private var fpsAccumFrames = 0
    private var fpsAccumTime = 0f
    private var smoothedFps = 60
    private var telemetryTimer = 0f
    private var randSeed = 0x71E4F20B

    private fun nextRand(): Float {
        var x = randSeed
        x = x xor (x shl 13)
        x = x xor (x ushr 17)
        x = x xor (x shl 5)
        randSeed = x
        return ((x ushr 8) and 0xFFFFFF) / 16777216f
    }

    fun updateParams(params: SimulationParams) {
        latestParams = params
    }

    fun setBoatControl(throttle: Float, steer: Float) {
        boatThrottle = throttle.coerceIn(-1f, 1f)
        boatSteer = steer.coerceIn(-1f, 1f)
    }

    fun setSkyFlightControl(forward: Float, strafe: Float, vertical: Float, boost: Boolean) {
        camera.setSkyFlightInput(forward, strafe, vertical, boost)
    }

    fun enqueue(cmd: EngineCommand) {
        commands.add(cmd)
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        uniformCache.clear()
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glDepthFunc(GLES30.GL_LEQUAL)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)
        GLES30.glClearColor(0.02f, 0.07f, 0.11f, 1.0f)

        skyProg = ShaderLibrary.compileProgram(ShaderLibrary.SKY_VERT, ShaderLibrary.SKY_FRAG, "Sky")
        seabedProg = ShaderLibrary.compileProgram(ShaderLibrary.SEABED_VERT, ShaderLibrary.SEABED_FRAG, "Seabed")
        foliageProg = ShaderLibrary.compileProgram(ShaderLibrary.FOLIAGE_VERT, ShaderLibrary.FOLIAGE_FRAG, "Foliage")
        waterProg = ShaderLibrary.compileProgram(ShaderLibrary.WATER_VERT, ShaderLibrary.WATER_FRAG, "Water")
        solidProg = ShaderLibrary.compileProgram(ShaderLibrary.SOLID_VERT, ShaderLibrary.SOLID_FRAG, "Solid")
        pbfProg = ShaderLibrary.compileProgram(ShaderLibrary.PBF_VERT, ShaderLibrary.PBF_FRAG, "Pbf")
        particleProg = ShaderLibrary.compileProgram(ShaderLibrary.PARTICLE_VERT, ShaderLibrary.PARTICLE_FRAG, "Particle")
        sprayBillboardProg = ShaderLibrary.compileProgram(ShaderLibrary.SPRAY_BILLBOARD_VERT, ShaderLibrary.SPRAY_BILLBOARD_FRAG, "SprayBillboard")
        spraySheetProg = ShaderLibrary.compileProgram(ShaderLibrary.SPRAY_SHEET_VERT, ShaderLibrary.SPRAY_SHEET_FRAG, "SpraySheet")

        underwaterPostProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.UNDERWATER_POST_FRAG, "UnderwaterPost")
        sceneCopyProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.SCENE_COPY_FRAG, "SceneCopy")
        bloomExtractProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.BLOOM_EXTRACT_FRAG, "BloomExtract")
        bloomBlurProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.BLOOM_BLUR_FRAG, "BloomBlur")
        bloomCompositeProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.BLOOM_COMPOSITE_FRAG, "BloomComposite")
        crepuscularProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.CREPUSCULAR_RAYS_FRAG, "CrepuscularRays")
        crepuscularAddProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.CREPUSCULAR_ADD_FRAG, "CrepuscularAdd")
        ssfrDepthProg = ShaderLibrary.compileProgram(FluidPostShaders.SSFR_DEPTH_VERT, FluidPostShaders.SSFR_DEPTH_FRAG, "SsfrDepth")
        ssfrBlurProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.SSFR_BLUR_FRAG, "SsfrBlur")
        ssfrCompositeProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.SSFR_COMPOSITE_FRAG, "SsfrComposite")
        shadowProg = ShaderLibrary.compileProgram(ShaderLibrary.SHADOW_VERT, ShaderLibrary.SHADOW_FRAG, "SunShadow")
        shadowFoliageProg = ShaderLibrary.compileProgram(ShaderLibrary.SHADOW_FOLIAGE_VERT, ShaderLibrary.SHADOW_FRAG, "SunShadowFoliage")

        quadMesh = MeshBuilder.createFullscreenQuad()
        ssfrBillboardMesh = MeshBuilder.createFullscreenQuad()
        sprayQuadMesh = MeshBuilder.createFullscreenQuad()
        cubeMesh = MeshBuilder.createUnitCube()
        sphereMesh = MeshBuilder.createSphere(stacks = 9, slices = 12)
        cylinderMesh = MeshBuilder.createCylinder(segments = 12)
        buoyMesh = MeshBuilder.createBuoyMesh()
        vesselMeshes = VesselMeshFactory.createAll()
        for (v in 0..2) {
            palmTrunkMeshes[v] = MeshBuilder.createPalmTrunkMesh(v)
            palmFrondMeshes[v] = MeshBuilder.createPalmFrondsMesh(v)
        }
        duneGrassMesh = MeshBuilder.createDuneGrassMesh()
        coastalStoneMeshes[0] = MeshBuilder.createCoastalStoneMesh(0)
        coastalStoneMeshes[1] = MeshBuilder.createCoastalStoneMesh(1)
        coastalRockMesh = MeshBuilder.createCoastalRockMesh()
        pierMeshes = ArchipelagoProps.createTimberPierMeshes()
        reefFishMesh = ArchipelagoProps.createReefFishMesh()
        tankWireMesh = MeshBuilder.createTankWireframe()

        initInstancedPbfVbo()
        initInstancedSprayVbo()
        initSpraySheetMesh()
        initWeatherBuffer()
        initRainDrops()
        initFftTextures()
        initWorldFieldTextures()
        cloudVolTex = VolumetricSkyAssets.create3dCloudNoiseTexture()

        val initial = latestParams
        governor.reset(initial.qualityTier)
        rebuildTerrainAndWaterMeshes(governor.effectiveTier, initial.mode)
        waterSurface.ensureCoastalBaked()
        waterSurface.stepFftSpectrum(simTime, initial, 0.016f)
        waterSurface.stepCoastalSwash(0.016f, simTime, initial)
        reefFishFlock.update(simTime, waterSurface)
        uploadFftTextures(forceMicro = true)
        uploadCoastalSwashTextures(forceBaked = true)
        buoyancy.resetForMode(initial.mode, initial.boatAutopilot, initial.vesselType)
        pbfSolver.reset(initial.activePreset, governor.effectiveTier.pbfParticleCount)
        camera.applyViewMode(initial.cameraViewMode, initial.mode, immediate = true)

        appliedMode = initial.mode
        appliedEffectiveQuality = governor.effectiveTier
        appliedPreset = initial.activePreset
        appliedCamView = initial.cameraViewMode
        appliedVesselType = initial.vesselType
        lastFrameNanos = System.nanoTime()
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewportWidth = width.coerceAtLeast(1)
        viewportHeight = height.coerceAtLeast(1)
        GLES30.glViewport(0, 0, viewportWidth, viewportHeight)
        camera.setViewport(viewportWidth, viewportHeight)
        val tier = governor.effectiveTier
        targets.ensureSceneTarget(viewportWidth, viewportHeight, governor.fboScale)
        targets.ensureReflectionTarget(viewportWidth, viewportHeight, tier.reflScale, tier.reflMaxDim)
        targets.ensureShadowTarget(tier.shadowMapSize)
        targets.ensureBloomTargets(viewportWidth, viewportHeight)
        targets.ensureSsfrTargets(viewportWidth, viewportHeight, governor.fboScale)
    }

    override fun onDrawFrame(gl: GL10?) {
        val now = System.nanoTime()
        val rawDt = if (lastFrameNanos == 0L) 0.016f else ((now - lastFrameNanos) * 1e-9f)
        lastFrameNanos = now
        val dt = rawDt.coerceIn(0.001f, 0.033f)

        val params = latestParams
        val tierChangedByGovernor = governor.recordFrame(rawDt, params.autoQualityEnabled, params.qualityTier)
        if (tierChangedByGovernor) {
            val tier = governor.effectiveTier
            targets.ensureSceneTarget(viewportWidth, viewportHeight, governor.fboScale)
            targets.ensureReflectionTarget(viewportWidth, viewportHeight, tier.reflScale, tier.reflMaxDim)
            targets.ensureShadowTarget(tier.shadowMapSize)
            targets.ensureSsfrTargets(viewportWidth, viewportHeight, governor.fboScale)
        }

        handleModeOrQualityChanges(params)
        processCommands(params)

        // Advance simulation physics & live JONSWAP 2D FFT spectral cascades + temporal foam
        val scaledDt = if (params.paused) 0f else dt * params.timeScale
        if (!params.paused) {
            simTime += scaledDt
            simTick++
        }
        if (params.mode == SimulationMode.PARTICLE_TANK) {
            if (!params.paused) {
                pbfSolver.step(scaledDt, params)
            }
            camera.update(dt, simTime, params, waterSurface)
        } else {
            waterSurface.stepFftSpectrum(simTime, params, scaledDt)
            uploadFftTextures(forceMicro = false)
            // CPU FFT heights are freshly uploaded in fftDispTex0/fftNormTex1 for buoyancy & slopes;
            // skip duplicate 14-pass GPU butterfly FBO switches each frame to save ~4ms on mobile GPUs.
            if (!params.paused) {
                val helmInput = BoatControlInput(throttle = boatThrottle, steer = boatSteer)
                val obstacles = if (params.mode == SimulationMode.COASTAL_SHORE) coveRockObstacles else emptyList()
                // Deterministic fixed-cadence substeps (<= 1/60s) for stable buoyancy & spray kinematics
                val subSteps = (scaledDt / (1f / 60f)).toInt().coerceIn(1, 4)
                val stepDt = scaledDt / subSteps
                var stepTime = simTime - scaledDt
                for (s in 0 until subSteps) {
                    stepTime += stepDt
                    buoyancy.step(stepDt, stepTime, params, waterSurface, helmInput, obstacles)
                    waterSurface.stepWakeDrift(stepDt, params)
                    stepCoastalRockSplashes(stepDt, params)
                    stepRain(stepDt, params)
                }
                waterSurface.syncRippleUniforms()
                waterSurface.syncWakeUniforms()
                if (params.mode == SimulationMode.COASTAL_SHORE) {
                    swashDtAccum += scaledDt
                    swashFrameCounter++
                    val stride = governor.effectiveTier.swashStepStride.coerceAtLeast(1)
                    if (swashFrameCounter >= stride) {
                        waterSurface.stepCoastalSwash(swashDtAccum.coerceAtMost(0.06f), simTime, params)
                        swashDtAccum = 0f
                        swashFrameCounter = 0
                    }
                    reefFishFlock.update(simTime, waterSurface)
                }
            }
            if (params.mode == SimulationMode.COASTAL_SHORE) {
                uploadCoastalSwashTextures(forceBaked = false)
            }
            // Optional Follow Boat camera pivot tracking while preserving user orbit & zoom
            val followBoat = params.followBoatCamera && params.mode != SimulationMode.PARTICLE_TANK
            if (followBoat) {
                buoyancy.primaryBoat()?.let { boat ->
                    val spec = BoatHullProfile.specFor(boat.vesselType)
                    camera.setFollowTarget(boat.x, boat.y + spec.cameraFollowPivotY, boat.z)
                }
            } else if (wasFollowBoat) {
                camera.restoreDefaultPivot(params.mode)
            }
            wasFollowBoat = followBoat

            // Finalize current-frame camera BEFORE recentering & stamping wakes so wakes lock 1:1 to rendered boat transoms.
            // Anchor the 128m physical wake & foam fields on the active vessel so zoomed-out cameras (74-150m on the 41.5m Freighter) never clip the ship's wake patch.
            val anchorBoat = buoyancy.primaryBoat()
            camera.update(dt, simTime, params, waterSurface, primaryBoat = anchorBoat)
            val fieldAnchorX = anchorBoat?.x ?: camera.camPos[0]
            val fieldAnchorZ = anchorBoat?.z ?: camera.camPos[2]
            waterSurface.recenterWorldFields(fieldAnchorX, fieldAnchorZ)
            if (!params.paused) {
                for (body in buoyancy.bodies) {
                    if (body.kind == PropKind.BOAT && !body.isAirborne) {
                        waterSurface.stampWake(
                            body.x,
                            body.z,
                            body.vx,
                            body.vz,
                            body.yaw,
                            scaledDt,
                            params.boatWeightScale,
                            bowSliceZ = body.bowSliceZ,
                            bowSliceIntensity = body.bowSliceIntensity,
                            vesselType = body.vesselType,
                            planingFactor = body.planingFactor,
                            yawRate = body.vYaw
                        )
                    }
                }
            }
            waterSurface.stepSurfaceFields(scaledDt, fieldAnchorX, fieldAnchorZ, params)
            uploadWorldFieldTextures()
        }

        val sunDir = computeSunDir(params.sunElevationDeg, params.sunAzimuthDeg)
        val stormFactor = computeStormFactor(params)

        if (params.mode == SimulationMode.PARTICLE_TANK) {
            hasActiveSunShadow = false
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
            GLES30.glViewport(0, 0, viewportWidth, viewportHeight)
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
            drawSky(sunDir, stormFactor, params, camera.invViewProjMatrix, camera.camPos)
            drawParticleTankScene(sunDir, stormFactor, params)
        } else {
            // Pass 0: Real-Time Directional Sun Shadow Map (Palms, Island Cliffs, Pier, Rocks & Vessels)
            drawSunShadowPass(sunDir, params)

            val useRefractionPass = targets.sceneReady && sceneCopyProg != 0 && !camera.isUnderwater
            val usePlanarRefl = targets.reflReady && !camera.isUnderwater
            val usePostProcess = governor.effectiveTier != QualityTier.LOW &&
                targets.mainReady && targets.bloomReady &&
                bloomExtractProg != 0 && bloomBlurProg != 0 && bloomCompositeProg != 0

            // Pass 1: Mirrored Planar Reflection FBO (Sky, Clouds, Cliffs, Swaying Palms, Pier, Rocks & Vessels)
            if (usePlanarRefl) {
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.reflFbo)
                GLES30.glViewport(0, 0, targets.reflWidth, targets.reflHeight)
                GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
                drawBackgroundScene(
                    sunDir, stormFactor, params,
                    viewProj = camera.reflViewProjMatrix,
                    invViewProj = camera.reflInvViewProjMatrix,
                    camPos = camera.reflCamPos,
                    clipMode = 1,
                    cameraUnderwater = false
                )
            }

            // Pass 2: Full-Res Scene Refraction + 24-Bit Depth FBO
            if (useRefractionPass) {
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.sceneFbo)
                GLES30.glViewport(0, 0, targets.sceneWidth, targets.sceneHeight)
                GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
                drawBackgroundScene(
                    sunDir, stormFactor, params,
                    viewProj = camera.viewProjMatrix,
                    invViewProj = camera.invViewProjMatrix,
                    camPos = camera.camPos,
                    clipMode = 0,
                    cameraUnderwater = false
                )
            }

            // Pass 3: Main Composite Target (targets.mainFbo when HDR Post active, else Default FBO 0)
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, if (usePostProcess) targets.mainFbo else 0)
            GLES30.glViewport(0, 0, viewportWidth, viewportHeight)
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)

            if (useRefractionPass) {
                drawSceneCopyPass()
                drawWaterSurface(sunDir, stormFactor, params, hasSceneRefraction = true, hasPlanarRefl = usePlanarRefl)
            } else {
                drawBackgroundScene(
                    sunDir, stormFactor, params,
                    viewProj = camera.viewProjMatrix,
                    invViewProj = camera.invViewProjMatrix,
                    camPos = camera.camPos,
                    clipMode = 0,
                    cameraUnderwater = camera.isUnderwater
                )
                drawWaterSurface(sunDir, stormFactor, params, hasSceneRefraction = false, hasPlanarRefl = false)
            }

            // Waterline-anchored curling 3D hull spray sheets, silky mist plumes, 3D rising bubbles, transparent cabin glass & rain
            drawHullSpraySheets(sunDir, stormFactor, params)
            drawVolumetricSprayAndBubbles(sunDir, stormFactor, params, hasDepth = useRefractionPass)
            drawBoatGlass(sunDir, stormFactor, params)
            drawRainStreaks(sunDir, params)
            if (params.cameraViewMode != CameraViewMode.SKY_FLY &&
                (camera.isUnderwater || params.cameraViewMode == CameraViewMode.WATERLINE_SPLIT || camera.lensWetness > 0.01f)
            ) {
                drawUnderwaterPost(sunDir, stormFactor, params)
            }

            // Pass 4A: Quarter-Res Screen-Space Crepuscular God Rays through cloud gaps & terrain/palms
            if (usePostProcess && !camera.isUnderwater && params.atmosphereHaze > 0.04f &&
                crepuscularProg != 0 && crepuscularAddProg != 0 && sunDir[1] > -0.09f
            ) {
                drawCrepuscularRaysPass(sunDir, stormFactor, params, hasDepth = useRefractionPass)
            }

            // Pass 4B: Quarter-Res Separable HDR Sun-Glitter Bloom -> Default FBO 0
            if (usePostProcess) {
                drawBloomPass(sunDir, stormFactor)
            }
        }

        updateTelemetry(rawDt, params)
    }

    private fun drawBackgroundScene(
        sunDir: FloatArray,
        stormFactor: Float,
        params: SimulationParams,
        viewProj: FloatArray,
        invViewProj: FloatArray,
        camPos: FloatArray,
        clipMode: Int,
        cameraUnderwater: Boolean
    ) {
        drawSky(sunDir, stormFactor, params, invViewProj, camPos)
        // Skip seabed in planar reflection pass during Open Ocean mode (entire seabed is -14.5m below clip plane)
        if (clipMode == 0 || params.mode == SimulationMode.COASTAL_SHORE) {
            drawSeabed(sunDir, stormFactor, params, viewProj, camPos, clipMode, cameraUnderwater)
        }
        if (params.mode == SimulationMode.COASTAL_SHORE) {
            drawTropicalCoveScenery(sunDir, stormFactor, params, viewProj, camPos, clipMode, cameraUnderwater)
        }
        drawBuoyantProps(sunDir, stormFactor, params, viewProj, camPos, clipMode, cameraUnderwater)
    }

    private fun handleModeOrQualityChanges(params: SimulationParams) {
        val effectiveTier = governor.effectiveTier
        val modeChanged = appliedMode != params.mode
        val qualityChanged = appliedEffectiveQuality != effectiveTier
        val presetChanged = appliedPreset != params.activePreset
        val camViewChanged = appliedCamView != params.cameraViewMode
        val vesselChanged = appliedVesselType != params.vesselType

        if (modeChanged || qualityChanged) {
            if (params.mode != SimulationMode.PARTICLE_TANK) {
                rebuildTerrainAndWaterMeshes(effectiveTier, params.mode)
            }
        }
        if (modeChanged) {
            camera.applyViewMode(params.cameraViewMode, params.mode, immediate = false)
            waterSurface.clearRipples()
            if (params.mode == SimulationMode.PARTICLE_TANK) {
                pbfSolver.reset(params.activePreset, effectiveTier.pbfParticleCount)
            } else {
                buoyancy.resetForMode(params.mode, params.boatAutopilot, params.vesselType)
                if (params.vesselType != VesselType.PATROL_CRUISER) {
                    camera.frameForVessel(BoatHullProfile.specFor(params.vesselType).cameraFollowDistance)
                }
            }
        } else if (presetChanged) {
            if (params.mode == SimulationMode.PARTICLE_TANK) {
                pbfSolver.reset(params.activePreset, effectiveTier.pbfParticleCount)
            } else {
                waterSurface.clearRipples()
                buoyancy.resetForMode(params.mode, params.boatAutopilot, params.vesselType)
            }
        } else if (qualityChanged && params.mode == SimulationMode.PARTICLE_TANK) {
            pbfSolver.reset(params.activePreset, effectiveTier.pbfParticleCount)
        } else if (vesselChanged && params.mode != SimulationMode.PARTICLE_TANK) {
            buoyancy.setPrimaryBoatVessel(params.vesselType, params, waterSurface)
            val newSpec = BoatHullProfile.specFor(params.vesselType)
            camera.frameForVessel(newSpec.cameraFollowDistance)
            camera.resetFpvLook(newSpec.captainHelm.defaultLookPitchDeg)
        }

        if (!modeChanged && camViewChanged) {
            if (params.cameraViewMode == CameraViewMode.CAPTAIN_FPV) {
                camera.resetFpvLook(BoatHullProfile.specFor(params.vesselType).captainHelm.defaultLookPitchDeg)
            }
            camera.applyViewMode(params.cameraViewMode, params.mode, immediate = false)
        }

        appliedMode = params.mode
        appliedEffectiveQuality = effectiveTier
        appliedPreset = params.activePreset
        appliedCamView = params.cameraViewMode
        appliedVesselType = params.vesselType
    }

    private fun processCommands(params: SimulationParams) {
        while (true) {
            val cmd = commands.poll() ?: break
            when (cmd) {
                is EngineCommand.Orbit -> camera.orbitBy(cmd.dxNorm, cmd.dyNorm, params.mode)
                is EngineCommand.Zoom -> camera.zoomBy(cmd.scale, params.mode)
                is EngineCommand.ResetCamera -> camera.applyViewMode(params.cameraViewMode, params.mode, immediate = false)
                is EngineCommand.SetCameraViewMode -> camera.applyViewMode(cmd.mode, params.mode, immediate = false)
                is EngineCommand.ClearProps -> buoyancy.clearAll()
                is EngineCommand.ResetScene -> {
                    waterSurface.clearRipples()
                    if (params.mode == SimulationMode.PARTICLE_TANK) {
                        pbfSolver.reset(params.activePreset, governor.effectiveTier.pbfParticleCount)
                    } else {
                        buoyancy.resetForMode(params.mode, params.boatAutopilot, params.vesselType)
                    }
                    camera.applyViewMode(params.cameraViewMode, params.mode, immediate = false)
                    if (params.mode != SimulationMode.PARTICLE_TANK) {
                        camera.frameForVessel(BoatHullProfile.specFor(params.vesselType).cameraFollowDistance)
                    }
                }
                is EngineCommand.SpawnProp -> {
                    if (params.mode != SimulationMode.PARTICLE_TANK) {
                        var sx = 0f
                        var sz = if (params.mode == SimulationMode.COASTAL_SHORE) 5.5f else 0f
                        if (params.mode == SimulationMode.COASTAL_SHORE) {
                            for (attempt in 0 until 12) {
                                val candX = (nextRand() - 0.5f) * 14.0f
                                val candZ = 4.2f + (nextRand() - 0.5f) * 9.5f
                                val sb = waterSurface.getSeabedHeight(candX, candZ, SimulationMode.COASTAL_SHORE)
                                val clearOfRocks = coveRockObstacles.none {
                                    hypot(candX - it.x, candZ - it.z) < it.radius + 1.8f
                                }
                                if (sb <= -0.85f && clearOfRocks) {
                                    sx = candX
                                    sz = candZ
                                    break
                                }
                            }
                        } else {
                            sx = (nextRand() - 0.5f) * 10.5f
                            sz = (nextRand() - 0.5f) * 8.5f
                        }
                        buoyancy.spawnBody(cmd.kind, sx, sz, dropHeight = 4.6f, vesselType = params.vesselType)
                    } else {
                        pbfSolver.floatBallPos[0] = (nextRand() - 0.5f) * 2.5f
                        pbfSolver.floatBallPos[1] = 3.7f
                        pbfSolver.floatBallPos[2] = (nextRand() - 0.5f) * 1.6f
                        pbfSolver.floatBallVel[1] = -1.2f
                    }
                }
                is EngineCommand.Stir -> {
                    if (params.mode == SimulationMode.PARTICLE_TANK) {
                        val hit = camera.raycastToPlaneY(cmd.normX, cmd.normY, 1.35f)
                        if (hit != null) {
                            pbfSolver.applyStirForce(
                                hit[0], hit[1], hit[2],
                                dirX = cmd.dxNorm * 32f,
                                dirZ = cmd.dyNorm * 32f
                            )
                        }
                    } else {
                        val hit = camera.raycastToPlaneY(cmd.normX, cmd.normY, 0f)
                        if (hit != null) {
                            waterSurface.injectRipple(hit[0], hit[2], simTime, amplitude = 0.16f)
                            if (params.sprayEnabled) {
                                buoyancy.emitSplashBurst(hit[0], 0.14f, hit[2], count = 4, strength = 1.25f)
                            }
                        }
                    }
                }
            }
        }
    }

    private fun initInstancedPbfVbo() {
        pbfInstanceBuffer = ByteBuffer.allocateDirect(pbfSolver.capacity * 4 * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()

        val vbos = IntArray(1)
        GLES30.glGenBuffers(1, vbos, 0)
        pbfInstanceVbo = vbos[0]

        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, pbfInstanceVbo)
        GLES30.glBufferData(
            GLES30.GL_ARRAY_BUFFER,
            pbfSolver.capacity * 4 * 4,
            null,
            GLES30.GL_STREAM_DRAW
        )

        // Attach shared instance VBO to BOTH sphere mesh (inspect mode) and SSFR billboard quad (liquid mode)
        sphereMesh?.let { sphere ->
            GLES30.glBindVertexArray(sphere.vao)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, pbfInstanceVbo)
            GLES30.glEnableVertexAttribArray(2)
            GLES30.glVertexAttribPointer(2, 4, GLES30.GL_FLOAT, false, 16, 0)
            GLES30.glVertexAttribDivisor(2, 1)
        }
        ssfrBillboardMesh?.let { bill ->
            GLES30.glBindVertexArray(bill.vao)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, pbfInstanceVbo)
            GLES30.glEnableVertexAttribArray(2)
            GLES30.glVertexAttribPointer(2, 4, GLES30.GL_FLOAT, false, 16, 0)
            GLES30.glVertexAttribDivisor(2, 1)
        }
        GLES30.glBindVertexArray(0)
    }

    private fun initInstancedSprayVbo() {
        sprayInstanceBuffer = ByteBuffer.allocateDirect(BuoyancySolver.MAX_SPRAY * 8 * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()

        val vbos = IntArray(1)
        GLES30.glGenBuffers(1, vbos, 0)
        sprayInstanceVbo = vbos[0]

        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, sprayInstanceVbo)
        GLES30.glBufferData(
            GLES30.GL_ARRAY_BUFFER,
            BuoyancySolver.MAX_SPRAY * 8 * 4,
            null,
            GLES30.GL_STREAM_DRAW
        )

        sprayQuadMesh?.let { quad ->
            GLES30.glBindVertexArray(quad.vao)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, sprayInstanceVbo)
            // loc 1: vec4(worldX, worldY, worldZ, radius)
            GLES30.glEnableVertexAttribArray(1)
            GLES30.glVertexAttribPointer(1, 4, GLES30.GL_FLOAT, false, 32, 0)
            GLES30.glVertexAttribDivisor(1, 1)
            // loc 2: vec4(velX, velY, velZ, signedAlpha)
            GLES30.glEnableVertexAttribArray(2)
            GLES30.glVertexAttribPointer(2, 4, GLES30.GL_FLOAT, false, 32, 16)
            GLES30.glVertexAttribDivisor(2, 1)
        }
        GLES30.glBindVertexArray(0)
    }

    private fun initSpraySheetMesh() {
        val vertsPerRibbon = sheetRows * sheetCols
        val ribbonCount = sheetLayers * 2
        val totalVerts = ribbonCount * vertsPerRibbon
        val strideBytes = sheetVertFloats * 4
        spraySheetVertBuffer = ByteBuffer.allocateDirect(totalVerts * strideBytes)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()

        val quadsPerRibbon = (sheetRows - 1) * (sheetCols - 1)
        spraySheetIndexCount = ribbonCount * quadsPerRibbon * 6
        val indices = ShortArray(spraySheetIndexCount)
        var ptr = 0
        for (ribbon in 0 until ribbonCount) {
            val baseVert = ribbon * vertsPerRibbon
            for (r in 0 until sheetRows - 1) {
                for (c in 0 until sheetCols - 1) {
                    val v00 = (baseVert + r * sheetCols + c).toShort()
                    val v10 = (baseVert + (r + 1) * sheetCols + c).toShort()
                    val v01 = (baseVert + r * sheetCols + (c + 1)).toShort()
                    val v11 = (baseVert + (r + 1) * sheetCols + (c + 1)).toShort()
                    indices[ptr++] = v00
                    indices[ptr++] = v10
                    indices[ptr++] = v11
                    indices[ptr++] = v00
                    indices[ptr++] = v11
                    indices[ptr++] = v01
                }
            }
        }
        val idxBuf = ByteBuffer.allocateDirect(indices.size * 2)
            .order(ByteOrder.nativeOrder())
            .asShortBuffer()
            .put(indices)
        idxBuf.position(0)

        val vaos = IntArray(1)
        val bufs = IntArray(2)
        GLES30.glGenVertexArrays(1, vaos, 0)
        GLES30.glGenBuffers(2, bufs, 0)
        spraySheetVao = vaos[0]
        spraySheetVbo = bufs[0]
        spraySheetEbo = bufs[1]

        GLES30.glBindVertexArray(spraySheetVao)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, spraySheetVbo)
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, totalVerts * strideBytes, null, GLES30.GL_STREAM_DRAW)
        GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, spraySheetEbo)
        GLES30.glBufferData(GLES30.GL_ELEMENT_ARRAY_BUFFER, indices.size * 2, idxBuf, GLES30.GL_STATIC_DRAW)

        // loc 0: vec3 aPos (world xyz)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, strideBytes, 0)
        // loc 1: vec4 aSheetData (u, v, alpha, jetSpeed)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 4, GLES30.GL_FLOAT, false, strideBytes, 12)
        // loc 2: vec2 aLayerSlope (layerId, curlSlope)
        GLES30.glEnableVertexAttribArray(2)
        GLES30.glVertexAttribPointer(2, 2, GLES30.GL_FLOAT, false, strideBytes, 28)
        GLES30.glBindVertexArray(0)
    }

    private fun initWeatherBuffer() {
        weatherBuffer = ByteBuffer.allocateDirect(maxWeatherPts * 5 * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        val vaos = IntArray(1)
        val vbos = IntArray(1)
        GLES30.glGenVertexArrays(1, vaos, 0)
        GLES30.glGenBuffers(1, vbos, 0)
        weatherVao = vaos[0]
        weatherVbo = vbos[0]

        GLES30.glBindVertexArray(weatherVao)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, weatherVbo)
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, maxWeatherPts * 5 * 4, null, GLES30.GL_STREAM_DRAW)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 4, GLES30.GL_FLOAT, false, 20, 0)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 1, GLES30.GL_FLOAT, false, 20, 16)
        GLES30.glBindVertexArray(0)
    }

    private fun initRainDrops() {
        for (i in 0 until rainCount) {
            rainPos[i * 3] = (nextRand() - 0.5f) * 30f
            rainPos[i * 3 + 1] = nextRand() * 14f
            rainPos[i * 3 + 2] = (nextRand() - 0.5f) * 30f
        }
    }

    private fun initFftTextures() {
        val ext = GLES30.glGetString(GLES30.GL_EXTENSIONS) ?: ""
        if (ext.contains("GL_EXT_texture_filter_anisotropic")) {
            val maxAnisoBuf = FloatArray(1)
            GLES30.glGetFloatv(0x84FF /* GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT */, maxAnisoBuf, 0)
            maxAnisotropy = maxAnisoBuf[0].coerceIn(1f, 8f)
        } else {
            maxAnisotropy = 1f
        }

        val texIds = IntArray(6)
        GLES30.glGenTextures(6, texIds, 0)
        fftDispTex0 = texIds[0]
        fftNormTex0 = texIds[1]
        fftNormTex1 = texIds[2]
        fftMicroTexA = texIds[3]
        fftMicroTexB = texIds[4]
        fftMacroDispTex = texIds[5]

        configureFftTexture(fftDispTex0, FftOceanSpectrum.N, useMipmaps = false)
        configureFftTexture(fftNormTex0, FftOceanSpectrum.N, useMipmaps = true)
        configureFftTexture(fftNormTex1, FftOceanSpectrum.N, useMipmaps = true)
        configureFftTexture(fftMicroTexA, FftOceanSpectrum.MICRO_N, useMipmaps = true)
        configureFftTexture(fftMicroTexB, FftOceanSpectrum.MICRO_N, useMipmaps = true)
        configureFftTexture(fftMacroDispTex, FftOceanSpectrum.N, useMipmaps = false)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, 0)
    }

    private fun initWorldFieldTextures() {
        if (foamTex != 0 || wakeTex != 0 || coastalTex != 0 || swashTex != 0) {
            GLES30.glDeleteTextures(4, intArrayOf(foamTex, wakeTex, coastalTex, swashTex), 0)
            foamTex = 0
            wakeTex = 0
            coastalTex = 0
            swashTex = 0
        }
        val ids = IntArray(4)
        GLES30.glGenTextures(4, ids, 0)
        foamTex = ids[0]
        wakeTex = ids[1]
        coastalTex = ids[2]
        swashTex = ids[3]
        allocFieldTexture(foamTex, waterSurface.foamField.resolution)
        allocFieldTexture(wakeTex, waterSurface.wakeField.resolution)
        allocFieldTexture(coastalTex, CoastalSwashField.BAKE_N)
        allocFieldTexture(swashTex, CoastalSwashField.SWASH_N)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, 0)
        gpuFft.init()
    }

    private fun uploadCoastalSwashTextures(forceBaked: Boolean) {
        val coastal = waterSurface.coastalSwash
        if (coastalTex != 0 && (forceBaked || coastal.bakedDirty) && coastal.bakedReady) {
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, coastalTex)
            GLES30.glTexSubImage2D(
                GLES30.GL_TEXTURE_2D, 0, 0, 0,
                CoastalSwashField.BAKE_N, CoastalSwashField.BAKE_N,
                GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, coastal.bakedCoastalBuffer
            )
            coastal.markBakedUploaded()
        }
        if (swashTex != 0 && (forceBaked || coastal.swashDirty)) {
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, swashTex)
            GLES30.glTexSubImage2D(
                GLES30.GL_TEXTURE_2D, 0, 0, 0,
                CoastalSwashField.SWASH_N, CoastalSwashField.SWASH_N,
                GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, coastal.dynamicSwashBuffer
            )
            coastal.markSwashUploaded()
        }
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, 0)
    }

    private fun allocFieldTexture(texId: Int, size: Int) {
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexImage2D(
            GLES30.GL_TEXTURE_2D,
            0,
            GLES30.GL_RGBA8,
            size,
            size,
            0,
            GLES30.GL_RGBA,
            GLES30.GL_UNSIGNED_BYTE,
            null
        )
    }

    private fun uploadWorldFieldTextures() {
        val foam = waterSurface.foamField
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, foamTex)
        GLES30.glTexSubImage2D(
            GLES30.GL_TEXTURE_2D, 0, 0, 0,
            foam.resolution, foam.resolution,
            GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, foam.upload
        )
        val wake = waterSurface.wakeField
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, wakeTex)
        GLES30.glTexSubImage2D(
            GLES30.GL_TEXTURE_2D, 0, 0, 0,
            wake.resolution, wake.resolution,
            GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, wake.upload
        )
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, 0)
    }

    private fun configureFftTexture(texId: Int, size: Int, useMipmaps: Boolean) {
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texId)
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_2D,
            GLES30.GL_TEXTURE_MIN_FILTER,
            if (useMipmaps) GLES30.GL_LINEAR_MIPMAP_LINEAR else GLES30.GL_LINEAR
        )
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_REPEAT)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_REPEAT)
        if (useMipmaps && maxAnisotropy > 1.1f) {
            GLES30.glTexParameterf(
                GLES30.GL_TEXTURE_2D,
                0x84FE /* GL_TEXTURE_MAX_ANISOTROPY_EXT */,
                maxAnisotropy
            )
        }
        GLES30.glTexImage2D(
            GLES30.GL_TEXTURE_2D,
            0,
            GLES30.GL_RGBA8,
            size,
            size,
            0,
            GLES30.GL_RGBA,
            GLES30.GL_UNSIGNED_BYTE,
            null
        )
    }

    private fun uploadFftTextures(forceMicro: Boolean) {
        val fft = waterSurface.fftSpectrum
        val n = FftOceanSpectrum.N

        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftDispTex0)
        GLES30.glTexSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, n, n, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, fft.dispTex0Buffer)

        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex0)
        GLES30.glTexSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, n, n, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, fft.normTex0Buffer)
        GLES30.glGenerateMipmap(GLES30.GL_TEXTURE_2D)

        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex1)
        GLES30.glTexSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, n, n, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, fft.normTex1Buffer)
        GLES30.glGenerateMipmap(GLES30.GL_TEXTURE_2D)

        if (fftMacroDispTex != 0) {
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftMacroDispTex)
            GLES30.glTexSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, n, n, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, fft.dispTexMacroBuffer)
        }

        if (forceMicro || fft.microTexturesDirty) {
            val mn = FftOceanSpectrum.MICRO_N
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftMicroTexA)
            GLES30.glTexSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, mn, mn, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, fft.microTexABuffer)
            GLES30.glGenerateMipmap(GLES30.GL_TEXTURE_2D)

            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftMicroTexB)
            GLES30.glTexSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, mn, mn, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, fft.microTexBBuffer)
            GLES30.glGenerateMipmap(GLES30.GL_TEXTURE_2D)
            fft.markMicroTexturesUploaded()
        }
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, 0)
    }

    private fun stepRain(dt: Float, params: SimulationParams) {
        if (!params.rainEnabled) return
        val windRad = Math.toRadians(params.windDirectionDeg.toDouble()).toFloat()
        val wx = cos(windRad) * params.windSpeed * 0.22f
        val wz = sin(windRad) * params.windSpeed * 0.22f
        val camX = camera.camPos[0]
        val camZ = camera.camPos[2]
        val halfBox = 14f

        for (i in 0 until rainCount) {
            val base = i * 3
            rainPos[base] += wx * dt
            rainPos[base + 1] -= (15.5f + params.rainIntensity * 7.0f) * dt
            rainPos[base + 2] += wz * dt
            val outOfBox = kotlin.math.abs(rainPos[base] - camX) > halfBox ||
                kotlin.math.abs(rainPos[base + 2] - camZ) > halfBox
            if (rainPos[base + 1] < 0f || outOfBox) {
                rainPos[base] = camX + (nextRand() - 0.5f) * (halfBox * 2f)
                rainPos[base + 1] = 8f + nextRand() * 8f
                rainPos[base + 2] = camZ + (nextRand() - 0.5f) * (halfBox * 2f)
            }
        }
        // Raindrop surface ripples are evaluated by the procedural capillary rain field in WATER_FRAG
        // rather than injecting oversized macro splash rings into uRipples[24].
    }

    /**
     * Triggers energetic backlit two-layer surf plumes (billowing mist veils + sparkling droplet arcs +
     * underwater bubbles + persistent rock-base whitewater foam collars) whenever swells hit active
     * surf-zone boulders around the headlands and offshore islets. Stays quiet in flat calm.
     */
    private fun stepCoastalRockSplashes(dt: Float, params: SimulationParams) {
        if (params.mode != SimulationMode.COASTAL_SHORE || !params.sprayEnabled || dt <= 0.0001f) return
        val seaEnergy = params.waveHeight * 0.72f + params.windSpeed * 0.036f
        if (params.waveHeight < 0.22f || seaEnergy < 0.30f) return

        val windRad = Math.toRadians(params.windDirectionDeg.toDouble()).toFloat()
        val windX = cos(windRad)
        val windZ = sin(windRad)

        for (i in coveRocks.indices) {
            rockSplashCooldown[i] = (rockSplashCooldown[i] - dt).coerceAtLeast(0f)
            val r = coveRocks[i]
            val sbCenter = waterSurface.getSeabedHeight(r.x, r.z, SimulationMode.COASTAL_SHORE)
            // Skip dry inland boulders and overly deep submerged reefs
            if (sbCenter > 0.45f || sbCenter < -2.6f) continue

            // Analytical local seaward normal (-grad seabed) works accurately on main headlands AND offshore islets
            val gradX = waterSurface.getSeabedHeight(r.x + 0.6f, r.z, SimulationMode.COASTAL_SHORE) -
                waterSurface.getSeabedHeight(r.x - 0.6f, r.z, SimulationMode.COASTAL_SHORE)
            val gradZ = waterSurface.getSeabedHeight(r.x, r.z + 0.6f, SimulationMode.COASTAL_SHORE) -
                waterSurface.getSeabedHeight(r.x, r.z - 0.6f, SimulationMode.COASTAL_SHORE)
            val gLen = hypot(gradX, gradZ)
            val seaX: Float
            val seaZ: Float
            if (gLen > 0.005f) {
                seaX = -gradX / gLen
                seaZ = -gradZ / gLen
            } else {
                seaX = -windX
                seaZ = -windZ
            }

            val faceX = r.x + seaX * (r.sx * 0.55f)
            val faceZ = r.z + seaZ * (r.sz * 0.55f)
            val wave = waterSurface.sampleWater(faceX, faceZ, simTime, params)
            if (!rockHasPrevWave[i]) {
                rockPrevWaveY[i] = wave.height
                rockHasPrevWave[i] = true
                continue
            }
            val prevY = rockPrevWaveY[i]
            rockPrevWaveY[i] = wave.height
            if (wave.waterDepth < 0.08f) continue

            val riseRate = (wave.height - prevY) / dt
            val crestSurge = maxOf(wave.height - 0.04f, 0f)
            val windwardHit = (seaX * (-windX) + seaZ * (-windZ)).coerceIn(-1f, 1f)
            val exposure = (0.48f + 0.52f * ((windwardHit + 1f) * 0.5f)).coerceIn(0.48f, 1.0f)

            val impactScore = (maxOf(riseRate, 0f) * 0.85f + crestSurge * 1.65f + seaEnergy * 0.28f) * exposure
            if (rockSplashCooldown[i] <= 0f && (riseRate > 0.24f || crestSurge > 0.16f) && impactScore > 0.34f) {
                val excess = (impactScore - 0.30f).coerceIn(0.15f, 2.0f)
                val mistCount = (5 + (excess * 4.5f).toInt()).coerceIn(5, 13)
                val dropletCount = (7 + (excess * 6.0f).toInt()).coerceIn(7, 17)
                val burstStrength = (1.35f + excess * 0.90f).coerceIn(1.35f, 3.15f)
                // Splash erupts upward and slightly back over the rock crown + wind shear
                val sprayDirX = (-seaX * 0.52f + windX * 0.48f)
                val sprayDirZ = (-seaZ * 0.52f + windZ * 0.48f)
                buoyancy.emitRockSurfPlume(
                    x = faceX,
                    y = wave.height + 0.12f,
                    z = faceZ,
                    dirX = sprayDirX,
                    dirZ = sprayDirZ,
                    mistCount = mistCount,
                    dropletCount = dropletCount,
                    strength = burstStrength
                )
                buoyancy.emitUnderwaterBubbles(
                    x = faceX + seaX * 0.25f,
                    y = wave.height - 0.26f,
                    z = faceZ + seaZ * 0.25f,
                    count = 4
                )
                // Persistent frothy whitewater collar stamped into world foam field around rock base
                waterSurface.foamField.stampFoam(
                    worldX = faceX,
                    worldZ = faceZ,
                    amount = (0.58f + excess * 0.24f).coerceIn(0.58f, 0.96f),
                    radiusMeters = (maxOf(r.sx, r.sz) * 0.95f).coerceIn(1.4f, 3.2f)
                )
                waterSurface.injectRipple(faceX, faceZ, simTime, amplitude = (0.09f + excess * 0.04f).coerceAtMost(0.16f))
                rockSplashCooldown[i] = (0.55f + nextRand() * 0.72f) / (0.65f + seaEnergy * 0.55f)
            }
        }
    }

    private fun rebuildTerrainAndWaterMeshes(quality: QualityTier, mode: SimulationMode) {
        waterMesh?.destroy()
        seabedMesh?.destroy()
        val rings = when (quality) {
            QualityTier.LOW -> 5
            QualityTier.MEDIUM -> 5
            QualityTier.HIGH -> 6
        }
        val clip = MeshBuilder.createClipmapWater(rings)
        waterMesh = clip.first
        clipOuter = clip.second
        seabedMesh = MeshBuilder.createSeabedGrid(quality.gridResolution, mode, waterSurface)
    }

    private fun computeSunDir(elevDeg: Float, azimDeg: Float): FloatArray {
        val e = Math.toRadians(elevDeg.toDouble()).toFloat()
        val a = Math.toRadians(azimDeg.toDouble()).toFloat()
        return floatArrayOf(cos(e) * sin(a), sin(e), cos(e) * cos(a))
    }

    private fun computeStormFactor(params: SimulationParams): Float {
        val windStorm = ((params.windSpeed - 13f) / 14f).coerceIn(0f, 1f)
        val rainBoost = if (params.rainEnabled) 0.42f * params.rainIntensity else 0f
        return (windStorm * 0.72f + rainBoost).coerceIn(0f, 1f)
    }

    private fun bindSunShadowUniforms(program: Int, shadowTexUnit: Int) {
        GLES30.glUniform1i(uLoc(program, "uHasShadowMap"), if (hasActiveSunShadow) 1 else 0)
        if (!hasActiveSunShadow) return
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + shadowTexUnit)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.shadowDepthTex)
        GLES30.glUniform1i(uLoc(program, "uShadowMap"), shadowTexUnit)
        GLES30.glUniformMatrix4fv(uLoc(program, "uLightViewProj"), 1, false, lightViewProjMatrix, 0)
        GLES30.glUniform1f(uLoc(program, "uShadowTexelSize"), 1f / targets.shadowSize.coerceAtLeast(256))
        GLES30.glUniform1i(uLoc(program, "uShadowPcfTaps"), governor.effectiveTier.shadowPcfTaps)
    }

    /**
     * Pass 0: Real-time directional sun shadow depth map covering the tropical island cliffs,
     * wind-swaying coconut palms, weathered timber pier, headland boulders, and buoyant vessels.
     * Uses texel-snapped orthographic light-space framing to prevent shadow-edge swimming.
     */
    private fun drawSunShadowPass(sunDir: FloatArray, params: SimulationParams) {
        if (!targets.shadowReady || shadowProg == 0 || sunDir[1] <= 0.06f) {
            hasActiveSunShadow = false
            return
        }

        // Clamp shadow ray elevation gently near sunset so depth precision remains crisp
        val clampedY = sunDir[1].coerceAtLeast(0.24f)
        val dirLen = sqrt(sunDir[0] * sunDir[0] + clampedY * clampedY + sunDir[2] * sunDir[2]).coerceAtLeast(1e-4f)
        val sx = sunDir[0] / dirLen
        val sy = clampedY / dirLen
        val sz = sunDir[2] / dirLen

        val anchorBoat = buoyancy.primaryBoat()
        val isSkyFly = params.cameraViewMode == CameraViewMode.SKY_FLY
        // Tight camera-forward frustum maximizes shadow texel density (~3.7–7.4 cm/texel) across all tiers
        val halfExtent = if (isSkyFly) {
            (38f + (camera.camPos[1] - 12f).coerceIn(0f, 36f) * 0.55f).coerceIn(38f, 58f)
        } else {
            38f
        }
        val cullRadius = halfExtent + 16f
        val centerX: Float
        val centerZ: Float
        if (isSkyFly) {
            val lookY = camera.skyLookForward[1]
            val tGround = if (lookY < -0.10f) (-camera.camPos[1] / lookY).coerceIn(8f, 56f) else 22f
            centerX = (camera.camPos[0] + camera.skyLookForward[0] * tGround).coerceIn(-68f, 68f)
            centerZ = (camera.camPos[2] + camera.skyLookForward[2] * tGround).coerceIn(-64f, 44f)
        } else if (params.mode == SimulationMode.COASTAL_SHORE) {
            centerX = if (anchorBoat != null) (anchorBoat.x * 0.50f) else 0f
            centerZ = if (anchorBoat != null) (-8.5f + (anchorBoat.z + 4f) * 0.38f) else -8.5f
        } else {
            centerX = anchorBoat?.x ?: camera.camPos[0]
            centerZ = anchorBoat?.z ?: camera.camPos[2]
        }

        // Light view matrix anchored at origin with texel-snapped orthographic bounds
        val upX = if (kotlin.math.abs(sy) > 0.96f) 0f else 0f
        val upY = if (kotlin.math.abs(sy) > 0.96f) 0f else 1f
        val upZ = if (kotlin.math.abs(sy) > 0.96f) 1f else 0f
        Matrix.setLookAtM(lightViewMatrix, 0, sx * 90f, sy * 90f, sz * 90f, 0f, 0f, 0f, upX, upY, upZ)

        lightCenterVec[0] = centerX
        lightCenterVec[1] = 0f
        lightCenterVec[2] = centerZ
        lightCenterVec[3] = 1f
        Matrix.multiplyMV(lightCenterVec, 0, lightViewMatrix, 0, lightCenterVec, 0)

        val texelWorld = (halfExtent * 2f) / targets.shadowSize.coerceAtLeast(256)
        val snapX = floor(lightCenterVec[0] / texelWorld) * texelWorld
        val snapY = floor(lightCenterVec[1] / texelWorld) * texelWorld
        Matrix.orthoM(
            lightProjMatrix, 0,
            snapX - halfExtent, snapX + halfExtent,
            snapY - halfExtent, snapY + halfExtent,
            10f, 220f
        )
        Matrix.multiplyMM(lightViewProjMatrix, 0, lightProjMatrix, 0, lightViewMatrix, 0)

        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.shadowFbo)
        GLES30.glViewport(0, 0, targets.shadowSize, targets.shadowSize)
        GLES30.glColorMask(false, false, false, false)
        GLES30.glDisable(GLES30.GL_BLEND)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glDepthMask(true)
        GLES30.glEnable(GLES30.GL_POLYGON_OFFSET_FILL)
        GLES30.glPolygonOffset(1.4f, 2.5f)
        GLES30.glClear(GLES30.GL_DEPTH_BUFFER_BIT)

        // 1. Static & rigid shadow casters (Island seabed/cliffs, pier, headland rocks, boats & buoys)
        GLES30.glUseProgram(shadowProg)
        GLES30.glUniformMatrix4fv(uLoc(shadowProg, "uLightViewProj"), 1, false, lightViewProjMatrix, 0)
        val locModel = uLoc(shadowProg, "uModel")

        if (params.mode == SimulationMode.COASTAL_SHORE) {
            seabedMesh?.let { bed ->
                Matrix.setIdentityM(modelMatrix, 0)
                GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                GLES30.glBindVertexArray(bed.vao)
                GLES30.glDrawElements(GLES30.GL_TRIANGLES, bed.indexCount, GLES30.GL_UNSIGNED_INT, 0)
            }
            pierMeshes?.let { pier ->
                Matrix.setIdentityM(modelMatrix, 0)
                GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                GLES30.glBindVertexArray(pier.deckMesh.vao)
                GLES30.glDrawElements(GLES30.GL_TRIANGLES, pier.deckMesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                GLES30.glBindVertexArray(pier.pilingMesh.vao)
                GLES30.glDrawElements(GLES30.GL_TRIANGLES, pier.pilingMesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)
            }
            coastalRockMesh?.let { rock ->
                GLES30.glBindVertexArray(rock.vao)
                for (r in coveRocks) {
                    if (kotlin.math.abs(r.x - centerX) > cullRadius || kotlin.math.abs(r.z - centerZ) > cullRadius) continue
                    val gy = waterSurface.getSeabedHeight(r.x, r.z, SimulationMode.COASTAL_SHORE)
                    Matrix.setIdentityM(modelMatrix, 0)
                    Matrix.translateM(modelMatrix, 0, r.x, gy + r.sy * 0.22f, r.z)
                    Matrix.rotateM(modelMatrix, 0, r.yawDeg, 0f, 1f, 0f)
                    Matrix.scaleM(modelMatrix, 0, r.sx, r.sy, r.sz)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, rock.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                }
            }
        }

        // Floating boats, buoys & crates cast crisp sun shadows onto the water and seabed caustics
        for (body in buoyancy.bodies) {
            Matrix.setIdentityM(modelMatrix, 0)
            Matrix.translateM(modelMatrix, 0, body.x, body.y, body.z)
            Matrix.rotateM(modelMatrix, 0, Math.toDegrees(body.yaw.toDouble()).toFloat(), 0f, 1f, 0f)
            Matrix.rotateM(modelMatrix, 0, Math.toDegrees(-body.pitch.toDouble()).toFloat(), 1f, 0f, 0f)
            Matrix.rotateM(modelMatrix, 0, Math.toDegrees(body.roll.toDouble()).toFloat(), 0f, 0f, 1f)
            when (body.kind) {
                PropKind.BUOY -> {
                    val mesh = buoyMesh ?: continue
                    GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                    GLES30.glBindVertexArray(mesh.vao)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, mesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                }
                PropKind.CRATE -> {
                    val mesh = cubeMesh ?: continue
                    Matrix.scaleM(tempMatrix, 0, modelMatrix, 0, 1.15f, 0.95f, 1.15f)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, tempMatrix, 0)
                    GLES30.glBindVertexArray(mesh.vao)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, mesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                }
                PropKind.BOAT -> {
                    val vMeshes = vesselMeshes ?: continue
                    val cyl = cylinderMesh ?: continue
                    val sphere = sphereMesh ?: continue
                    VesselRenderer.drawBoatOpaque(
                        body = body,
                        meshes = vMeshes,
                        sphereMesh = sphere,
                        cylinderMesh = cyl,
                        modelMatrix = modelMatrix,
                        tempMatrix = tempMatrix,
                        locModel = locModel,
                        locColor = -1,
                        locAccent = -1,
                        locPattern = -1
                    )
                }
            }
        }

        // 2. Wind-swaying coconut palm trunks & canopies casting animated dappled shadows onto beach & water
        if (params.mode == SimulationMode.COASTAL_SHORE && shadowFoliageProg != 0 && palmTrunkMeshes[0] != null) {
            val windRad = Math.toRadians(params.windDirectionDeg.toDouble()).toFloat()
            GLES30.glUseProgram(shadowFoliageProg)
            GLES30.glUniformMatrix4fv(uLoc(shadowFoliageProg, "uLightViewProj"), 1, false, lightViewProjMatrix, 0)
            GLES30.glUniform1f(uLoc(shadowFoliageProg, "uTime"), simTime)
            GLES30.glUniform2f(uLoc(shadowFoliageProg, "uWindDir"), cos(windRad), sin(windRad))
            GLES30.glUniform1f(uLoc(shadowFoliageProg, "uWindSpeed"), params.windSpeed)
            val locFModel = uLoc(shadowFoliageProg, "uModel")
            val locFPhase = uLoc(shadowFoliageProg, "uPhaseOffset")
            val locFSwayH = uLoc(shadowFoliageProg, "uSwayRefHeight")
            for (palm in covePalms) {
                if (kotlin.math.abs(palm.x - centerX) > cullRadius || kotlin.math.abs(palm.z - centerZ) > cullRadius) continue
                val trunk = palmTrunkMeshes[palm.variant.coerceIn(0, 2)] ?: continue
                val fronds = palmFrondMeshes[palm.variant.coerceIn(0, 2)] ?: continue
                val groundY = waterSurface.getSeabedHeight(palm.x, palm.z, SimulationMode.COASTAL_SHORE)
                if (groundY < 0.30f) continue
                val swayH = when (palm.variant) {
                    1 -> 5.2f
                    2 -> 3.0f
                    else -> 4.1f
                }
                Matrix.setIdentityM(modelMatrix, 0)
                Matrix.translateM(modelMatrix, 0, palm.x, groundY - 0.16f, palm.z)
                Matrix.rotateM(modelMatrix, 0, palm.yawDeg, 0f, 1f, 0f)
                Matrix.scaleM(modelMatrix, 0, palm.scale, palm.scale, palm.scale)
                GLES30.glUniformMatrix4fv(locFModel, 1, false, modelMatrix, 0)
                GLES30.glUniform1f(locFPhase, palm.phase)
                GLES30.glUniform1f(locFSwayH, swayH)
                GLES30.glBindVertexArray(trunk.vao)
                GLES30.glDrawElements(GLES30.GL_TRIANGLES, trunk.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                GLES30.glBindVertexArray(fronds.vao)
                GLES30.glDrawElements(GLES30.GL_TRIANGLES, fronds.indexCount, GLES30.GL_UNSIGNED_INT, 0)
            }
        }

        GLES30.glBindVertexArray(0)
        GLES30.glDisable(GLES30.GL_POLYGON_OFFSET_FILL)
        GLES30.glColorMask(true, true, true, true)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        hasActiveSunShadow = true
    }

    private fun bindCloudAtmosphereUniforms(
        program: Int,
        params: SimulationParams,
        cloudTexUnit: Int,
        includeShadowToggle: Boolean,
        includeWind: Boolean,
        includeCoverage: Boolean
    ) {
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + cloudTexUnit)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, cloudVolTex)
        GLES30.glUniform1i(uLoc(program, "uCloudVolTex"), cloudTexUnit)
        GLES30.glUniform1i(uLoc(program, "uCloudType"), params.cloudType.shaderId)
        GLES30.glUniform1f(uLoc(program, "uCloudAltitude"), params.cloudAltitude)
        GLES30.glUniform1f(uLoc(program, "uAtmosphereHaze"), params.atmosphereHaze)
        if (includeCoverage) {
            GLES30.glUniform1f(uLoc(program, "uCloudCoverage"), params.cloudCoverage)
        }
        if (includeShadowToggle) {
            GLES30.glUniform1i(uLoc(program, "uCloudShadowsEnabled"), if (params.cloudShadowsEnabled) 1 else 0)
        }
        if (includeWind) {
            val windRad = Math.toRadians(params.windDirectionDeg.toDouble()).toFloat()
            GLES30.glUniform2f(uLoc(program, "uWindDir"), cos(windRad), sin(windRad))
            GLES30.glUniform1f(uLoc(program, "uWindSpeed"), params.windSpeed)
        }
    }

    private fun drawSky(
        sunDir: FloatArray,
        stormFactor: Float,
        params: SimulationParams,
        invViewProj: FloatArray,
        camPos: FloatArray
    ) {
        val quad = quadMesh ?: return
        GLES30.glDepthMask(false)
        GLES30.glUseProgram(skyProg)
        GLES30.glUniformMatrix4fv(uLoc(skyProg, "uInvViewProj"), 1, false, invViewProj, 0)
        GLES30.glUniform3fv(uLoc(skyProg, "uCamPos"), 1, camPos, 0)
        GLES30.glUniform3fv(uLoc(skyProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(uLoc(skyProg, "uTime"), simTime)
        GLES30.glUniform1f(uLoc(skyProg, "uStormFactor"), stormFactor)
        GLES30.glUniform1i(uLoc(skyProg, "uCloudSteps"), governor.effectiveTier.cloudSteps)
        bindCloudAtmosphereUniforms(
            program = skyProg,
            params = params,
            cloudTexUnit = 0,
            includeShadowToggle = false,
            includeWind = true,
            includeCoverage = true
        )

        GLES30.glBindVertexArray(quad.vao)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)
        GLES30.glBindVertexArray(0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glDepthMask(true)
    }

    private fun drawSceneCopyPass() {
        val quad = quadMesh ?: return
        GLES30.glDisable(GLES30.GL_BLEND)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glDepthFunc(GLES30.GL_ALWAYS)
        GLES30.glDepthMask(true)

        GLES30.glUseProgram(sceneCopyProg)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.sceneColorTex)
        GLES30.glUniform1i(uLoc(sceneCopyProg, "uSceneColorTex"), 0)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.sceneDepthTex)
        GLES30.glUniform1i(uLoc(sceneCopyProg, "uSceneDepthTex"), 1)

        GLES30.glBindVertexArray(quad.vao)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)
        GLES30.glBindVertexArray(0)

        GLES30.glDepthFunc(GLES30.GL_LEQUAL)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
    }

    private fun drawSeabed(
        sunDir: FloatArray,
        stormFactor: Float,
        params: SimulationParams,
        viewProj: FloatArray,
        camPos: FloatArray,
        clipMode: Int,
        cameraUnderwater: Boolean
    ) {
        val mesh = seabedMesh ?: return
        GLES30.glUseProgram(seabedProg)
        GLES30.glUniformMatrix4fv(uLoc(seabedProg, "uViewProj"), 1, false, viewProj, 0)
        GLES30.glUniform3fv(uLoc(seabedProg, "uCamPos"), 1, camPos, 0)
        GLES30.glUniform3fv(uLoc(seabedProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(uLoc(seabedProg, "uTime"), simTime)
        GLES30.glUniform1f(uLoc(seabedProg, "uStormFactor"), stormFactor)
        GLES30.glUniform1f(uLoc(seabedProg, "uCausticIntensity"), params.causticIntensity)
        GLES30.glUniform1f(uLoc(seabedProg, "uWaterClarity"), params.waterClarity)
        GLES30.glUniform1i(uLoc(seabedProg, "uClipMode"), clipMode)
        GLES30.glUniform1i(uLoc(seabedProg, "uCameraUnderwater"), if (cameraUnderwater) 1 else 0)
        GLES30.glUniform4fv(uLoc(seabedProg, "uShadowCasters"), BuoyancySolver.MAX_SHADOW_CASTERS, buoyancy.shadowCasters, 0)
        GLES30.glUniform1i(uLoc(seabedProg, "uShadowCount"), buoyancy.shadowCasterCount)

        // Bind live FFT swell normal map & displacement height map for caustics + wave-synced wet sand
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex0)
        GLES30.glUniform1i(uLoc(seabedProg, "uNormTex0"), 0)
        GLES30.glUniform1f(uLoc(seabedProg, "uTileL0"), waterSurface.fftSpectrum.tileL0)
        GLES30.glUniform1f(uLoc(seabedProg, "uWaveHeight"), params.waveHeight)

        bindCloudAtmosphereUniforms(
            program = seabedProg,
            params = params,
            cloudTexUnit = 1,
            includeShadowToggle = true,
            includeWind = true,
            includeCoverage = true
        )

        GLES30.glActiveTexture(GLES30.GL_TEXTURE2)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftDispTex0)
        GLES30.glUniform1i(uLoc(seabedProg, "uDispTex0"), 2)

        // Second FFT cascade for dual-scale refractive Voronoi seabed caustics
        GLES30.glActiveTexture(GLES30.GL_TEXTURE3)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex1)
        GLES30.glUniform1i(uLoc(seabedProg, "uNormTex1"), 3)
        GLES30.glUniform1f(uLoc(seabedProg, "uTileL1"), waterSurface.fftSpectrum.tileL1)

        // Directional sun shadow map (unit 4)
        bindSunShadowUniforms(seabedProg, shadowTexUnit = 4)

        // Dynamic swash & drying wet-sand hysteresis texture (unit 5)
        val hasCoastalSwash = params.mode == SimulationMode.COASTAL_SHORE && swashTex != 0
        GLES30.glUniform1i(uLoc(seabedProg, "uHasCoastalSwash"), if (hasCoastalSwash) 1 else 0)
        if (hasCoastalSwash) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE5)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, swashTex)
            GLES30.glUniform1i(uLoc(seabedProg, "uSwashTex"), 5)
        }

        GLES30.glBindVertexArray(mesh.vao)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, mesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)
        GLES30.glBindVertexArray(0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
    }

    private fun drawTropicalCoveScenery(
        sunDir: FloatArray,
        stormFactor: Float,
        params: SimulationParams,
        viewProj: FloatArray,
        camPos: FloatArray,
        clipMode: Int,
        cameraUnderwater: Boolean
    ) {
        val rock = coastalRockMesh
        val grassMesh = duneGrassMesh
        val windRad = Math.toRadians(params.windDirectionDeg.toDouble()).toFloat()

        // 1. Wind-swaying coconut palm trees & coastal dune grass tufts across the expanded crescent island
        if (foliageProg != 0 && (palmTrunkMeshes[0] != null || grassMesh != null)) {
            GLES30.glUseProgram(foliageProg)
            GLES30.glUniformMatrix4fv(uLoc(foliageProg, "uViewProj"), 1, false, viewProj, 0)
            GLES30.glUniform3fv(uLoc(foliageProg, "uCamPos"), 1, camPos, 0)
            GLES30.glUniform3fv(uLoc(foliageProg, "uSunDir"), 1, sunDir, 0)
            GLES30.glUniform1f(uLoc(foliageProg, "uTime"), simTime)
            GLES30.glUniform2f(uLoc(foliageProg, "uWindDir"), cos(windRad), sin(windRad))
            GLES30.glUniform1f(uLoc(foliageProg, "uWindSpeed"), params.windSpeed)
            GLES30.glUniform1f(uLoc(foliageProg, "uStormFactor"), stormFactor)
            GLES30.glUniform1i(uLoc(foliageProg, "uClipMode"), clipMode)
            bindCloudAtmosphereUniforms(
                program = foliageProg,
                params = params,
                cloudTexUnit = 0,
                includeShadowToggle = true,
                includeWind = false,
                includeCoverage = true
            )
            bindSunShadowUniforms(foliageProg, shadowTexUnit = 1)

            val locModel = uLoc(foliageProg, "uModel")
            val locPhase = uLoc(foliageProg, "uPhaseOffset")
            val locSwayH = uLoc(foliageProg, "uSwayRefHeight")
            val locBase = uLoc(foliageProg, "uBaseColor")
            val locTip = uLoc(foliageProg, "uTipColor")
            val locFrond = uLoc(foliageProg, "uIsFrond")

            for (palm in covePalms) {
                val trunk = palmTrunkMeshes[palm.variant.coerceIn(0, 2)] ?: continue
                val fronds = palmFrondMeshes[palm.variant.coerceIn(0, 2)] ?: continue
                val groundY = waterSurface.getSeabedHeight(palm.x, palm.z, SimulationMode.COASTAL_SHORE)
                if (groundY < 0.30f) continue

                val swayH = when (palm.variant) {
                    1 -> 5.2f
                    2 -> 3.0f
                    else -> 4.1f
                }
                Matrix.setIdentityM(modelMatrix, 0)
                Matrix.translateM(modelMatrix, 0, palm.x, groundY - 0.16f, palm.z)
                Matrix.rotateM(modelMatrix, 0, palm.yawDeg, 0f, 1f, 0f)
                Matrix.scaleM(modelMatrix, 0, palm.scale, palm.scale, palm.scale)

                GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                GLES30.glUniform1f(locPhase, palm.phase)
                GLES30.glUniform1f(locSwayH, swayH)

                // Trunk
                GLES30.glUniform3f(locBase, 0.34f, 0.24f, 0.15f)
                GLES30.glUniform3f(locTip, 0.48f, 0.36f, 0.22f)
                GLES30.glUniform1i(locFrond, 0)
                GLES30.glBindVertexArray(trunk.vao)
                GLES30.glDrawElements(GLES30.GL_TRIANGLES, trunk.indexCount, GLES30.GL_UNSIGNED_INT, 0)

                // Sun-transmissive multi-tier emerald canopy
                GLES30.glUniform3f(locBase, 0.14f, 0.40f, 0.14f)
                GLES30.glUniform3f(locTip, 0.33f, 0.64f, 0.19f)
                GLES30.glUniform1i(locFrond, 1)
                GLES30.glBindVertexArray(fronds.vao)
                GLES30.glDrawElements(GLES30.GL_TRIANGLES, fronds.indexCount, GLES30.GL_UNSIGNED_INT, 0)
            }

            if (grassMesh != null) {
                GLES30.glUniform1f(locSwayH, 0.72f)
                GLES30.glUniform1i(locFrond, 2)
                GLES30.glBindVertexArray(grassMesh.vao)
                for (g in coveGrasses) {
                    val gy = waterSurface.getSeabedHeight(g.x, g.z, SimulationMode.COASTAL_SHORE)
                    if (gy < 0.85f) continue
                    Matrix.setIdentityM(modelMatrix, 0)
                    Matrix.translateM(modelMatrix, 0, g.x, gy - 0.04f, g.z)
                    Matrix.rotateM(modelMatrix, 0, g.yawDeg, 0f, 1f, 0f)
                    Matrix.scaleM(modelMatrix, 0, g.scaleXZ, g.scaleY, g.scaleXZ)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                    GLES30.glUniform1f(locPhase, g.phase)
                    // Blend between lush coastal sage and sun-warmed sea-oat gold
                    val rB = 0.16f + g.tone * 0.08f
                    val gB = 0.36f + g.tone * 0.06f
                    val bB = 0.12f + g.tone * 0.03f
                    val rT = 0.36f + g.tone * 0.18f
                    val gT = 0.54f + g.tone * 0.10f
                    val bT = 0.17f + g.tone * 0.06f
                    GLES30.glUniform3f(locBase, rB, gB, bB)
                    GLES30.glUniform3f(locTip, rT, gT, bT)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, grassMesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                }
            }

            GLES30.glBindVertexArray(0)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, 0)
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        }

        // 2. Stratified volcanic basalt boulders & scattered small-to-medium coastal rocks
        if ((rock != null || coastalStoneMeshes[0] != null) && solidProg != 0) {
            GLES30.glUseProgram(solidProg)
            GLES30.glUniformMatrix4fv(uLoc(solidProg, "uViewProj"), 1, false, viewProj, 0)
            GLES30.glUniform3fv(uLoc(solidProg, "uCamPos"), 1, camPos, 0)
            GLES30.glUniform3fv(uLoc(solidProg, "uSunDir"), 1, sunDir, 0)
            GLES30.glUniform1f(uLoc(solidProg, "uTime"), simTime)
            GLES30.glUniform1f(uLoc(solidProg, "uStormFactor"), stormFactor)
            GLES30.glUniform1i(uLoc(solidProg, "uClipMode"), clipMode)
            GLES30.glUniform1i(uLoc(solidProg, "uCameraUnderwater"), if (cameraUnderwater) 1 else 0)
            GLES30.glUniform1f(uLoc(solidProg, "uCausticIntensity"), params.causticIntensity)
            GLES30.glUniform1f(uLoc(solidProg, "uWaterClarity"), params.waterClarity)
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex0)
            GLES30.glUniform1i(uLoc(solidProg, "uNormTex0"), 0)
            GLES30.glUniform1f(uLoc(solidProg, "uTileL0"), waterSurface.fftSpectrum.tileL0)
            bindCloudAtmosphereUniforms(
                program = solidProg,
                params = params,
                cloudTexUnit = 1,
                includeShadowToggle = true,
                includeWind = true,
                includeCoverage = true
            )
            bindSunShadowUniforms(solidProg, shadowTexUnit = 2)

            val locModel = uLoc(solidProg, "uModel")
            val locColor = uLoc(solidProg, "uColor")
            val locAccent = uLoc(solidProg, "uAccentColor")
            val locPattern = uLoc(solidProg, "uPatternType")

            GLES30.glUniform1i(locPattern, 6)

            if (rock != null) {
                GLES30.glUniform4f(locColor, 0.44f, 0.43f, 0.40f, 1f)
                GLES30.glUniform3f(locAccent, 0.22f, 0.42f, 0.19f)
                GLES30.glBindVertexArray(rock.vao)
                for (r in coveRocks) {
                    val gy = waterSurface.getSeabedHeight(r.x, r.z, SimulationMode.COASTAL_SHORE)
                    Matrix.setIdentityM(modelMatrix, 0)
                    Matrix.translateM(modelMatrix, 0, r.x, gy + r.sy * 0.22f, r.z)
                    Matrix.rotateM(modelMatrix, 0, r.yawDeg, 0f, 1f, 0f)
                    Matrix.scaleM(modelMatrix, 0, r.sx, r.sy, r.sz)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, rock.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                }
            }

            // Scattered small & medium stones across shoreline tidelines & beach slopes
            for (v in 0..1) {
                val stone = coastalStoneMeshes[v] ?: continue
                GLES30.glBindVertexArray(stone.vao)
                for (r in coveSmallRocks) {
                    if (r.variant != v) continue
                    val gy = waterSurface.getSeabedHeight(r.x, r.z, SimulationMode.COASTAL_SHORE)
                    Matrix.setIdentityM(modelMatrix, 0)
                    Matrix.translateM(modelMatrix, 0, r.x, gy + r.sy * 0.28f, r.z)
                    Matrix.rotateM(modelMatrix, 0, r.yawDeg, 0f, 1f, 0f)
                    Matrix.scaleM(modelMatrix, 0, r.sx, r.sy, r.sz)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                    val cr = 0.36f + r.tone * 0.22f
                    val cg = 0.34f + r.tone * 0.20f
                    val cb = 0.31f + r.tone * 0.17f
                    GLES30.glUniform4f(locColor, cr, cg, cb, 1f)
                    GLES30.glUniform3f(locAccent, 0.26f, 0.38f, 0.20f)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, stone.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                }
            }

            // 3. Weathered Tropical Timber Pier (deck planks + submerged barnacle-darkened pilings)
            pierMeshes?.let { pier ->
                Matrix.setIdentityM(modelMatrix, 0)
                GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                GLES30.glUniform1i(locPattern, 15)
                // Sun-bleached teak planks & stringers
                GLES30.glUniform4f(locColor, 0.62f, 0.50f, 0.36f, 1f)
                GLES30.glUniform3f(locAccent, 0.45f, 0.35f, 0.24f)
                GLES30.glBindVertexArray(pier.deckMesh.vao)
                GLES30.glDrawElements(GLES30.GL_TRIANGLES, pier.deckMesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                // Darker wet-tideline pilings & mooring bollards
                GLES30.glUniform4f(locColor, 0.44f, 0.36f, 0.27f, 1f)
                GLES30.glUniform3f(locAccent, 0.23f, 0.28f, 0.20f)
                GLES30.glBindVertexArray(pier.pilingMesh.vao)
                GLES30.glDrawElements(GLES30.GL_TRIANGLES, pier.pilingMesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)
            }

            // 4. Schooling Tropical Reef Fish in crystal-clear sunlit shallows (skip in above-water reflection pass)
            val fishMesh = reefFishMesh
            if (clipMode == 0 && fishMesh != null) {
                GLES30.glUniform1i(locPattern, 16)
                GLES30.glUniform3f(locAccent, 0.94f, 0.98f, 1.0f)
                GLES30.glBindVertexArray(fishMesh.vao)
                for (f in reefFishFlock.fish) {
                    Matrix.setIdentityM(modelMatrix, 0)
                    Matrix.translateM(modelMatrix, 0, f.x, f.y, f.z)
                    Matrix.rotateM(modelMatrix, 0, Math.toDegrees(f.yawRad.toDouble()).toFloat(), 0f, 1f, 0f)
                    Matrix.rotateM(modelMatrix, 0, Math.toDegrees(-f.pitchRad.toDouble()).toFloat(), 1f, 0f, 0f)
                    Matrix.scaleM(modelMatrix, 0, f.scale, f.scale, f.scale)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                    GLES30.glUniform4f(locColor, f.colorR, f.colorG, f.colorB, 1f)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, fishMesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                }
            }

            GLES30.glBindVertexArray(0)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, 0)
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        }
    }

    private fun drawWaterSurface(
        sunDir: FloatArray,
        stormFactor: Float,
        params: SimulationParams,
        hasSceneRefraction: Boolean,
        hasPlanarRefl: Boolean
    ) {
        val mesh = waterMesh ?: return
        val windRad = Math.toRadians(params.windDirectionDeg.toDouble()).toFloat()
        val modeInt = if (params.mode == SimulationMode.COASTAL_SHORE) 1 else 0

        GLES30.glUseProgram(waterProg)
        GLES30.glUniformMatrix4fv(uLoc(waterProg, "uViewProj"), 1, false, camera.viewProjMatrix, 0)
        GLES30.glUniformMatrix4fv(uLoc(waterProg, "uReflViewProj"), 1, false, camera.reflViewProjMatrix, 0)
        GLES30.glUniform1f(uLoc(waterProg, "uTime"), simTime)
        GLES30.glUniform1i(uLoc(waterProg, "uMode"), modeInt)
        GLES30.glUniform3f(
            uLoc(waterProg, "uTileLengths"),
            waterSurface.fftSpectrum.tileL0,
            waterSurface.fftSpectrum.tileL1,
            waterSurface.fftSpectrum.tileL2
        )
        val originX = floor(camera.camPos[0] / clipSnap) * clipSnap
        val originZ = floor(camera.camPos[2] / clipSnap) * clipSnap
        GLES30.glUniform2f(uLoc(waterProg, "uClipOrigin"), originX, originZ)
        GLES30.glUniform2f(
            uLoc(waterProg, "uFarFade"),
            clipOuter * 0.55f,
            clipOuter * 0.92f
        )

        // Bind 5 Multi-Cascade JONSWAP 2D FFT textures
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftDispTex0)
        GLES30.glUniform1i(uLoc(waterProg, "uDispTex0"), 0)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex0)
        GLES30.glUniform1i(uLoc(waterProg, "uNormTex0"), 1)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE2)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex1)
        GLES30.glUniform1i(uLoc(waterProg, "uNormTex1"), 2)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE3)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftMicroTexA)
        GLES30.glUniform1i(uLoc(waterProg, "uMicroTexA"), 3)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE4)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftMicroTexB)
        GLES30.glUniform1i(uLoc(waterProg, "uMicroTexB"), 4)

        // Bind Water Pro v4.5 Screen-Space Refraction Color, 24-Bit Depth & Planar Reflection textures
        GLES30.glUniform1i(uLoc(waterProg, "uHasSceneRefraction"), if (hasSceneRefraction) 1 else 0)
        GLES30.glUniform1i(uLoc(waterProg, "uHasPlanarRefl"), if (hasPlanarRefl) 1 else 0)
        GLES30.glUniform2f(uLoc(waterProg, "uInvViewport"), 1f / viewportWidth, 1f / viewportHeight)
        GLES30.glUniform2f(uLoc(waterProg, "uNearFar"), camera.nearPlane, camera.farPlane)
        if (hasSceneRefraction) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE5)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.sceneColorTex)
            GLES30.glUniform1i(uLoc(waterProg, "uSceneColorTex"), 5)

            GLES30.glActiveTexture(GLES30.GL_TEXTURE6)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.sceneDepthTex)
            GLES30.glUniform1i(uLoc(waterProg, "uSceneDepthTex"), 6)
        }
        if (hasPlanarRefl) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE7)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.reflColorTex)
            GLES30.glUniform1i(uLoc(waterProg, "uReflTex"), 7)
        }

        val foam = waterSurface.foamField
        val wake = waterSurface.wakeField
        GLES30.glActiveTexture(GLES30.GL_TEXTURE8)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, foamTex)
        GLES30.glUniform1i(uLoc(waterProg, "uFoamTex"), 8)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE9)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, wakeTex)
        GLES30.glUniform1i(uLoc(waterProg, "uWakeTex"), 9)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE10)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftDispTex0)
        GLES30.glUniform1i(uLoc(waterProg, "uGpuHeightTex"), 10)
        GLES30.glUniform1i(uLoc(waterProg, "uUseGpuHeight"), 0)
        GLES30.glUniform1i(uLoc(waterProg, "uUseWorldFields"), if (foamTex != 0) 1 else 0)
        GLES30.glUniform2f(uLoc(waterProg, "uFoamOrigin"), foam.originX, foam.originZ)
        GLES30.glUniform2f(uLoc(waterProg, "uWakeOrigin"), wake.originX, wake.originZ)
        GLES30.glUniform1f(uLoc(waterProg, "uFoamWorldSize"), foam.worldSize)
        GLES30.glUniform1f(uLoc(waterProg, "uWakeWorldSize"), wake.worldSize)
        GLES30.glUniform1f(uLoc(waterProg, "uWakeInvRes"), 1f / wake.resolution)
        val jerlov = params.colorMode == WaterColorMode.JERLOV
        GLES30.glUniform1i(uLoc(waterProg, "uColorMode"), if (jerlov) 1 else 0)
        GLES30.glUniform3f(
            uLoc(waterProg, "uJerlovAbsorb"),
            params.jerlov.absorbR,
            params.jerlov.absorbG,
            params.jerlov.absorbB
        )
        val ssrSteps = when {
            !params.ssrEnabled -> 0
            !hasSceneRefraction -> 0
            camera.isUnderwater -> 0
            governor.effectiveTier == QualityTier.LOW -> 0
            governor.effectiveTier == QualityTier.MEDIUM -> 8
            else -> 14
        }
        GLES30.glUniform1i(uLoc(waterProg, "uSsrSteps"), ssrSteps)

        GLES30.glUniform4fv(uLoc(waterProg, "uRipples"), WaterSurfaceField.MAX_RIPPLES, waterSurface.rippleUniforms, 0)
        GLES30.glUniform4fv(uLoc(waterProg, "uWakePoints"), WaterSurfaceField.MAX_WAKE_NODES, waterSurface.wakePointUniforms, 0)
        GLES30.glUniform4fv(uLoc(waterProg, "uWakeDirs"), WaterSurfaceField.MAX_WAKE_NODES, waterSurface.wakeDirUniforms, 0)

        GLES30.glUniform3fv(uLoc(waterProg, "uCamPos"), 1, camera.camPos, 0)
        GLES30.glUniform3fv(uLoc(waterProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(uLoc(waterProg, "uStormFactor"), stormFactor)
        GLES30.glUniform1f(uLoc(waterProg, "uCloudCoverage"), params.cloudCoverage)
        GLES30.glUniform1f(uLoc(waterProg, "uFresnelStrength"), params.fresnelStrength)
        GLES30.glUniform1f(uLoc(waterProg, "uFoamThreshold"), params.foamThreshold)
        GLES30.glUniform1f(uLoc(waterProg, "uSubsurfaceIntensity"), params.subsurfaceIntensity)
        GLES30.glUniform1f(uLoc(waterProg, "uCausticIntensity"), params.causticIntensity)
        GLES30.glUniform1f(uLoc(waterProg, "uWaterClarity"), params.waterClarity)
        GLES30.glUniform1f(uLoc(waterProg, "uSurfaceDetail"), params.surfaceDetail)
        GLES30.glUniform2f(uLoc(waterProg, "uWindDir"), cos(windRad), sin(windRad))
        GLES30.glUniform1f(uLoc(waterProg, "uWindSpeed"), params.windSpeed)
        GLES30.glUniform1f(uLoc(waterProg, "uWaveHeight"), params.waveHeight)
        GLES30.glUniform1f(uLoc(waterProg, "uRainIntensity"), if (params.rainEnabled) params.rainIntensity else 0f)

        bindCloudAtmosphereUniforms(
            program = waterProg,
            params = params,
            cloudTexUnit = 11,
            includeShadowToggle = true,
            includeWind = false,
            includeCoverage = false
        )

        // Directional sun shadow map (unit 12)
        bindSunShadowUniforms(waterProg, shadowTexUnit = 12)

        // Hybrid Baked Coastal SDF/Refraction (unit 13) + Real-Time Dynamic Swash (unit 14)
        val hasCoastalSwash = params.mode == SimulationMode.COASTAL_SHORE && coastalTex != 0 && swashTex != 0
        GLES30.glUniform1i(uLoc(waterProg, "uHasCoastalSwash"), if (hasCoastalSwash) 1 else 0)
        if (hasCoastalSwash) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE13)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, coastalTex)
            GLES30.glUniform1i(uLoc(waterProg, "uCoastalTex"), 13)

            GLES30.glActiveTexture(GLES30.GL_TEXTURE14)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, swashTex)
            GLES30.glUniform1i(uLoc(waterProg, "uSwashTex"), 14)
        }

        // 4th Macro Deep-Ocean Swell Cascade (unit 15) eliminates horizon tiling in Sky Fly / wide views
        GLES30.glActiveTexture(GLES30.GL_TEXTURE15)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftMacroDispTex)
        GLES30.glUniform1i(uLoc(waterProg, "uMacroDispTex"), 15)
        GLES30.glUniform1f(uLoc(waterProg, "uTileMacro"), waterSurface.fftSpectrum.tileLMacro)

        val cullWaterBackfaces = !camera.isUnderwater && params.cameraViewMode != CameraViewMode.WATERLINE_SPLIT
        if (cullWaterBackfaces) {
            GLES30.glEnable(GLES30.GL_CULL_FACE)
            GLES30.glCullFace(GLES30.GL_BACK)
        }
        GLES30.glBindVertexArray(mesh.vao)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, mesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)
        GLES30.glBindVertexArray(0)
        if (cullWaterBackfaces) {
            GLES30.glDisable(GLES30.GL_CULL_FACE)
        }
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
    }

    private fun drawBuoyantProps(
        sunDir: FloatArray,
        stormFactor: Float,
        params: SimulationParams,
        viewProj: FloatArray,
        camPos: FloatArray,
        clipMode: Int,
        cameraUnderwater: Boolean
    ) {
        GLES30.glUseProgram(solidProg)
        GLES30.glUniformMatrix4fv(uLoc(solidProg, "uViewProj"), 1, false, viewProj, 0)
        GLES30.glUniform3fv(uLoc(solidProg, "uCamPos"), 1, camPos, 0)
        GLES30.glUniform3fv(uLoc(solidProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(uLoc(solidProg, "uTime"), simTime)
        GLES30.glUniform1f(uLoc(solidProg, "uStormFactor"), stormFactor)
        GLES30.glUniform1i(uLoc(solidProg, "uClipMode"), clipMode)
        GLES30.glUniform1i(uLoc(solidProg, "uCameraUnderwater"), if (cameraUnderwater) 1 else 0)
        GLES30.glUniform1f(uLoc(solidProg, "uCausticIntensity"), params.causticIntensity)
        GLES30.glUniform1f(uLoc(solidProg, "uWaterClarity"), params.waterClarity)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex0)
        GLES30.glUniform1i(uLoc(solidProg, "uNormTex0"), 0)
        GLES30.glUniform1f(uLoc(solidProg, "uTileL0"), waterSurface.fftSpectrum.tileL0)
        bindCloudAtmosphereUniforms(
            program = solidProg,
            params = params,
            cloudTexUnit = 1,
            includeShadowToggle = true,
            includeWind = true,
            includeCoverage = true
        )
        bindSunShadowUniforms(solidProg, shadowTexUnit = 2)

        val locModel = uLoc(solidProg, "uModel")
        val locColor = uLoc(solidProg, "uColor")
        val locAccent = uLoc(solidProg, "uAccentColor")
        val locPattern = uLoc(solidProg, "uPatternType")

        for (body in buoyancy.bodies) {
            Matrix.setIdentityM(modelMatrix, 0)
            Matrix.translateM(modelMatrix, 0, body.x, body.y, body.z)
            Matrix.rotateM(modelMatrix, 0, Math.toDegrees(body.yaw.toDouble()).toFloat(), 0f, 1f, 0f)
            Matrix.rotateM(modelMatrix, 0, Math.toDegrees(-body.pitch.toDouble()).toFloat(), 1f, 0f, 0f)
            Matrix.rotateM(modelMatrix, 0, Math.toDegrees(body.roll.toDouble()).toFloat(), 0f, 0f, 1f)

            when (body.kind) {
                PropKind.BUOY -> {
                    val mesh = buoyMesh ?: continue
                    GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                    GLES30.glUniform4f(locColor, 0.94f, 0.28f, 0.18f, 1f)
                    GLES30.glUniform3f(locAccent, 0.96f, 0.97f, 0.98f)
                    GLES30.glUniform1i(locPattern, 1)
                    GLES30.glBindVertexArray(mesh.vao)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, mesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)

                    val beacon = sphereMesh ?: continue
                    Matrix.translateM(tempMatrix, 0, modelMatrix, 0, 0f, 1.12f, 0f)
                    Matrix.scaleM(tempMatrix, 0, 0.16f, 0.16f, 0.16f)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, tempMatrix, 0)
                    val pulse = 0.72f + 0.28f * sin(simTime * 4.5f + body.id)
                    GLES30.glUniform4f(locColor, 1.0f * pulse, 0.76f * pulse, 0.15f, 1f)
                    GLES30.glUniform1i(locPattern, 7)
                    GLES30.glBindVertexArray(beacon.vao)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, beacon.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                }

                PropKind.CRATE -> {
                    val mesh = cubeMesh ?: continue
                    Matrix.scaleM(tempMatrix, 0, modelMatrix, 0, 1.15f, 0.95f, 1.15f)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, tempMatrix, 0)
                    GLES30.glUniform4f(locColor, 0.68f, 0.48f, 0.27f, 1f)
                    GLES30.glUniform3f(locAccent, 0.42f, 0.28f, 0.14f)
                    GLES30.glUniform1i(locPattern, 2)
                    GLES30.glBindVertexArray(mesh.vao)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, mesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                }

                PropKind.BOAT -> {
                    val vMeshes = vesselMeshes ?: continue
                    val cyl = cylinderMesh ?: continue
                    val sphere = sphereMesh ?: continue
                    VesselRenderer.drawBoatOpaque(
                        body = body,
                        meshes = vMeshes,
                        sphereMesh = sphere,
                        cylinderMesh = cyl,
                        modelMatrix = modelMatrix,
                        tempMatrix = tempMatrix,
                        locModel = locModel,
                        locColor = locColor,
                        locAccent = locAccent,
                        locPattern = locPattern
                    )
                }
            }
        }
        GLES30.glBindVertexArray(0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
    }

    private fun drawBoatGlass(
        sunDir: FloatArray,
        stormFactor: Float,
        params: SimulationParams
    ) {
        val vMeshes = vesselMeshes ?: return
        if (solidProg == 0) return
        var hasBoat = false
        for (body in buoyancy.bodies) {
            if (body.kind == PropKind.BOAT) {
                hasBoat = true
                break
            }
        }
        if (!hasBoat) return

        GLES30.glDepthMask(false)
        GLES30.glUseProgram(solidProg)
        GLES30.glUniformMatrix4fv(uLoc(solidProg, "uViewProj"), 1, false, camera.viewProjMatrix, 0)
        GLES30.glUniform3fv(uLoc(solidProg, "uCamPos"), 1, camera.camPos, 0)
        GLES30.glUniform3fv(uLoc(solidProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(uLoc(solidProg, "uTime"), simTime)
        GLES30.glUniform1f(uLoc(solidProg, "uStormFactor"), stormFactor)
        GLES30.glUniform1i(uLoc(solidProg, "uClipMode"), 0)
        GLES30.glUniform1i(uLoc(solidProg, "uCameraUnderwater"), if (camera.isUnderwater) 1 else 0)
        GLES30.glUniform1f(uLoc(solidProg, "uCausticIntensity"), params.causticIntensity)
        GLES30.glUniform1f(uLoc(solidProg, "uWaterClarity"), params.waterClarity)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex0)
        GLES30.glUniform1i(uLoc(solidProg, "uNormTex0"), 0)
        GLES30.glUniform1f(uLoc(solidProg, "uTileL0"), waterSurface.fftSpectrum.tileL0)
        bindCloudAtmosphereUniforms(
            program = solidProg,
            params = params,
            cloudTexUnit = 1,
            includeShadowToggle = true,
            includeWind = true,
            includeCoverage = true
        )
        bindSunShadowUniforms(solidProg, shadowTexUnit = 2)

        val locModel = uLoc(solidProg, "uModel")
        val locColor = uLoc(solidProg, "uColor")
        val locAccent = uLoc(solidProg, "uAccentColor")
        val locPattern = uLoc(solidProg, "uPatternType")

        for (body in buoyancy.bodies) {
            if (body.kind != PropKind.BOAT) continue
            Matrix.setIdentityM(modelMatrix, 0)
            Matrix.translateM(modelMatrix, 0, body.x, body.y, body.z)
            Matrix.rotateM(modelMatrix, 0, Math.toDegrees(body.yaw.toDouble()).toFloat(), 0f, 1f, 0f)
            Matrix.rotateM(modelMatrix, 0, Math.toDegrees(-body.pitch.toDouble()).toFloat(), 1f, 0f, 0f)
            Matrix.rotateM(modelMatrix, 0, Math.toDegrees(body.roll.toDouble()).toFloat(), 0f, 0f, 1f)

            VesselRenderer.drawBoatGlass(
                body = body,
                meshes = vMeshes,
                modelMatrix = modelMatrix,
                locModel = locModel,
                locColor = locColor,
                locAccent = locAccent,
                locPattern = locPattern
            )
        }
        GLES30.glBindVertexArray(0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glDepthMask(true)
    }

    private fun drawParticleTankScene(sunDir: FloatArray, stormFactor: Float, params: SimulationParams) {
        val cube = cubeMesh ?: return
        val sphere = sphereMesh ?: return
        val wire = tankWireMesh ?: return

        GLES30.glUseProgram(solidProg)
        GLES30.glUniformMatrix4fv(uLoc(solidProg, "uViewProj"), 1, false, camera.viewProjMatrix, 0)
        GLES30.glUniform3fv(uLoc(solidProg, "uCamPos"), 1, camera.camPos, 0)
        GLES30.glUniform3fv(uLoc(solidProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(uLoc(solidProg, "uTime"), simTime)
        GLES30.glUniform1f(uLoc(solidProg, "uStormFactor"), stormFactor)
        GLES30.glUniform1i(uLoc(solidProg, "uClipMode"), 0)
        GLES30.glUniform1i(uLoc(solidProg, "uCameraUnderwater"), 0)
        GLES30.glUniform1f(uLoc(solidProg, "uCausticIntensity"), 0f)
        GLES30.glUniform1f(uLoc(solidProg, "uWaterClarity"), 1f)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex0)
        GLES30.glUniform1i(uLoc(solidProg, "uNormTex0"), 0)
        GLES30.glUniform1f(uLoc(solidProg, "uTileL0"), waterSurface.fftSpectrum.tileL0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, cloudVolTex)
        GLES30.glUniform1i(uLoc(solidProg, "uCloudVolTex"), 1)
        GLES30.glUniform1i(uLoc(solidProg, "uCloudType"), CloudType.CLEAR.shaderId)
        GLES30.glUniform1f(uLoc(solidProg, "uCloudCoverage"), 0f)
        GLES30.glUniform1f(uLoc(solidProg, "uCloudAltitude"), params.cloudAltitude)
        GLES30.glUniform1f(uLoc(solidProg, "uAtmosphereHaze"), params.atmosphereHaze)
        GLES30.glUniform1i(uLoc(solidProg, "uCloudShadowsEnabled"), 0)
        GLES30.glUniform2f(uLoc(solidProg, "uWindDir"), 1f, 0f)
        GLES30.glUniform1f(uLoc(solidProg, "uWindSpeed"), 0f)
        GLES30.glUniform1i(uLoc(solidProg, "uHasShadowMap"), 0)

        val locModel = uLoc(solidProg, "uModel")
        val locColor = uLoc(solidProg, "uColor")
        val locAccent = uLoc(solidProg, "uAccentColor")
        val locPattern = uLoc(solidProg, "uPatternType")

        // 1. Tank caustic floor plinth
        Matrix.setIdentityM(modelMatrix, 0)
        Matrix.translateM(modelMatrix, 0, 0f, -0.14f, 0f)
        Matrix.scaleM(modelMatrix, 0, PbfFluidSolver.HALF_X * 2f + 0.35f, 0.28f, PbfFluidSolver.HALF_Z * 2f + 0.35f)
        GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
        GLES30.glUniform4f(locColor, 0.08f, 0.17f, 0.24f, 1f)
        GLES30.glUniform3f(locAccent, 0.2f, 0.5f, 0.6f)
        GLES30.glUniform1i(locPattern, 4)
        GLES30.glBindVertexArray(cube.vao)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, cube.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        // 2. Oscillating wave-maker paddle
        Matrix.setIdentityM(modelMatrix, 0)
        Matrix.translateM(modelMatrix, 0, pbfSolver.paddleX - 0.08f, PbfFluidSolver.TANK_HEIGHT * 0.48f, 0f)
        Matrix.scaleM(modelMatrix, 0, 0.16f, PbfFluidSolver.TANK_HEIGHT * 0.94f, PbfFluidSolver.HALF_Z * 1.94f)
        GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
        GLES30.glUniform4f(locColor, 0.18f, 0.36f, 0.48f, 0.88f)
        GLES30.glUniform1i(locPattern, 0)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, cube.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        // 3. Two buoyant spheres inside the fluid tank
        for (b in 0 until 2) {
            val base = b * 3
            Matrix.setIdentityM(modelMatrix, 0)
            Matrix.translateM(
                modelMatrix, 0,
                pbfSolver.floatBallPos[base],
                pbfSolver.floatBallPos[base + 1],
                pbfSolver.floatBallPos[base + 2]
            )
            val r = pbfSolver.floatBallRadius
            Matrix.scaleM(modelMatrix, 0, r, r, r)
            GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
            if (b == 0) {
                GLES30.glUniform4f(locColor, 0.96f, 0.62f, 0.14f, 1f)
                GLES30.glUniform3f(locAccent, 0.98f, 0.98f, 0.98f)
            } else {
                GLES30.glUniform4f(locColor, 0.94f, 0.32f, 0.34f, 1f)
                GLES30.glUniform3f(locAccent, 0.98f, 0.98f, 0.98f)
            }
            GLES30.glUniform1i(locPattern, 1)
            GLES30.glBindVertexArray(sphere.vao)
            GLES30.glDrawElements(GLES30.GL_TRIANGLES, sphere.indexCount, GLES30.GL_UNSIGNED_INT, 0)
        }

        // 4. Upload active PBF fluid particle instances
        val count = pbfSolver.activeCount
        pbfInstanceBuffer.clear()
        pbfInstanceBuffer.put(pbfSolver.instanceData, 0, count * 4)
        pbfInstanceBuffer.position(0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, pbfInstanceVbo)
        GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, 0, count * 4 * 4, pbfInstanceBuffer)

        // 5. Render Fluid: Smooth Screen-Space Liquid Surface (SSFR) OR Raw Particle Spheres
        val useSsfr = params.tankLiquidSurface && targets.ssfrReady &&
            ssfrDepthProg != 0 && ssfrBlurProg != 0 && ssfrCompositeProg != 0

        if (useSsfr) {
            drawSsfrLiquidSurface(count, sunDir, stormFactor)
        } else {
            GLES30.glUseProgram(pbfProg)
            GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(pbfProg, "uViewProj"), 1, false, camera.viewProjMatrix, 0)
            GLES30.glUniform3fv(GLES30.glGetUniformLocation(pbfProg, "uCamPos"), 1, camera.camPos, 0)
            GLES30.glUniform3fv(GLES30.glGetUniformLocation(pbfProg, "uSunDir"), 1, sunDir, 0)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(pbfProg, "uParticleRadius"), 0.165f)
            GLES30.glBindVertexArray(sphere.vao)
            GLES30.glDrawElementsInstanced(GLES30.GL_TRIANGLES, sphere.indexCount, GLES30.GL_UNSIGNED_INT, 0, count)
        }

        // 6. Tank glass wireframe & translucent glass enclosure
        GLES30.glUseProgram(solidProg)
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(solidProg, "uViewProj"), 1, false, camera.viewProjMatrix, 0)
        GLES30.glDepthMask(false)
        Matrix.setIdentityM(modelMatrix, 0)
        GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
        GLES30.glUniform4f(locColor, 0.38f, 0.78f, 0.98f, 0.52f)
        GLES30.glUniform1i(locPattern, 0)
        GLES30.glLineWidth(2.5f)
        GLES30.glBindVertexArray(wire.vao)
        GLES30.glDrawElements(GLES30.GL_LINES, wire.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        Matrix.setIdentityM(modelMatrix, 0)
        Matrix.translateM(modelMatrix, 0, 0f, PbfFluidSolver.TANK_HEIGHT * 0.5f, 0f)
        Matrix.scaleM(modelMatrix, 0, PbfFluidSolver.HALF_X * 2f, PbfFluidSolver.TANK_HEIGHT, PbfFluidSolver.HALF_Z * 2f)
        GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
        GLES30.glUniform4f(locColor, 0.42f, 0.80f, 0.96f, 0.09f)
        GLES30.glBindVertexArray(cube.vao)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, cube.indexCount, GLES30.GL_UNSIGNED_INT, 0)
        GLES30.glDepthMask(true)
        GLES30.glBindVertexArray(0)
    }

    private fun drawSsfrLiquidSurface(count: Int, sunDir: FloatArray, stormFactor: Float) {
        val bill = ssfrBillboardMesh ?: return
        val quad = quadMesh ?: return

        // Step A: Instanced sphere-impostor packed 16-bit depth + thickness + foam
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.ssfrRawFbo)
        GLES30.glViewport(0, 0, targets.ssfrWidth, targets.ssfrHeight)
        GLES30.glDisable(GLES30.GL_BLEND)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glDepthMask(true)
        GLES30.glClearColor(1f, 1f, 0f, 0f)
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)

        GLES30.glUseProgram(ssfrDepthProg)
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(ssfrDepthProg, "uView"), 1, false, camera.viewMatrix, 0)
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(ssfrDepthProg, "uProj"), 1, false, camera.projMatrix, 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(ssfrDepthProg, "uParticleRadius"), 0.195f)
        GLES30.glBindVertexArray(bill.vao)
        GLES30.glDrawElementsInstanced(GLES30.GL_TRIANGLES, bill.indexCount, GLES30.GL_UNSIGNED_INT, 0, count)

        // Step B: Narrow-Range Separable Bilateral Depth Smoothing (Horizontal -> Vertical)
        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glUseProgram(ssfrBlurProg)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(ssfrBlurProg, "uBlurRadius"), governor.ssfrBlurRadius)
        GLES30.glBindVertexArray(quad.vao)

        // Horizontal pass
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.ssfrBlurHFbo)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.ssfrRawTex)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(ssfrBlurProg, "uDepthTex"), 0)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(ssfrBlurProg, "uTexelStep"), 1f / targets.ssfrWidth, 0f)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        // Vertical pass
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.ssfrBlurVFbo)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.ssfrBlurHTex)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(ssfrBlurProg, "uTexelStep"), 0f, 1f / targets.ssfrHeight)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        // Step C: Composite Glossy Normal-Reconstructed Liquid Surface onto Screen
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glViewport(0, 0, viewportWidth, viewportHeight)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glClearColor(0.02f, 0.07f, 0.11f, 1.0f)

        Matrix.invertM(invProjMatrix, 0, camera.projMatrix, 0)
        Matrix.invertM(invViewMatrix, 0, camera.viewMatrix, 0)

        GLES30.glUseProgram(ssfrCompositeProg)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.ssfrBlurVTex)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(ssfrCompositeProg, "uSmoothedTex"), 0)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(ssfrCompositeProg, "uTexelSize"), 1f / targets.ssfrWidth, 1f / targets.ssfrHeight)
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(ssfrCompositeProg, "uProj"), 1, false, camera.projMatrix, 0)
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(ssfrCompositeProg, "uInvProj"), 1, false, invProjMatrix, 0)
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(ssfrCompositeProg, "uInvView"), 1, false, invViewMatrix, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(ssfrCompositeProg, "uCamPos"), 1, camera.camPos, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(ssfrCompositeProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(ssfrCompositeProg, "uStormFactor"), stormFactor)

        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)
        GLES30.glBindVertexArray(0)
    }

    private fun drawHullSpraySheets(
        sunDir: FloatArray,
        stormFactor: Float,
        params: SimulationParams
    ) {
        if (!params.sprayEnabled || camera.isUnderwater || spraySheetProg == 0 || spraySheetVao == 0) return

        val windRad = Math.toRadians(params.windDirectionDeg.toDouble()).toFloat()
        val windShearScale = params.windSpeed * 0.042f
        val windShearX = cos(windRad) * windShearScale
        val windShearZ = sin(windRad) * windShearScale

        var boundProgram = false
        for (body in buoyancy.bodies) {
            if (body.kind != PropKind.BOAT) continue

            // Skip boats whose spray sheets have fully retracted (at rest, anchored, grounded, or airborne)
            var maxAlpha = 0f
            for (s in 0 until 2) {
                val stations = body.spraySheetStations[s]
                for (i in stations.indices) {
                    if (stations[i].alpha > maxAlpha) maxAlpha = stations[i].alpha
                }
            }
            if (maxAlpha <= 0.015f) continue

            var ptr = 0
            // Layer 0 = Dense inner liquid curling water wall; Layer 1 = Taller, wider, wind-sheared frothy breaking crest
            for (layer in 0 until sheetLayers) {
                val layerId = layer.toFloat()
                val reachMult = if (layer == 0) 0.94f else 1.24f
                val heightMult = if (layer == 0) 0.92f else 1.38f
                val sweepMult = if (layer == 0) 0.94f else 1.22f
                val rootLift = if (layer == 0) 0f else 0.032f
                val rootOutFrac = if (layer == 0) 0f else 0.08f
                val archFreq = if (layer == 0) 2.72f else 2.48f
                val curlDrop = if (layer == 0) 0.30f else 0.22f
                val windWeight = if (layer == 0) 0.32f else 1.0f

                for (side in 0 until 2) {
                    val stations = body.spraySheetStations[side]
                    val lastIdx = stations.lastIndex
                    for (r in 0 until sheetRows) {
                        val v = r.toFloat() / (sheetRows - 1).toFloat()
                        val fIdx = v * lastIdx
                        val i0 = fIdx.toInt().coerceIn(0, lastIdx)
                        val i1 = (i0 + 1).coerceIn(0, lastIdx)
                        val frac = fIdx - i0
                        val s0 = stations[i0]
                        val s1 = stations[i1]

                        val rootX = s0.rootX + (s1.rootX - s0.rootX) * frac
                        val rootY = s0.rootY + (s1.rootY - s0.rootY) * frac
                        val rootZ = s0.rootZ + (s1.rootZ - s0.rootZ) * frac
                        val outX = s0.outX + (s1.outX - s0.outX) * frac
                        val outZ = s0.outZ + (s1.outZ - s0.outZ) * frac
                        val aftX = s0.aftX + (s1.aftX - s0.aftX) * frac
                        val aftZ = s0.aftZ + (s1.aftZ - s0.aftZ) * frac
                        val reach = (s0.reach + (s1.reach - s0.reach) * frac) * reachMult
                        val peakH = (s0.peakHeight + (s1.peakHeight - s0.peakHeight) * frac) * heightMult
                        val aftSweep = (s0.aftSweep + (s1.aftSweep - s0.aftSweep) * frac) * sweepMult
                        val alpha = s0.alpha + (s1.alpha - s0.alpha) * frac
                        val jetSpeed = s0.jetSpeed + (s1.jetSpeed - s0.jetSpeed) * frac

                        // Organic wave-crest undulation breaks up straight geometric ribbon edges
                        val phaseA = v * (11.5f + layer * 3.0f) - simTime * (6.2f + layer * 1.4f) + side * 2.4f + layer * 1.9f
                        val phaseB = v * 19.0f - simTime * 9.4f + side * 1.1f
                        val reachRipple = 1.0f + (0.14f + layer * 0.08f) * sin(phaseA) + 0.06f * cos(phaseB)
                        val heightRipple = 1.0f + (0.12f + layer * 0.10f) * cos(phaseA * 0.85f + 0.7f)

                        for (c in 0 until sheetCols) {
                            val u = c.toFloat() / (sheetCols - 1).toFloat()
                            val edgeMod = 1.0f + (reachRipple - 1.0f) * u
                            val hMod = 1.0f + (heightRipple - 1.0f) * u
                            val outDist = (rootOutFrac + u * (1.0f - rootOutFrac)) * reach * edgeMod
                            val aftDist = u.pow(1.26f) * aftSweep * (0.94f + 0.10f * v)
                            val windU2 = u * u * windWeight
                            // Curling parabolic water arch: arcY == 0 strictly at u == 0 on inner layer (waterline root)
                            val arcY = rootLift * (1f - u * 0.5f) + peakH * hMod * (sin(u * archFreq) - curlDrop * u * u)
                            val curlSlope = (cos(u * archFreq) - 0.35f * u).coerceIn(-1f, 1f)

                            spraySheetVertData[ptr++] = rootX + outX * outDist + aftX * aftDist + windShearX * windU2
                            spraySheetVertData[ptr++] = rootY + arcY
                            spraySheetVertData[ptr++] = rootZ + outZ * outDist + aftZ * aftDist + windShearZ * windU2
                            spraySheetVertData[ptr++] = u
                            spraySheetVertData[ptr++] = v
                            spraySheetVertData[ptr++] = alpha
                            spraySheetVertData[ptr++] = jetSpeed
                            spraySheetVertData[ptr++] = layerId
                            spraySheetVertData[ptr++] = curlSlope
                        }
                    }
                }
            }

            if (!boundProgram) {
                GLES30.glDepthMask(false)
                GLES30.glUseProgram(spraySheetProg)
                GLES30.glUniformMatrix4fv(uLoc(spraySheetProg, "uViewProj"), 1, false, camera.viewProjMatrix, 0)
                GLES30.glUniform3fv(uLoc(spraySheetProg, "uCamPos"), 1, camera.camPos, 0)
                GLES30.glUniform3fv(uLoc(spraySheetProg, "uSunDir"), 1, sunDir, 0)
                GLES30.glUniform1f(uLoc(spraySheetProg, "uStormFactor"), stormFactor)
                GLES30.glUniform1f(uLoc(spraySheetProg, "uTime"), simTime)
                GLES30.glBindVertexArray(spraySheetVao)
                boundProgram = true
            }

            spraySheetVertBuffer.clear()
            spraySheetVertBuffer.put(spraySheetVertData, 0, ptr)
            spraySheetVertBuffer.position(0)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, spraySheetVbo)
            GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, 0, ptr * 4, spraySheetVertBuffer)
            GLES30.glDrawElements(GLES30.GL_TRIANGLES, spraySheetIndexCount, GLES30.GL_UNSIGNED_SHORT, 0)
        }

        if (boundProgram) {
            GLES30.glBindVertexArray(0)
            GLES30.glDepthMask(true)
        }
    }

    private fun drawVolumetricSprayAndBubbles(
        sunDir: FloatArray,
        stormFactor: Float,
        params: SimulationParams,
        hasDepth: Boolean
    ) {
        if (!params.sprayEnabled || sprayBillboardProg == 0) return
        val quad = sprayQuadMesh ?: return

        var count = 0
        for (p in buoyancy.sprayParticles) {
            if (p.life <= 0f || count >= BuoyancySolver.MAX_SPRAY) continue
            // Hide air-spray plumes when submerged; show rising 3D bubbles underwater and through clear refraction
            if (camera.isUnderwater && !p.isBubble) continue
            val lifeNorm = (p.life / p.maxLife).coerceIn(0f, 1f)
            val fadeIn = ((1f - lifeNorm) * 20f).coerceIn(0f, 1f)
            val alpha = when {
                p.isBubble -> lifeNorm * fadeIn * 0.80f
                p.isDroplet -> kotlin.math.sqrt(lifeNorm) * fadeIn * 0.94f
                else -> kotlin.math.sqrt(lifeNorm) * fadeIn * 0.72f
            }
            val base = count * 8
            sprayInstanceData[base] = p.x
            sprayInstanceData[base + 1] = p.y
            sprayInstanceData[base + 2] = p.z
            // Mist wisps expand softly without oversized circular outlines; jet/droplet streaks stay crisp
            sprayInstanceData[base + 3] = when {
                p.isBubble -> p.size
                p.isDroplet -> p.size * (0.84f + (1f - lifeNorm) * 0.25f)
                else -> p.size * (0.72f + (1f - lifeNorm) * 0.92f)
            }
            sprayInstanceData[base + 4] = p.vx
            sprayInstanceData[base + 5] = p.vy
            sprayInstanceData[base + 6] = p.vz
            sprayInstanceData[base + 7] = when {
                p.isBubble -> -alpha
                p.isDroplet -> 2.0f + alpha
                else -> alpha
            }
            count++
        }
        if (count == 0) return

        sprayInstanceBuffer.clear()
        sprayInstanceBuffer.put(sprayInstanceData, 0, count * 8)
        sprayInstanceBuffer.position(0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, sprayInstanceVbo)
        GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, 0, count * 8 * 4, sprayInstanceBuffer)

        GLES30.glDepthMask(false)
        GLES30.glUseProgram(sprayBillboardProg)
        GLES30.glUniformMatrix4fv(uLoc(sprayBillboardProg, "uViewProj"), 1, false, camera.viewProjMatrix, 0)
        GLES30.glUniform3fv(uLoc(sprayBillboardProg, "uCamRight"), 1, camera.camRight, 0)
        GLES30.glUniform3fv(uLoc(sprayBillboardProg, "uCamUp"), 1, camera.camUp, 0)
        GLES30.glUniform3fv(uLoc(sprayBillboardProg, "uCamPos"), 1, camera.camPos, 0)
        GLES30.glUniform3fv(uLoc(sprayBillboardProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(uLoc(sprayBillboardProg, "uStormFactor"), stormFactor)
        GLES30.glUniform1f(uLoc(sprayBillboardProg, "uTime"), simTime)
        GLES30.glUniform1i(uLoc(sprayBillboardProg, "uHasDepth"), if (hasDepth) 1 else 0)
        GLES30.glUniform2f(uLoc(sprayBillboardProg, "uInvViewport"), 1f / viewportWidth, 1f / viewportHeight)
        GLES30.glUniform2f(uLoc(sprayBillboardProg, "uNearFar"), camera.nearPlane, camera.farPlane)
        if (hasDepth) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.sceneDepthTex)
            GLES30.glUniform1i(uLoc(sprayBillboardProg, "uSceneDepthTex"), 0)
        }

        GLES30.glBindVertexArray(quad.vao)
        GLES30.glDrawElementsInstanced(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0, count)
        GLES30.glBindVertexArray(0)
        GLES30.glDepthMask(true)
    }

    private fun drawRainStreaks(sunDir: FloatArray, params: SimulationParams) {
        if (!params.rainEnabled || camera.isUnderwater || particleProg == 0) return
        val activeRain = (rainCount * params.rainIntensity.coerceIn(0.2f, 1f)).toInt()
        if (activeRain <= 0) return

        val streakAlpha = 0.22f + params.rainIntensity.coerceIn(0f, 1f) * 0.16f
        for (i in 0 until activeRain) {
            val rBase = i * 3
            val base = i * 5
            weatherData[base] = rainPos[rBase]
            weatherData[base + 1] = rainPos[rBase + 1]
            weatherData[base + 2] = rainPos[rBase + 2]
            weatherData[base + 3] = 0.46f
            weatherData[base + 4] = streakAlpha
        }
        weatherBuffer.clear()
        weatherBuffer.put(weatherData, 0, activeRain * 5)
        weatherBuffer.position(0)

        val dayScale = 0.28f + 0.72f * ((sunDir[1] + 0.08f) / 0.22f).coerceIn(0f, 1f)
        GLES30.glDepthMask(false)
        GLES30.glUseProgram(particleProg)
        GLES30.glUniformMatrix4fv(uLoc(particleProg, "uViewProj"), 1, false, camera.viewProjMatrix, 0)
        GLES30.glUniform3f(uLoc(particleProg, "uColor"), 0.80f * dayScale, 0.90f * dayScale, 0.98f * dayScale)
        GLES30.glUniform1i(uLoc(particleProg, "uIsRain"), 1)
        GLES30.glBindVertexArray(weatherVao)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, weatherVbo)
        GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, 0, activeRain * 5 * 4, weatherBuffer)
        GLES30.glDrawArrays(GLES30.GL_POINTS, 0, activeRain)
        GLES30.glBindVertexArray(0)
        GLES30.glDepthMask(true)
    }

    private fun drawCrepuscularRaysPass(
        sunDir: FloatArray,
        stormFactor: Float,
        params: SimulationParams,
        hasDepth: Boolean
    ) {
        val quad = quadMesh ?: return
        val sunWorld = floatArrayOf(
            camera.camPos[0] + sunDir[0] * 80f,
            camera.camPos[1] + sunDir[1] * 80f,
            camera.camPos[2] + sunDir[2] * 80f,
            1f
        )
        Matrix.multiplyMV(sunClipVec, 0, camera.viewProjMatrix, 0, sunWorld, 0)
        if (sunClipVec[3] <= 0.01f) return

        val ndcX = sunClipVec[0] / sunClipVec[3]
        val ndcY = sunClipVec[1] / sunClipVec[3]
        val offDist = maxOf(kotlin.math.abs(ndcX) - 1.0f, kotlin.math.abs(ndcY) - 1.0f, 0f)
        val screenFade = (1f - offDist / 0.85f).coerceIn(0f, 1f)
        if (screenFade <= 0.01f) return

        val sunScreenX = ndcX * 0.5f + 0.5f
        val sunScreenY = ndcY * 0.5f + 0.5f
        val sunsetWarmth = (1f - ((sunDir[1] - 0.04f) / 0.30f).coerceIn(0f, 1f)) * (1f - stormFactor * 0.72f)

        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glDisable(GLES30.GL_BLEND)
        GLES30.glDepthMask(false)
        GLES30.glBindVertexArray(quad.vao)

        // Step 1: Radial volumetric shaft trace into quarter-res bloomFboB
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.bloomFboB)
        GLES30.glViewport(0, 0, targets.bloomWidth, targets.bloomHeight)
        GLES30.glUseProgram(crepuscularProg)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.mainColorTex)
        GLES30.glUniform1i(uLoc(crepuscularProg, "uMainColorTex"), 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, if (hasDepth) targets.sceneDepthTex else 0)
        GLES30.glUniform1i(uLoc(crepuscularProg, "uSceneDepthTex"), 1)
        GLES30.glUniform1i(uLoc(crepuscularProg, "uHasDepth"), if (hasDepth) 1 else 0)
        GLES30.glUniform2f(uLoc(crepuscularProg, "uSunScreenPos"), sunScreenX, sunScreenY)
        GLES30.glUniform1f(uLoc(crepuscularProg, "uSunInFront"), screenFade)
        GLES30.glUniform1f(uLoc(crepuscularProg, "uSunElev"), sunDir[1])
        GLES30.glUniform1f(uLoc(crepuscularProg, "uHaze"), params.atmosphereHaze)
        GLES30.glUniform1f(uLoc(crepuscularProg, "uCloudCoverage"), params.cloudCoverage)
        GLES30.glUniform1f(uLoc(crepuscularProg, "uStormFactor"), stormFactor)
        GLES30.glUniform3f(
            uLoc(crepuscularProg, "uRayTint"),
            1.0f,
            0.94f - sunsetWarmth * 0.24f,
            0.84f - sunsetWarmth * 0.44f
        )
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        // Step 2: Additively composite radial rays back into targets.mainFbo before HDR Bloom
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.mainFbo)
        GLES30.glViewport(0, 0, targets.mainWidth, targets.mainHeight)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_ONE, GLES30.GL_ONE)
        GLES30.glUseProgram(crepuscularAddProg)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.bloomTexB)
        GLES30.glUniform1i(uLoc(crepuscularAddProg, "uSourceTex"), 0)
        GLES30.glUniform1f(uLoc(crepuscularAddProg, "uIntensity"), 0.85f)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)
        GLES30.glBindVertexArray(0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glDepthMask(true)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
    }

    private fun drawBloomPass(sunDir: FloatArray, stormFactor: Float) {
        val quad = quadMesh ?: return
        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glDisable(GLES30.GL_BLEND)
        GLES30.glDepthMask(false)

        val dayF = ((sunDir[1] + 0.06f) / 0.20f).coerceIn(0f, 1f)
        val sunsetFactor = ((0.32f - sunDir[1].coerceAtLeast(-0.04f)) / 0.24f).coerceIn(0f, 1f) * dayF * (1f - stormFactor * 0.75f)
        val threshold = 0.78f - sunsetFactor * 0.08f
        val dayOrNightIntensity = if (sunDir[1] < -0.02f) 0.18f else (0.34f + sunsetFactor * 0.24f)
        val bloomIntensity = dayOrNightIntensity * (1f - stormFactor * 0.72f)

        GLES30.glBindVertexArray(quad.vao)

        // Step A: Quarter-res bright-pass extract -> bloomFboA
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.bloomFboA)
        GLES30.glViewport(0, 0, targets.bloomWidth, targets.bloomHeight)
        GLES30.glUseProgram(bloomExtractProg)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.mainColorTex)
        GLES30.glUniform1i(uLoc(bloomExtractProg, "uMainColorTex"), 0)
        GLES30.glUniform1f(uLoc(bloomExtractProg, "uThreshold"), threshold)
        GLES30.glUniform2f(uLoc(bloomExtractProg, "uTexelSize"), 1f / targets.mainWidth, 1f / targets.mainHeight)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        // Step B: Horizontal 9-tap Gaussian blur -> bloomFboB
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.bloomFboB)
        GLES30.glUseProgram(bloomBlurProg)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.bloomTexA)
        GLES30.glUniform1i(uLoc(bloomBlurProg, "uSourceTex"), 0)
        GLES30.glUniform2f(uLoc(bloomBlurProg, "uBlurStep"), 1.35f / targets.bloomWidth, 0f)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        // Step C: Vertical 9-tap Gaussian blur -> bloomFboA
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.bloomFboA)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.bloomTexB)
        GLES30.glUniform2f(uLoc(bloomBlurProg, "uBlurStep"), 0f, 1.35f / targets.bloomHeight)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        // Step D: Composite Full-Res Main Color + Sun-Glitter Bloom -> Default Display FBO 0
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glViewport(0, 0, viewportWidth, viewportHeight)
        GLES30.glUseProgram(bloomCompositeProg)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.mainColorTex)
        GLES30.glUniform1i(uLoc(bloomCompositeProg, "uMainColorTex"), 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.bloomTexA)
        GLES30.glUniform1i(uLoc(bloomCompositeProg, "uBloomTex"), 1)
        GLES30.glUniform1f(uLoc(bloomCompositeProg, "uBloomIntensity"), bloomIntensity)
        val tintR = if (dayF < 0.25f) 0.78f else 1.0f
        val tintG = if (dayF < 0.25f) 0.88f else (0.97f - sunsetFactor * 0.21f)
        val tintB = if (dayF < 0.25f) 1.0f else (0.90f - sunsetFactor * 0.44f)
        GLES30.glUniform3f(uLoc(bloomCompositeProg, "uBloomTint"), tintR, tintG, tintB)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        GLES30.glBindVertexArray(0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glDepthMask(true)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glEnable(GLES30.GL_BLEND)
    }

    private fun drawUnderwaterPost(sunDir: FloatArray, stormFactor: Float, params: SimulationParams) {
        val quad = quadMesh ?: return
        if (underwaterPostProg == 0) return

        // Project sun direction into screen UV space for authentic god-ray alignment
        val sunWorld = floatArrayOf(
            camera.camPos[0] + sunDir[0] * 40f,
            camera.camPos[1] + sunDir[1] * 40f,
            camera.camPos[2] + sunDir[2] * 40f,
            1f
        )
        Matrix.multiplyMV(sunClipVec, 0, camera.viewProjMatrix, 0, sunWorld, 0)
        val sunScreenX = if (sunClipVec[3] > 0.01f) ((sunClipVec[0] / sunClipVec[3]) * 0.5f + 0.5f).coerceIn(-0.2f, 1.2f) else 0.5f
        val sunScreenY = if (sunClipVec[3] > 0.01f) ((sunClipVec[1] / sunClipVec[3]) * 0.5f + 0.5f).coerceIn(0.65f, 1.35f) else 1.1f

        val isSplit = params.cameraViewMode == CameraViewMode.WATERLINE_SPLIT
        val splitLineY = (0.50f - (camera.camPos[1] - camera.localWaterY) * 0.55f).coerceIn(0.36f, 0.64f)
        val dayScale = 0.20f + 0.80f * ((sunDir[1] + 0.06f) / 0.20f).coerceIn(0f, 1f)

        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glDepthMask(false)
        GLES30.glUseProgram(underwaterPostProg)
        GLES30.glUniform1f(uLoc(underwaterPostProg, "uTime"), simTime)
        GLES30.glUniform1f(uLoc(underwaterPostProg, "uSubmergedAmount"), if (camera.isUnderwater) 1f else 0f)
        GLES30.glUniform1f(uLoc(underwaterPostProg, "uSplitLineY"), splitLineY)
        GLES30.glUniform1f(uLoc(underwaterPostProg, "uSplitActive"), if (isSplit) 1f else 0f)
        GLES30.glUniform1f(uLoc(underwaterPostProg, "uLensWetness"), camera.lensWetness)
        GLES30.glUniform1f(uLoc(underwaterPostProg, "uGodRaysIntensity"), params.godRaysIntensity * dayScale)
        GLES30.glUniform1f(uLoc(underwaterPostProg, "uWaterClarity"), params.waterClarity)
        GLES30.glUniform1f(uLoc(underwaterPostProg, "uStormFactor"), stormFactor)
        GLES30.glUniform2f(uLoc(underwaterPostProg, "uSunScreenPos"), sunScreenX, sunScreenY)

        // 3D world-space volumetric underwater raymarch uniforms
        GLES30.glUniformMatrix4fv(uLoc(underwaterPostProg, "uInvViewProj"), 1, false, camera.invViewProjMatrix, 0)
        GLES30.glUniform3fv(uLoc(underwaterPostProg, "uCamPos"), 1, camera.camPos, 0)
        GLES30.glUniform3fv(uLoc(underwaterPostProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(uLoc(underwaterPostProg, "uTileL0"), waterSurface.fftSpectrum.tileL0)
        GLES30.glUniform1i(uLoc(underwaterPostProg, "uRaySteps"), governor.effectiveTier.underwaterRaySteps)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex0)
        GLES30.glUniform1i(uLoc(underwaterPostProg, "uNormTex0"), 0)

        GLES30.glUniform1i(uLoc(underwaterPostProg, "uHasShadowMap"), if (hasActiveSunShadow) 1 else 0)
        if (hasActiveSunShadow) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.shadowDepthTex)
            GLES30.glUniform1i(uLoc(underwaterPostProg, "uShadowMap"), 1)
            GLES30.glUniformMatrix4fv(uLoc(underwaterPostProg, "uLightViewProj"), 1, false, lightViewProjMatrix, 0)
        }

        GLES30.glBindVertexArray(quad.vao)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)
        GLES30.glBindVertexArray(0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glDepthMask(true)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
    }

    private fun updateTelemetry(rawDt: Float, params: SimulationParams) {
        fpsAccumFrames++
        fpsAccumTime += rawDt
        telemetryTimer += rawDt
        if (fpsAccumTime >= 0.4f) {
            val instantFps = (fpsAccumFrames / fpsAccumTime).toInt().coerceIn(1, 120)
            smoothedFps = ((smoothedFps * 0.6f) + (instantFps * 0.4f)).toInt()
            fpsAccumFrames = 0
            fpsAccumTime = 0f
        }
        if (telemetryTimer >= 0.30f) {
            telemetryTimer = 0f
            val boat = if (params.mode == SimulationMode.PARTICLE_TANK) null else buoyancy.primaryBoat()
            val boatSpeedKt = if (boat != null) {
                hypot(boat.vx, boat.vz) * 1.94384f
            } else {
                0f
            }
            onTelemetry(
                EngineTelemetry(
                    fps = smoothedFps,
                    activeMode = params.mode,
                    qualityTier = governor.effectiveTier,
                    autoQualityEnabled = params.autoQualityEnabled,
                    cameraViewMode = params.cameraViewMode,
                    isUnderwater = camera.isUnderwater,
                    propCount = if (params.mode == SimulationMode.PARTICLE_TANK) 2 else buoyancy.bodies.size,
                    particleCount = if (params.mode == SimulationMode.PARTICLE_TANK) pbfSolver.activeCount else 0,
                    simTick = simTick,
                    hasBoat = boat != null,
                    activeVessel = boat?.vesselType ?: params.vesselType,
                    boatSpeedKnots = boatSpeedKt,
                    boatAnchored = boat?.anchored == true,
                    boatGrounded = boat?.isGrounded == true,
                    boatPlaning = boat != null && boat.planingFactor >= 0.48f && !boat.isAirborne && !boat.isGrounded && !boat.anchored,
                    boatAirborne = boat?.isAirborne == true,
                    cameraAltitudeMeters = camera.cameraAltitudeMeters,
                    shaderError = ShaderLibrary.lastError
                )
            )
        }
    }
}
