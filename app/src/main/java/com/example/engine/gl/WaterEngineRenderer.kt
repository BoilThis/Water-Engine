package com.example.engine.gl

import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import com.example.engine.model.CameraViewMode
import com.example.engine.model.EngineTelemetry
import com.example.engine.model.PropKind
import com.example.engine.model.QualityTier
import com.example.engine.model.SimulationMode
import com.example.engine.model.SimulationParams
import com.example.engine.model.SimulationPreset
import com.example.engine.model.WaterColorMode
import com.example.engine.physics.AdaptiveFrameGovernor
import com.example.engine.physics.BuoyancySolver
import com.example.engine.physics.FftOceanSpectrum
import com.example.engine.physics.PbfFluidSolver
import com.example.engine.physics.WaterSurfaceField
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.ConcurrentLinkedQueue
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.sin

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

private data class PalmPlacement(val x: Float, val z: Float, val scale: Float, val yawDeg: Float, val phase: Float)
private data class RockPlacement(val x: Float, val z: Float, val sx: Float, val sy: Float, val sz: Float, val yawDeg: Float)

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
    private var underwaterPostProg = 0
    private var sceneCopyProg = 0
    private var bloomExtractProg = 0
    private var bloomBlurProg = 0
    private var bloomCompositeProg = 0
    private var ssfrDepthProg = 0
    private var ssfrBlurProg = 0
    private var ssfrCompositeProg = 0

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
    private var boatHullMesh: GlMesh? = null
    private var boatCabinMesh: GlMesh? = null
    private var boatRailMesh: GlMesh? = null
    private var palmTrunkMesh: GlMesh? = null
    private var palmFrondsMesh: GlMesh? = null
    private var coastalRockMesh: GlMesh? = null
    private var tankWireMesh: GlMesh? = null

    // Multi-Cascade 2D FFT GPU textures (seamless GL_REPEAT + hardware mipmaps)
    private var fftDispTex0 = 0
    private var fftNormTex0 = 0
    private var fftNormTex1 = 0
    private var fftMicroTexA = 0
    private var fftMicroTexB = 0
    private var maxAnisotropy = 1f
    private val gpuFft = GpuButterflyFft()
    private var foamTex = 0
    private var wakeTex = 0
    private var clipOuter = 80f
    private val clipSnap = 2.2f

    // Dynamic GPU streaming buffers
    private var pbfInstanceVbo = 0
    private lateinit var pbfInstanceBuffer: FloatBuffer

    private var sprayInstanceVbo = 0
    private val sprayInstanceData = FloatArray(BuoyancySolver.MAX_SPRAY * 8)
    private lateinit var sprayInstanceBuffer: FloatBuffer

    private var weatherVao = 0
    private var weatherVbo = 0
    private val maxWeatherPts = 420
    private val weatherData = FloatArray(maxWeatherPts * 5)
    private lateinit var weatherBuffer: FloatBuffer

    // Rain state
    private val rainCount = 150
    private val rainPos = FloatArray(rainCount * 3)
    private var rainRippleTimer = 0f

    // Tropical cove scenic palms & coastal volcanic boulders
    private val covePalms = listOf(
        PalmPlacement(-3.2f, -15.4f, 1.05f, 22f, 0.3f),
        PalmPlacement(0.4f, -16.2f, 1.18f, 145f, 1.4f),
        PalmPlacement(4.6f, -15.0f, 0.96f, 235f, 2.7f),
        PalmPlacement(-6.8f, -14.1f, 0.92f, 310f, 3.9f),
        PalmPlacement(7.2f, -13.6f, 0.88f, 68f, 5.1f),
        PalmPlacement(-11.0f, -10.2f, 0.84f, 118f, 0.9f),
        PalmPlacement(11.1f, -9.6f, 0.86f, 260f, 4.4f)
    )

    private val coveRocks = listOf(
        RockPlacement(-9.8f, -7.8f, 1.45f, 0.92f, 1.25f, 18f),
        RockPlacement(-12.4f, -8.8f, 1.85f, 1.15f, 1.50f, 74f),
        RockPlacement(9.9f, -7.4f, 1.55f, 0.98f, 1.35f, 142f),
        RockPlacement(12.6f, -8.4f, 1.95f, 1.22f, 1.55f, 210f),
        RockPlacement(-5.4f, -12.6f, 1.15f, 0.72f, 1.05f, 45f),
        RockPlacement(5.8f, -12.2f, 1.25f, 0.78f, 1.10f, 300f)
    )
    private val rockPrevWaveY = FloatArray(6)
    private val rockSplashCooldown = FloatArray(6)

    // Reusable matrices
    private val modelMatrix = FloatArray(16)
    private val tempMatrix = FloatArray(16)
    private val invProjMatrix = FloatArray(16)
    private val invViewMatrix = FloatArray(16)
    private val sunClipVec = FloatArray(4)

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

    fun enqueue(cmd: EngineCommand) {
        commands.add(cmd)
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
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

        underwaterPostProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.UNDERWATER_POST_FRAG, "UnderwaterPost")
        sceneCopyProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.SCENE_COPY_FRAG, "SceneCopy")
        bloomExtractProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.BLOOM_EXTRACT_FRAG, "BloomExtract")
        bloomBlurProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.BLOOM_BLUR_FRAG, "BloomBlur")
        bloomCompositeProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.BLOOM_COMPOSITE_FRAG, "BloomComposite")
        ssfrDepthProg = ShaderLibrary.compileProgram(FluidPostShaders.SSFR_DEPTH_VERT, FluidPostShaders.SSFR_DEPTH_FRAG, "SsfrDepth")
        ssfrBlurProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.SSFR_BLUR_FRAG, "SsfrBlur")
        ssfrCompositeProg = ShaderLibrary.compileProgram(FluidPostShaders.POST_QUAD_VERT, FluidPostShaders.SSFR_COMPOSITE_FRAG, "SsfrComposite")

        quadMesh = MeshBuilder.createFullscreenQuad()
        ssfrBillboardMesh = MeshBuilder.createFullscreenQuad()
        sprayQuadMesh = MeshBuilder.createFullscreenQuad()
        cubeMesh = MeshBuilder.createUnitCube()
        sphereMesh = MeshBuilder.createSphere(stacks = 9, slices = 12)
        cylinderMesh = MeshBuilder.createCylinder(segments = 12)
        buoyMesh = MeshBuilder.createBuoyMesh()
        boatHullMesh = MeshBuilder.createBoatHull()
        boatCabinMesh = MeshBuilder.createBoatCabin()
        boatRailMesh = MeshBuilder.createBoatRailMesh()
        palmTrunkMesh = MeshBuilder.createPalmTrunkMesh()
        palmFrondsMesh = MeshBuilder.createPalmFrondsMesh()
        coastalRockMesh = MeshBuilder.createCoastalRockMesh()
        tankWireMesh = MeshBuilder.createTankWireframe()

        initInstancedPbfVbo()
        initInstancedSprayVbo()
        initWeatherBuffer()
        initRainDrops()
        initFftTextures()
        initWorldFieldTextures()

        val initial = latestParams
        governor.reset(initial.qualityTier)
        rebuildTerrainAndWaterMeshes(governor.effectiveTier, initial.mode)
        waterSurface.stepFftSpectrum(simTime, initial, 0.016f)
        uploadFftTextures(forceMicro = true)
        buoyancy.resetForMode(initial.mode, initial.boatAutopilot)
        pbfSolver.reset(initial.activePreset, governor.effectiveTier.pbfParticleCount)
        camera.applyViewMode(initial.cameraViewMode, initial.mode, immediate = true)

        appliedMode = initial.mode
        appliedEffectiveQuality = governor.effectiveTier
        appliedPreset = initial.activePreset
        appliedCamView = initial.cameraViewMode
        lastFrameNanos = System.nanoTime()
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewportWidth = width.coerceAtLeast(1)
        viewportHeight = height.coerceAtLeast(1)
        GLES30.glViewport(0, 0, viewportWidth, viewportHeight)
        camera.setViewport(viewportWidth, viewportHeight)
        targets.ensureSceneTarget(viewportWidth, viewportHeight, governor.fboScale)
        targets.ensureReflectionTarget(viewportWidth, viewportHeight, governor.fboScale)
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
            targets.ensureSceneTarget(viewportWidth, viewportHeight, governor.fboScale)
            targets.ensureReflectionTarget(viewportWidth, viewportHeight, governor.fboScale)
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
        } else {
            waterSurface.stepFftSpectrum(simTime, params, scaledDt)
            uploadFftTextures(forceMicro = false)
            if (gpuFft.ready) {
                val fft = waterSurface.fftSpectrum
                gpuFft.transform(fft.packedHeightRe, fft.packedHeightIm)
            }
            val camX = camera.camPos[0]
            val camZ = camera.camPos[2]
            if (!params.paused) {
                buoyancy.step(scaledDt, simTime, params, waterSurface)
                waterSurface.wakeField.recenter(camX, camZ)
                for (body in buoyancy.bodies) {
                    waterSurface.stampWake(body.x, body.z, body.vx, body.vz, body.yaw, scaledDt)
                }
                waterSurface.stepWakeDrift(scaledDt, params)
                stepCoastalRockSplashes(scaledDt, params)
                stepRain(scaledDt, params)
                waterSurface.syncRippleUniforms()
                waterSurface.syncWakeUniforms()
            }
            camera.update(dt, simTime, params, waterSurface)
            waterSurface.stepSurfaceFields(scaledDt, camera.camPos[0], camera.camPos[2], params)
            uploadWorldFieldTextures()
        }

        if (params.mode == SimulationMode.PARTICLE_TANK) {
            camera.update(dt, simTime, params, waterSurface)
        }

        val sunDir = computeSunDir(params.sunElevationDeg, params.sunAzimuthDeg)
        val stormFactor = computeStormFactor(params)

        if (params.mode == SimulationMode.PARTICLE_TANK) {
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
            GLES30.glViewport(0, 0, viewportWidth, viewportHeight)
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
            drawSky(sunDir, stormFactor, params, camera.invViewProjMatrix, camera.camPos)
            drawParticleTankScene(sunDir, stormFactor, params)
        } else {
            val useRefractionPass = targets.sceneReady && sceneCopyProg != 0 && !camera.isUnderwater
            val usePlanarRefl = targets.reflReady && !camera.isUnderwater
            val useBloom = governor.effectiveTier != QualityTier.LOW &&
                targets.mainReady && targets.bloomReady &&
                bloomExtractProg != 0 && bloomBlurProg != 0 && bloomCompositeProg != 0

            // Pass 1: Half-Res Mirrored Planar Reflection FBO (Sky, Cliffs, Swaying Palms, Rocks & Patrol Cruiser)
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

            // Pass 3: Main Composite Target (targets.mainFbo when HDR Bloom active, else Default FBO 0)
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, if (useBloom) targets.mainFbo else 0)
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

            // Sunlit volumetric spray plumes, 3D rising underwater bubbles, rain & underwater sun shafts
            drawVolumetricSprayAndBubbles(sunDir, stormFactor, params, hasDepth = useRefractionPass)
            drawRainStreaks(params)
            if (camera.isUnderwater || params.cameraViewMode == CameraViewMode.WATERLINE_SPLIT || camera.lensWetness > 0.01f) {
                drawUnderwaterPost(sunDir, stormFactor, params)
            }

            // Pass 4: Quarter-Res Separable HDR Sun-Glitter Bloom -> Default FBO 0
            if (useBloom) {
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
        drawSeabed(sunDir, stormFactor, params, viewProj, camPos, clipMode, cameraUnderwater)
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
                buoyancy.resetForMode(params.mode, params.boatAutopilot)
            }
        } else if (presetChanged) {
            if (params.mode == SimulationMode.PARTICLE_TANK) {
                pbfSolver.reset(params.activePreset, effectiveTier.pbfParticleCount)
            } else {
                waterSurface.clearRipples()
                buoyancy.resetForMode(params.mode, params.boatAutopilot)
            }
        } else if (qualityChanged && params.mode == SimulationMode.PARTICLE_TANK) {
            pbfSolver.reset(params.activePreset, effectiveTier.pbfParticleCount)
        }

        if (!modeChanged && camViewChanged) {
            camera.applyViewMode(params.cameraViewMode, params.mode, immediate = false)
        }

        appliedMode = params.mode
        appliedEffectiveQuality = effectiveTier
        appliedPreset = params.activePreset
        appliedCamView = params.cameraViewMode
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
                        buoyancy.resetForMode(params.mode, params.boatAutopilot)
                    }
                    camera.applyViewMode(params.cameraViewMode, params.mode, immediate = false)
                }
                is EngineCommand.SpawnProp -> {
                    if (params.mode != SimulationMode.PARTICLE_TANK) {
                        val centerZ = if (params.mode == SimulationMode.COASTAL_SHORE) 2.2f else 0f
                        val sx = (nextRand() - 0.5f) * 8.5f
                        val sz = centerZ + (nextRand() - 0.5f) * 6.5f
                        buoyancy.spawnBody(cmd.kind, sx, sz, dropHeight = 4.6f)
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
                            waterSurface.injectRipple(hit[0], hit[2], simTime, amplitude = 0.24f)
                            if (params.sprayEnabled) {
                                buoyancy.emitSplashBurst(hit[0], 0.2f, hit[2], count = 6, strength = 1.9f)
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

        val texIds = IntArray(5)
        GLES30.glGenTextures(5, texIds, 0)
        fftDispTex0 = texIds[0]
        fftNormTex0 = texIds[1]
        fftNormTex1 = texIds[2]
        fftMicroTexA = texIds[3]
        fftMicroTexB = texIds[4]

        configureFftTexture(fftDispTex0, FftOceanSpectrum.N, useMipmaps = false)
        configureFftTexture(fftNormTex0, FftOceanSpectrum.N, useMipmaps = true)
        configureFftTexture(fftNormTex1, FftOceanSpectrum.N, useMipmaps = true)
        configureFftTexture(fftMicroTexA, FftOceanSpectrum.MICRO_N, useMipmaps = true)
        configureFftTexture(fftMicroTexB, FftOceanSpectrum.MICRO_N, useMipmaps = true)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, 0)
    }

    private fun initWorldFieldTextures() {
        if (foamTex != 0 || wakeTex != 0) {
            GLES30.glDeleteTextures(2, intArrayOf(foamTex, wakeTex), 0)
            foamTex = 0
            wakeTex = 0
        }
        val ids = IntArray(2)
        GLES30.glGenTextures(2, ids, 0)
        foamTex = ids[0]
        wakeTex = ids[1]
        allocFieldTexture(foamTex, waterSurface.foamField.resolution)
        allocFieldTexture(wakeTex, waterSurface.wakeField.resolution)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, 0)
        gpuFft.init()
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
        val wx = cos(windRad) * params.windSpeed * 0.25f
        val wz = sin(windRad) * params.windSpeed * 0.25f

        for (i in 0 until rainCount) {
            val base = i * 3
            rainPos[base] += wx * dt
            rainPos[base + 1] -= (14.5f + params.rainIntensity * 7.5f) * dt
            rainPos[base + 2] += wz * dt
            if (rainPos[base + 1] < 0f) {
                rainPos[base] = (nextRand() - 0.5f) * 28f
                rainPos[base + 1] = 10f + nextRand() * 6f
                rainPos[base + 2] = (nextRand() - 0.5f) * 28f
            }
        }

        rainRippleTimer += dt
        val interval = (0.14f - params.rainIntensity * 0.09f).coerceAtLeast(0.035f)
        if (rainRippleTimer >= interval) {
            rainRippleTimer = 0f
            val rx = (nextRand() - 0.5f) * 18f
            val rz = (nextRand() - 0.5f) * 18f
            waterSurface.injectRipple(rx, rz, simTime, amplitude = 0.045f + params.rainIntensity * 0.04f)
        }
    }

    /**
     * Triggers billowing coastal boulder wave-impact spray plumes & surge ripples whenever
     * an incoming FFT wave crest slams against a coastal headland rock in Coastal Shore mode.
     */
    private fun stepCoastalRockSplashes(dt: Float, params: SimulationParams) {
        if (params.mode != SimulationMode.COASTAL_SHORE || !params.sprayEnabled || dt <= 0.0001f) return
        val energy = (params.waveHeight * 0.65f + params.windSpeed * 0.04f).coerceIn(0.35f, 2.2f)
        for (i in coveRocks.indices) {
            rockSplashCooldown[i] = (rockSplashCooldown[i] - dt).coerceAtLeast(0f)
            val r = coveRocks[i]
            val wave = waterSurface.sampleWater(r.x, r.z, simTime, params)
            val prevY = rockPrevWaveY[i]
            rockPrevWaveY[i] = wave.height
            val riseRate = (wave.height - prevY) / dt

            // Emit directional billowing plume when wave rises steeply or peaks around boulder base
            if (rockSplashCooldown[i] <= 0f && (riseRate > 0.34f && wave.height > 0.04f || wave.height > 0.24f)) {
                val toShoreX = 0f - r.x
                val toShoreZ = -15.5f - r.z
                val invLen = 1f / hypot(toShoreX, toShoreZ).coerceAtLeast(0.01f)
                val dirX = toShoreX * invLen
                val dirZ = toShoreZ * invLen

                val burstCount = (8 + (energy * 7f).toInt()).coerceIn(8, 22)
                val burstStrength = (1.65f + riseRate * 0.85f + energy * 0.72f).coerceIn(1.6f, 4.4f)
                buoyancy.emitDirectionalPlume(
                    x = r.x - dirX * (r.sx * 0.45f),
                    y = wave.height + 0.22f,
                    z = r.z - dirZ * (r.sz * 0.45f),
                    dirX = dirX,
                    dirZ = dirZ,
                    count = burstCount,
                    strength = burstStrength
                )
                buoyancy.emitUnderwaterBubbles(
                    x = r.x - dirX * (r.sx * 0.55f),
                    y = wave.height - 0.35f,
                    z = r.z - dirZ * (r.sz * 0.55f),
                    count = 5
                )
                waterSurface.injectRipple(
                    r.x - dirX * (r.sx * 0.6f),
                    r.z - dirZ * (r.sz * 0.6f),
                    simTime,
                    amplitude = (0.10f + energy * 0.05f).coerceAtMost(0.20f)
                )
                rockSplashCooldown[i] = (0.62f + nextRand() * 0.75f) / energy.coerceAtLeast(0.6f)
            }
        }
    }

    private fun rebuildTerrainAndWaterMeshes(quality: QualityTier, mode: SimulationMode) {
        waterMesh?.destroy()
        seabedMesh?.destroy()
        val rings = when (quality) {
            QualityTier.LOW -> 4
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
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(skyProg, "uInvViewProj"), 1, false, invViewProj, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(skyProg, "uCamPos"), 1, camPos, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(skyProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(skyProg, "uTime"), simTime)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(skyProg, "uStormFactor"), stormFactor)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(skyProg, "uCloudCoverage"), params.cloudCoverage)

        GLES30.glBindVertexArray(quad.vao)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)
        GLES30.glBindVertexArray(0)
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
        GLES30.glUniform1i(GLES30.glGetUniformLocation(sceneCopyProg, "uSceneColorTex"), 0)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.sceneDepthTex)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(sceneCopyProg, "uSceneDepthTex"), 1)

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
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(seabedProg, "uViewProj"), 1, false, viewProj, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(seabedProg, "uCamPos"), 1, camPos, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(seabedProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(seabedProg, "uTime"), simTime)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(seabedProg, "uStormFactor"), stormFactor)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(seabedProg, "uCausticIntensity"), params.causticIntensity)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(seabedProg, "uWaterClarity"), params.waterClarity)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(seabedProg, "uClipMode"), clipMode)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(seabedProg, "uCameraUnderwater"), if (cameraUnderwater) 1 else 0)
        GLES30.glUniform4fv(GLES30.glGetUniformLocation(seabedProg, "uShadowCasters"), BuoyancySolver.MAX_SHADOW_CASTERS, buoyancy.shadowCasters, 0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(seabedProg, "uShadowCount"), buoyancy.shadowCasterCount)

        // Bind live FFT swell normal map so seafloor chromatic caustics warp with overhead waves
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(seabedProg, "uNormTex0"), 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(seabedProg, "uTileL0"), waterSurface.fftSpectrum.tileL0)

        GLES30.glBindVertexArray(mesh.vao)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, mesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)
        GLES30.glBindVertexArray(0)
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
        val trunk = palmTrunkMesh
        val fronds = palmFrondsMesh
        val rock = coastalRockMesh
        val windRad = Math.toRadians(params.windDirectionDeg.toDouble()).toFloat()

        // 1. Wind-swaying coconut palm trees along the crescent island ridges
        if (trunk != null && fronds != null && foliageProg != 0) {
            GLES30.glUseProgram(foliageProg)
            GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(foliageProg, "uViewProj"), 1, false, viewProj, 0)
            GLES30.glUniform3fv(GLES30.glGetUniformLocation(foliageProg, "uCamPos"), 1, camPos, 0)
            GLES30.glUniform3fv(GLES30.glGetUniformLocation(foliageProg, "uSunDir"), 1, sunDir, 0)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(foliageProg, "uTime"), simTime)
            GLES30.glUniform2f(GLES30.glGetUniformLocation(foliageProg, "uWindDir"), cos(windRad), sin(windRad))
            GLES30.glUniform1f(GLES30.glGetUniformLocation(foliageProg, "uWindSpeed"), params.windSpeed)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(foliageProg, "uStormFactor"), stormFactor)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(foliageProg, "uClipMode"), clipMode)

            val locModel = GLES30.glGetUniformLocation(foliageProg, "uModel")
            val locPhase = GLES30.glGetUniformLocation(foliageProg, "uPhaseOffset")
            val locBase = GLES30.glGetUniformLocation(foliageProg, "uBaseColor")
            val locTip = GLES30.glGetUniformLocation(foliageProg, "uTipColor")
            val locFrond = GLES30.glGetUniformLocation(foliageProg, "uIsFrond")

            for (palm in covePalms) {
                val groundY = waterSurface.getSeabedHeight(palm.x, palm.z, SimulationMode.COASTAL_SHORE)
                if (groundY < 0.25f) continue

                Matrix.setIdentityM(modelMatrix, 0)
                Matrix.translateM(modelMatrix, 0, palm.x, groundY - 0.14f, palm.z)
                Matrix.rotateM(modelMatrix, 0, palm.yawDeg, 0f, 1f, 0f)
                Matrix.scaleM(modelMatrix, 0, palm.scale, palm.scale, palm.scale)

                GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                GLES30.glUniform1f(locPhase, palm.phase)

                // Trunk
                GLES30.glUniform3f(locBase, 0.34f, 0.24f, 0.15f)
                GLES30.glUniform3f(locTip, 0.48f, 0.36f, 0.22f)
                GLES30.glUniform1i(locFrond, 0)
                GLES30.glBindVertexArray(trunk.vao)
                GLES30.glDrawElements(GLES30.GL_TRIANGLES, trunk.indexCount, GLES30.GL_UNSIGNED_INT, 0)

                // Sun-transmissive 11-frond emerald canopy
                GLES30.glUniform3f(locBase, 0.14f, 0.40f, 0.14f)
                GLES30.glUniform3f(locTip, 0.32f, 0.62f, 0.18f)
                GLES30.glUniform1i(locFrond, 1)
                GLES30.glBindVertexArray(fronds.vao)
                GLES30.glDrawElements(GLES30.GL_TRIANGLES, fronds.indexCount, GLES30.GL_UNSIGNED_INT, 0)
            }
            GLES30.glBindVertexArray(0)
        }

        // 2. Stratified volcanic basalt boulders anchoring the coastal headlands
        if (rock != null && solidProg != 0) {
            GLES30.glUseProgram(solidProg)
            GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(solidProg, "uViewProj"), 1, false, viewProj, 0)
            GLES30.glUniform3fv(GLES30.glGetUniformLocation(solidProg, "uCamPos"), 1, camPos, 0)
            GLES30.glUniform3fv(GLES30.glGetUniformLocation(solidProg, "uSunDir"), 1, sunDir, 0)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uTime"), simTime)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uStormFactor"), stormFactor)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(solidProg, "uClipMode"), clipMode)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(solidProg, "uCameraUnderwater"), if (cameraUnderwater) 1 else 0)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uCausticIntensity"), params.causticIntensity)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uWaterClarity"), params.waterClarity)
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex0)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(solidProg, "uNormTex0"), 0)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uTileL0"), waterSurface.fftSpectrum.tileL0)

            val locModel = GLES30.glGetUniformLocation(solidProg, "uModel")
            val locColor = GLES30.glGetUniformLocation(solidProg, "uColor")
            val locAccent = GLES30.glGetUniformLocation(solidProg, "uAccentColor")
            val locPattern = GLES30.glGetUniformLocation(solidProg, "uPatternType")

            GLES30.glUniform4f(locColor, 0.44f, 0.43f, 0.40f, 1f)
            GLES30.glUniform3f(locAccent, 0.22f, 0.42f, 0.19f)
            GLES30.glUniform1i(locPattern, 6)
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
            GLES30.glBindVertexArray(0)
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
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(waterProg, "uViewProj"), 1, false, camera.viewProjMatrix, 0)
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(waterProg, "uReflViewProj"), 1, false, camera.reflViewProjMatrix, 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(waterProg, "uTime"), simTime)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uMode"), modeInt)
        GLES30.glUniform3f(
            GLES30.glGetUniformLocation(waterProg, "uTileLengths"),
            waterSurface.fftSpectrum.tileL0,
            waterSurface.fftSpectrum.tileL1,
            waterSurface.fftSpectrum.tileL2
        )
        val originX = floor(camera.camPos[0] / clipSnap) * clipSnap
        val originZ = floor(camera.camPos[2] / clipSnap) * clipSnap
        GLES30.glUniform2f(GLES30.glGetUniformLocation(waterProg, "uClipOrigin"), originX, originZ)
        GLES30.glUniform2f(
            GLES30.glGetUniformLocation(waterProg, "uFarFade"),
            clipOuter * 0.55f,
            clipOuter * 0.92f
        )

        // Bind 5 Multi-Cascade JONSWAP 2D FFT textures
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftDispTex0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uDispTex0"), 0)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uNormTex0"), 1)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE2)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex1)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uNormTex1"), 2)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE3)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftMicroTexA)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uMicroTexA"), 3)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE4)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftMicroTexB)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uMicroTexB"), 4)

        // Bind Water Pro v4.5 Screen-Space Refraction Color, 24-Bit Depth & Planar Reflection textures
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uHasSceneRefraction"), if (hasSceneRefraction) 1 else 0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uHasPlanarRefl"), if (hasPlanarRefl) 1 else 0)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(waterProg, "uInvViewport"), 1f / viewportWidth, 1f / viewportHeight)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(waterProg, "uNearFar"), OrbitCamera.NEAR_PLANE, OrbitCamera.FAR_PLANE)
        if (hasSceneRefraction) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE5)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.sceneColorTex)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uSceneColorTex"), 5)

            GLES30.glActiveTexture(GLES30.GL_TEXTURE6)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.sceneDepthTex)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uSceneDepthTex"), 6)
        }
        if (hasPlanarRefl) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE7)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.reflColorTex)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uReflTex"), 7)
        }

        val foam = waterSurface.foamField
        val wake = waterSurface.wakeField
        GLES30.glActiveTexture(GLES30.GL_TEXTURE8)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, foamTex)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uFoamTex"), 8)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE9)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, wakeTex)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uWakeTex"), 9)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE10)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, if (gpuFft.ready) gpuFft.heightTex else fftDispTex0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uGpuHeightTex"), 10)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uUseGpuHeight"), if (gpuFft.ready) 1 else 0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uUseWorldFields"), if (foamTex != 0) 1 else 0)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(waterProg, "uFoamOrigin"), foam.originX, foam.originZ)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(waterProg, "uWakeOrigin"), wake.originX, wake.originZ)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(waterProg, "uFoamWorldSize"), foam.worldSize)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(waterProg, "uWakeWorldSize"), wake.worldSize)
        val jerlov = params.colorMode == WaterColorMode.JERLOV
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uColorMode"), if (jerlov) 1 else 0)
        GLES30.glUniform3f(
            GLES30.glGetUniformLocation(waterProg, "uJerlovAbsorb"),
            params.jerlov.absorbR,
            params.jerlov.absorbG,
            params.jerlov.absorbB
        )
        val ssrSteps = when {
            !params.ssrEnabled -> 0
            !hasSceneRefraction -> 0
            camera.isUnderwater -> 0
            governor.effectiveTier == QualityTier.LOW -> 0
            governor.effectiveTier == QualityTier.MEDIUM -> 12
            else -> 24
        }
        GLES30.glUniform1i(GLES30.glGetUniformLocation(waterProg, "uSsrSteps"), ssrSteps)

        GLES30.glUniform4fv(GLES30.glGetUniformLocation(waterProg, "uRipples"), WaterSurfaceField.MAX_RIPPLES, waterSurface.rippleUniforms, 0)
        GLES30.glUniform4fv(GLES30.glGetUniformLocation(waterProg, "uWakePoints"), WaterSurfaceField.MAX_WAKE_NODES, waterSurface.wakePointUniforms, 0)
        GLES30.glUniform4fv(GLES30.glGetUniformLocation(waterProg, "uWakeDirs"), WaterSurfaceField.MAX_WAKE_NODES, waterSurface.wakeDirUniforms, 0)

        GLES30.glUniform3fv(GLES30.glGetUniformLocation(waterProg, "uCamPos"), 1, camera.camPos, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(waterProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(waterProg, "uStormFactor"), stormFactor)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(waterProg, "uCloudCoverage"), params.cloudCoverage)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(waterProg, "uFresnelStrength"), params.fresnelStrength)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(waterProg, "uFoamThreshold"), params.foamThreshold)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(waterProg, "uSubsurfaceIntensity"), params.subsurfaceIntensity)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(waterProg, "uCausticIntensity"), params.causticIntensity)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(waterProg, "uWaterClarity"), params.waterClarity)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(waterProg, "uSurfaceDetail"), params.surfaceDetail)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(waterProg, "uWindDir"), cos(windRad), sin(windRad))
        GLES30.glUniform1f(GLES30.glGetUniformLocation(waterProg, "uWindSpeed"), params.windSpeed)

        GLES30.glBindVertexArray(mesh.vao)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, mesh.indexCount, GLES30.GL_UNSIGNED_INT, 0)
        GLES30.glBindVertexArray(0)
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
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(solidProg, "uViewProj"), 1, false, viewProj, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(solidProg, "uCamPos"), 1, camPos, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(solidProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uTime"), simTime)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uStormFactor"), stormFactor)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(solidProg, "uClipMode"), clipMode)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(solidProg, "uCameraUnderwater"), if (cameraUnderwater) 1 else 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uCausticIntensity"), params.causticIntensity)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uWaterClarity"), params.waterClarity)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fftNormTex0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(solidProg, "uNormTex0"), 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uTileL0"), waterSurface.fftSpectrum.tileL0)

        val locModel = GLES30.glGetUniformLocation(solidProg, "uModel")
        val locColor = GLES30.glGetUniformLocation(solidProg, "uColor")
        val locAccent = GLES30.glGetUniformLocation(solidProg, "uAccentColor")
        val locPattern = GLES30.glGetUniformLocation(solidProg, "uPatternType")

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
                    val hull = boatHullMesh ?: continue
                    val cabin = boatCabinMesh ?: continue
                    val cube = cubeMesh ?: continue
                    val cyl = cylinderMesh ?: continue
                    val sphere = sphereMesh ?: continue

                    // 1. Flared-bow patrol cruiser hull with navy boot-stripe & teak foredeck
                    GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                    GLES30.glUniform4f(locColor, 0.95f, 0.97f, 0.99f, 1f)
                    GLES30.glUniform3f(locAccent, 0.08f, 0.34f, 0.56f)
                    GLES30.glUniform1i(locPattern, 3)
                    GLES30.glBindVertexArray(hull.vao)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, hull.indexCount, GLES30.GL_UNSIGNED_INT, 0)

                    // 2. Sloped panoramic glass wheelhouse pilot cabin
                    Matrix.translateM(tempMatrix, 0, modelMatrix, 0, 0f, 0.46f, -0.05f)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, tempMatrix, 0)
                    GLES30.glUniform4f(locColor, 0.93f, 0.95f, 0.97f, 1f)
                    GLES30.glUniform1i(locPattern, 5)
                    GLES30.glBindVertexArray(cabin.vao)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, cabin.indexCount, GLES30.GL_UNSIGNED_INT, 0)

                    // 3. Visor sun-roof overhang & radar arch mast
                    Matrix.translateM(tempMatrix, 0, modelMatrix, 0, 0f, 1.04f, -0.14f)
                    Matrix.scaleM(tempMatrix, 0, 1.02f, 0.08f, 1.14f)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, tempMatrix, 0)
                    GLES30.glUniform4f(locColor, 0.95f, 0.56f, 0.14f, 1f)
                    GLES30.glUniform1i(locPattern, 0)
                    GLES30.glBindVertexArray(cube.vao)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, cube.indexCount, GLES30.GL_UNSIGNED_INT, 0)

                    // Mast pole + radar dome
                    Matrix.translateM(tempMatrix, 0, modelMatrix, 0, 0f, 1.38f, -0.22f)
                    Matrix.scaleM(tempMatrix, 0, 0.07f, 0.62f, 0.07f)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, tempMatrix, 0)
                    GLES30.glUniform4f(locColor, 0.85f, 0.90f, 0.94f, 1f)
                    GLES30.glBindVertexArray(cyl.vao)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, cyl.indexCount, GLES30.GL_UNSIGNED_INT, 0)

                    Matrix.translateM(tempMatrix, 0, modelMatrix, 0, 0f, 1.54f, -0.20f)
                    Matrix.scaleM(tempMatrix, 0, 0.36f, 0.12f, 0.36f)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, tempMatrix, 0)
                    GLES30.glUniform4f(locColor, 0.96f, 0.98f, 1.0f, 1f)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, cyl.indexCount, GLES30.GL_UNSIGNED_INT, 0)

                    // 4. Twin outboard engines on stern transom
                    GLES30.glBindVertexArray(cube.vao)
                    for (side in floatArrayOf(-0.28f, 0.28f)) {
                        Matrix.translateM(tempMatrix, 0, modelMatrix, 0, side, 0.36f, -1.82f)
                        Matrix.scaleM(tempMatrix, 0, 0.20f, 0.44f, 0.28f)
                        GLES30.glUniformMatrix4fv(locModel, 1, false, tempMatrix, 0)
                        GLES30.glUniform4f(locColor, 0.14f, 0.18f, 0.24f, 1f)
                        GLES30.glDrawElements(GLES30.GL_TRIANGLES, cube.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                    }

                    // 5. Port (red) and Starboard (green) marine navigation lights
                    GLES30.glBindVertexArray(sphere.vao)
                    GLES30.glUniform1i(locPattern, 7)
                    // Port red
                    Matrix.translateM(tempMatrix, 0, modelMatrix, 0, -0.50f, 1.02f, 0.26f)
                    Matrix.scaleM(tempMatrix, 0, 0.065f, 0.065f, 0.065f)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, tempMatrix, 0)
                    GLES30.glUniform4f(locColor, 1.0f, 0.18f, 0.14f, 1f)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, sphere.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                    // Starboard green
                    Matrix.translateM(tempMatrix, 0, modelMatrix, 0, 0.50f, 1.02f, 0.26f)
                    Matrix.scaleM(tempMatrix, 0, 0.065f, 0.065f, 0.065f)
                    GLES30.glUniformMatrix4fv(locModel, 1, false, tempMatrix, 0)
                    GLES30.glUniform4f(locColor, 0.18f, 1.0f, 0.42f, 1f)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, sphere.indexCount, GLES30.GL_UNSIGNED_INT, 0)

                    // 6. Brushed stainless-steel bow pulpit & foredeck stanchions
                    boatRailMesh?.let { rails ->
                        GLES30.glUniformMatrix4fv(locModel, 1, false, modelMatrix, 0)
                        GLES30.glUniform4f(locColor, 0.86f, 0.90f, 0.95f, 1f)
                        GLES30.glUniform1i(locPattern, 0)
                        GLES30.glLineWidth(2.4f)
                        GLES30.glBindVertexArray(rails.vao)
                        GLES30.glDrawElements(GLES30.GL_LINES, rails.indexCount, GLES30.GL_UNSIGNED_INT, 0)
                    }
                }
            }
        }
        GLES30.glBindVertexArray(0)
    }

    private fun drawParticleTankScene(sunDir: FloatArray, stormFactor: Float, params: SimulationParams) {
        val cube = cubeMesh ?: return
        val sphere = sphereMesh ?: return
        val wire = tankWireMesh ?: return

        GLES30.glUseProgram(solidProg)
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(solidProg, "uViewProj"), 1, false, camera.viewProjMatrix, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(solidProg, "uCamPos"), 1, camera.camPos, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(solidProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uTime"), simTime)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uStormFactor"), stormFactor)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(solidProg, "uClipMode"), 0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(solidProg, "uCameraUnderwater"), 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uCausticIntensity"), 0f)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uWaterClarity"), 1f)

        val locModel = GLES30.glGetUniformLocation(solidProg, "uModel")
        val locColor = GLES30.glGetUniformLocation(solidProg, "uColor")
        val locAccent = GLES30.glGetUniformLocation(solidProg, "uAccentColor")
        val locPattern = GLES30.glGetUniformLocation(solidProg, "uPatternType")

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
            val fadeIn = ((1f - lifeNorm) * 7f).coerceIn(0f, 1f)
            val alpha = lifeNorm * fadeIn * if (p.isBubble) 0.85f else 0.78f
            val base = count * 8
            sprayInstanceData[base] = p.x
            sprayInstanceData[base + 1] = p.y
            sprayInstanceData[base + 2] = p.z
            // Volumetric puffs expand gently as they billow upward and dissipate
            sprayInstanceData[base + 3] = if (p.isBubble) p.size else p.size * (1.0f + (1f - lifeNorm) * 0.85f)
            sprayInstanceData[base + 4] = p.vx
            sprayInstanceData[base + 5] = p.vy
            sprayInstanceData[base + 6] = p.vz
            sprayInstanceData[base + 7] = if (p.isBubble) -alpha else alpha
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
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(sprayBillboardProg, "uViewProj"), 1, false, camera.viewProjMatrix, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(sprayBillboardProg, "uCamRight"), 1, camera.camRight, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(sprayBillboardProg, "uCamUp"), 1, camera.camUp, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(sprayBillboardProg, "uCamPos"), 1, camera.camPos, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(sprayBillboardProg, "uSunDir"), 1, sunDir, 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(sprayBillboardProg, "uStormFactor"), stormFactor)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(sprayBillboardProg, "uTime"), simTime)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(sprayBillboardProg, "uHasDepth"), if (hasDepth) 1 else 0)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(sprayBillboardProg, "uInvViewport"), 1f / viewportWidth, 1f / viewportHeight)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(sprayBillboardProg, "uNearFar"), OrbitCamera.NEAR_PLANE, OrbitCamera.FAR_PLANE)
        if (hasDepth) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.sceneDepthTex)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(sprayBillboardProg, "uSceneDepthTex"), 0)
        }

        GLES30.glBindVertexArray(quad.vao)
        GLES30.glDrawElementsInstanced(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0, count)
        GLES30.glBindVertexArray(0)
        GLES30.glDepthMask(true)
    }

    private fun drawRainStreaks(params: SimulationParams) {
        if (!params.rainEnabled || camera.isUnderwater || particleProg == 0) return
        val activeRain = (rainCount * params.rainIntensity.coerceIn(0.2f, 1f)).toInt()
        if (activeRain <= 0) return

        for (i in 0 until activeRain) {
            val rBase = i * 3
            val base = i * 5
            weatherData[base] = rainPos[rBase]
            weatherData[base + 1] = rainPos[rBase + 1]
            weatherData[base + 2] = rainPos[rBase + 2]
            weatherData[base + 3] = 0.75f
            weatherData[base + 4] = 0.45f
        }
        weatherBuffer.clear()
        weatherBuffer.put(weatherData, 0, activeRain * 5)
        weatherBuffer.position(0)

        GLES30.glDepthMask(false)
        GLES30.glUseProgram(particleProg)
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(particleProg, "uViewProj"), 1, false, camera.viewProjMatrix, 0)
        GLES30.glUniform3f(GLES30.glGetUniformLocation(particleProg, "uColor"), 0.76f, 0.88f, 0.98f)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(particleProg, "uIsRain"), 1)
        GLES30.glBindVertexArray(weatherVao)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, weatherVbo)
        GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, 0, activeRain * 5 * 4, weatherBuffer)
        GLES30.glDrawArrays(GLES30.GL_POINTS, 0, activeRain)
        GLES30.glBindVertexArray(0)
        GLES30.glDepthMask(true)
    }

    private fun drawBloomPass(sunDir: FloatArray, stormFactor: Float) {
        val quad = quadMesh ?: return
        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glDisable(GLES30.GL_BLEND)
        GLES30.glDepthMask(false)

        val sunsetFactor = ((0.32f - sunDir[1]) / 0.24f).coerceIn(0f, 1f) * (1f - stormFactor * 0.75f)
        val threshold = 0.78f - sunsetFactor * 0.08f
        val bloomIntensity = (0.34f + sunsetFactor * 0.24f) * (1f - stormFactor * 0.65f)

        GLES30.glBindVertexArray(quad.vao)

        // Step A: Quarter-res bright-pass extract -> bloomFboA
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.bloomFboA)
        GLES30.glViewport(0, 0, targets.bloomWidth, targets.bloomHeight)
        GLES30.glUseProgram(bloomExtractProg)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.mainColorTex)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(bloomExtractProg, "uMainColorTex"), 0)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(bloomExtractProg, "uThreshold"), threshold)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(bloomExtractProg, "uTexelSize"), 1f / targets.mainWidth, 1f / targets.mainHeight)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        // Step B: Horizontal 9-tap Gaussian blur -> bloomFboB
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.bloomFboB)
        GLES30.glUseProgram(bloomBlurProg)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.bloomTexA)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(bloomBlurProg, "uSourceTex"), 0)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(bloomBlurProg, "uBlurStep"), 1.35f / targets.bloomWidth, 0f)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        // Step C: Vertical 9-tap Gaussian blur -> bloomFboA
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targets.bloomFboA)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.bloomTexB)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(bloomBlurProg, "uBlurStep"), 0f, 1.35f / targets.bloomHeight)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)

        // Step D: Composite Full-Res Main Color + Sun-Glitter Bloom -> Default Display FBO 0
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glViewport(0, 0, viewportWidth, viewportHeight)
        GLES30.glUseProgram(bloomCompositeProg)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.mainColorTex)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(bloomCompositeProg, "uMainColorTex"), 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, targets.bloomTexA)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(bloomCompositeProg, "uBloomTex"), 1)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(bloomCompositeProg, "uBloomIntensity"), bloomIntensity)
        GLES30.glUniform3f(
            GLES30.glGetUniformLocation(bloomCompositeProg, "uBloomTint"),
            1.0f,
            0.97f - sunsetFactor * 0.21f,
            0.90f - sunsetFactor * 0.44f
        )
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

        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glDepthMask(false)
        GLES30.glUseProgram(underwaterPostProg)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(underwaterPostProg, "uTime"), simTime)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(underwaterPostProg, "uSubmergedAmount"), if (camera.isUnderwater) 1f else 0f)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(underwaterPostProg, "uSplitLineY"), splitLineY)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(underwaterPostProg, "uSplitActive"), if (isSplit) 1f else 0f)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(underwaterPostProg, "uLensWetness"), camera.lensWetness)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(underwaterPostProg, "uGodRaysIntensity"), params.godRaysIntensity)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(underwaterPostProg, "uWaterClarity"), params.waterClarity)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(underwaterPostProg, "uStormFactor"), stormFactor)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(underwaterPostProg, "uSunScreenPos"), sunScreenX, sunScreenY)

        GLES30.glBindVertexArray(quad.vao)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, quad.indexCount, GLES30.GL_UNSIGNED_INT, 0)
        GLES30.glBindVertexArray(0)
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
        if (telemetryTimer >= 0.45f) {
            telemetryTimer = 0f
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
                    shaderError = ShaderLibrary.lastError
                )
            )
        }
    }
}
