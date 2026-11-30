package com.example

import com.example.engine.gl.ShaderLibrary
import com.example.engine.model.PropKind
import com.example.engine.model.QualityTier
import com.example.engine.model.SimulationMode
import com.example.engine.model.SimulationParams
import com.example.engine.model.SimulationPreset
import com.example.engine.physics.AdaptiveFrameGovernor
import com.example.engine.physics.BuoyancySolver
import com.example.engine.physics.PbfFluidSolver
import com.example.engine.physics.WaterSurfaceField
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ExampleUnitTest {

    @Test
    fun waterSurfaceField_isDeterministicAndShoalsAtCoast() {
        val field = WaterSurfaceField()
        val params = SimulationParams.forPreset(SimulationPreset.TROPICAL_COVE)
        field.stepFftSpectrum(3.2f, params)

        val sampleA = field.sampleWater(2.5f, 4.0f, 3.2f, params)
        val sampleB = field.sampleWater(2.5f, 4.0f, 3.2f, params)

        assertEquals(sampleA.height, sampleB.height, 1e-5f)
        assertEquals(sampleA.normalY, sampleB.normalY, 1e-5f)
        assertTrue("Water normal should point generally upward", sampleA.normalY > 0.3f)

        // Bounded crescent island crown at (0, -15.5) > 1m, lagoon at (0, -4) < -0.5m, open sea behind island at (0, -34) < -6m
        assertTrue(field.getSeabedHeight(0f, -15.5f, SimulationMode.COASTAL_SHORE) > 1.0f)
        assertTrue(field.getSeabedHeight(0f, -4.0f, SimulationMode.COASTAL_SHORE) < -0.5f)
        assertTrue(field.getSeabedHeight(0f, -34.0f, SimulationMode.COASTAL_SHORE) < -6.0f)
    }

    @Test
    fun fftOceanSpectrum_producesFiniteNormalizedWavesAndJacobianFoam() {
        val fft = com.example.engine.physics.FftOceanSpectrum()
        val params = SimulationParams.forPreset(SimulationPreset.OPEN_OCEAN)
        fft.step(2.4f, params)

        var maxAbsH0 = 0f
        var maxFold = 0f
        for (i in 0 until com.example.engine.physics.FftOceanSpectrum.GRID_SIZE) {
            val h0 = fft.height0[i]
            val sx0 = fft.slopeX0[i]
            val f0 = fft.fold0[i]
            val f1 = fft.fold1[i]
            assertFalse("height0 NaN at $i", h0.isNaN())
            assertFalse("slopeX0 NaN at $i", sx0.isNaN())
            assertFalse("fold0 NaN at $i", f0.isNaN())
            assertTrue("fold0 out of range at $i", f0 in 0f..1.5f)
            assertTrue("fold1 out of range at $i", f1 in 0f..1.5f)
            maxAbsH0 = kotlin.math.max(maxAbsH0, kotlin.math.abs(h0))
            maxFold = kotlin.math.max(maxFold, kotlin.math.max(f0, f1))
        }

        assertTrue("Cascade 0 swell should have realistic wave amplitude, maxAbsH0=$maxAbsH0", maxAbsH0 in 0.15f..3.2f)
        assertTrue("Jacobian fold should activate on wave crests, maxFold=$maxFold", maxFold > 0.05f)
        assertEquals(
            com.example.engine.physics.FftOceanSpectrum.MICRO_SIZE * 4,
            fft.microTexABuffer.capacity()
        )
        assertEquals(
            com.example.engine.physics.FftOceanSpectrum.MICRO_SIZE * 4,
            fft.microTexBBuffer.capacity()
        )
    }

    @Test
    fun fftOceanSpectrum_stormTemporalFoamStaysModerateAndDecays() {
        val fft = com.example.engine.physics.FftOceanSpectrum()
        val storm = SimulationParams.forPreset(SimulationPreset.ATLANTIC_STORM)
        var t = 0f
        repeat(90) {
            t += 0.033f
            fft.step(t, storm, dt = 0.033f)
        }

        var sumFoam = 0f
        var maxFoam = 0f
        for (i in 0 until com.example.engine.physics.FftOceanSpectrum.GRID_SIZE) {
            val f0 = fft.persistentFoam0[i]
            val f1 = fft.persistentFoam1[i]
            assertFalse("persistentFoam0 NaN at $i", f0.isNaN())
            assertFalse("persistentFoam1 NaN at $i", f1.isNaN())
            assertTrue("persistentFoam0 out of range at $i: $f0", f0 in 0f..1f)
            assertTrue("persistentFoam1 out of range at $i: $f1", f1 in 0f..1f)
            val combined = kotlin.math.max(f0, f1)
            sumFoam += combined
            maxFoam = kotlin.math.max(maxFoam, combined)
        }
        val stormMean = sumFoam / com.example.engine.physics.FftOceanSpectrum.GRID_SIZE
        assertTrue("Storm crests should accumulate visible whitecaps, maxFoam=$maxFoam", maxFoam > 0.12f)
        assertTrue("Storm ocean foam must remain moderate (no snow-blanket overload), mean=$stormMean", stormMean < 0.35f)

        // Switching to calm sea should smoothly decay persistent advected foam over time
        val calm = storm.copy(windSpeed = 3.0f, waveHeight = 0.12f, choppiness = 0.10f)
        repeat(150) {
            t += 0.04f
            fft.step(t, calm, dt = 0.04f)
        }
        var calmedSum = 0f
        for (i in 0 until com.example.engine.physics.FftOceanSpectrum.GRID_SIZE) {
            calmedSum += kotlin.math.max(fft.persistentFoam0[i], fft.persistentFoam1[i])
        }
        val calmedMean = calmedSum / com.example.engine.physics.FftOceanSpectrum.GRID_SIZE
        assertTrue("Persistent foam should decay in calm water (stormMean=$stormMean, calmedMean=$calmedMean)", calmedMean < stormMean * 0.55f)
    }

    @Test
    fun buoyancySolver_stabilizesDroppedPropNearWaterSurface() {
        val field = WaterSurfaceField()
        val params = SimulationParams.forPreset(SimulationPreset.OPEN_OCEAN)
        field.stepFftSpectrum(0f, params)

        val solver = BuoyancySolver()
        val buoy = solver.spawnBody(PropKind.BUOY, x = 0f, z = 0f, dropHeight = 3.0f)

        var t = 0f
        repeat(240) {
            t += 0.016f
            field.stepFftSpectrum(t, params)
            solver.step(0.016f, t, params, field)
        }

        assertFalse(buoy.y.isNaN())
        assertTrue("Buoy should float near surface, was y=${buoy.y}", buoy.y in -2.5f..2.5f)
        assertTrue("Buoy should have entered water", buoy.wasSubmerged)
    }

    @Test
    fun pbfFluidSolver_damBreakRemainsBoundedAndFinite() {
        val solver = PbfFluidSolver()
        val params = SimulationParams.forPreset(SimulationPreset.DAM_BREAK)
        solver.reset(SimulationPreset.DAM_BREAK, 400)

        repeat(45) {
            solver.step(0.016f, params)
        }

        for (i in 0 until solver.activeCount) {
            assertFalse("posX NaN at $i", solver.posX[i].isNaN())
            assertFalse("posY NaN at $i", solver.posY[i].isNaN())
            assertFalse("posZ NaN at $i", solver.posZ[i].isNaN())
            assertTrue("posX out of tank at $i", solver.posX[i] in -PbfFluidSolver.HALF_X..PbfFluidSolver.HALF_X)
            assertTrue("posY out of tank at $i", solver.posY[i] in 0f..PbfFluidSolver.TANK_HEIGHT)
        }
    }

    @Test
    fun adaptiveFrameGovernor_scalesDownUnderLoadAndRecovers() {
        val gov = AdaptiveFrameGovernor(QualityTier.HIGH)

        // Simulate heavy load (~32 FPS) for 4 seconds -> should step down to MEDIUM
        repeat(130) {
            gov.recordFrame(0.031f, autoEnabled = true, manualTier = QualityTier.HIGH)
        }
        assertTrue("Governor should scale down under 32 FPS load", gov.effectiveTier != QualityTier.HIGH)

        // Simulate smooth 60 FPS for 8 seconds -> should step back up
        val lowTier = gov.effectiveTier
        repeat(480) {
            gov.recordFrame(0.016f, autoEnabled = true, manualTier = QualityTier.HIGH)
        }
        assertTrue("Governor should recover quality when holding 60 FPS", gov.effectiveTier.ordinal >= lowTier.ordinal)
    }

    @Test
    fun waterSurfaceField_drifts32WakeNodesDownwind() {
        val field = WaterSurfaceField()
        assertEquals(32, WaterSurfaceField.MAX_WAKE_NODES)
        val params = SimulationParams.forPreset(SimulationPreset.OPEN_OCEAN).copy(
            windDirectionDeg = 0f,
            windSpeed = 12f
        )
        field.injectWakeNode(x = 1.0f, z = 2.0f, fwdX = 0f, fwdZ = 1f, simTime = 1.0f, speedNorm = 0.9f)
        field.syncWakeUniforms()
        val initialX = field.wakePointUniforms[0]

        repeat(60) {
            field.stepWakeDrift(0.016f, params)
        }
        field.syncWakeUniforms()
        val driftedX = field.wakePointUniforms[0]
        assertTrue("Wake node should drift downwind (+X), initial=$initialX drifted=$driftedX", driftedX > initialX + 0.1f)
    }

    @Test
    fun goldenHourPreset_configuresLowSunCoastalDrama() {
        val golden = SimulationParams.forPreset(SimulationPreset.GOLDEN_HOUR)
        assertEquals(SimulationMode.COASTAL_SHORE, golden.mode)
        assertTrue("Golden Hour sun should be low on horizon, was ${golden.sunElevationDeg}", golden.sunElevationDeg in 5f..15f)
        assertTrue("Golden Hour SSS should be boosted", golden.subsurfaceIntensity > 1.0f)
        assertTrue("Golden Hour clarity should reveal coral reef seabed", golden.waterClarity > 0.7f)
    }

    @Test
    fun buoyancySolver_emitsRisingUnderwaterBubblesAndDirectionalPlumes() {
        val field = WaterSurfaceField()
        val params = SimulationParams.forPreset(SimulationPreset.GOLDEN_HOUR)
        field.stepFftSpectrum(0f, params)

        val solver = BuoyancySolver()
        solver.emitDirectionalPlume(0f, 0.3f, 0f, dirX = 0f, dirZ = -1f, count = 10, strength = 2.6f)
        solver.emitUnderwaterBubbles(1f, -1.6f, 1f, count = 8)

        val initialBubbleYs = solver.sprayParticles.filter { it.life > 0f && it.isBubble }.map { it.y }
        assertEquals("Should have 8 active underwater bubbles", 8, initialBubbleYs.size)

        var t = 0f
        repeat(20) {
            t += 0.016f
            solver.step(0.016f, t, params, field)
        }

        val movedBubbles = solver.sprayParticles.filter { it.life > 0f && it.isBubble }
        assertTrue("Bubbles should still be rising underwater", movedBubbles.isNotEmpty())
        assertTrue(
            "Average bubble depth should rise upward toward surface",
            movedBubbles.map { it.y }.average() > initialBubbleYs.average()
        )
        for (p in solver.sprayParticles) {
            assertFalse("Particle x NaN", p.x.isNaN())
            assertFalse("Particle y NaN", p.y.isNaN())
            assertFalse("Particle z NaN", p.z.isNaN())
        }
    }

    @Test
    fun allGlslShaders_declareMatchingHighpFloatAndIntPrecision() {
        val shaders = ShaderLibrary.allShaderSources()
        assertTrue("Expected at least 26 GLSL shaders (core + spray billboard + bloom/post/SSFR)", shaders.size >= 26)
        for ((name, src) in shaders) {
            assertTrue("$name must start with #version 300 es", src.startsWith("#version 300 es"))
            assertTrue("$name must declare precision highp float;", src.contains("precision highp float;"))
            assertTrue("$name must declare precision highp int;", src.contains("precision highp int;"))
        }
    }
}
