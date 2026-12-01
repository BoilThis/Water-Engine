package com.example.engine.gl

import android.opengl.GLES30
import com.example.engine.model.VesselType
import com.example.engine.physics.BoatHullProfile
import com.example.engine.physics.HullStation
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Complete GPU mesh bundle for all 4 distinct naval vessels in TideForge Water Lab.
 */
class VesselMeshBundle(
    // 1. Overhauled Offshore Patrol Cruiser / Sportfisher
    val cruiserHull: GlMesh,
    val cruiserCabin: GlMesh,
    val cruiserCabinGlass: GlMesh,
    val cruiserInterior: GlMesh,
    val cruiserDisplays: GlMesh,
    val cruiserWheel: GlMesh,
    val cruiserThrottle: GlMesh,
    val cruiserHardtop: GlMesh,
    val cruiserRigging: GlMesh,
    val cruiserRails: GlMesh,
    val cruiserOutboard: GlMesh,
    // 2. Unlimited Racing Hydroplane
    val hydroHull: GlMesh,
    val hydroCanopy: GlMesh,
    val hydroCanopyGlass: GlMesh,
    val hydroInterior: GlMesh,
    val hydroDisplays: GlMesh,
    val hydroWheel: GlMesh,
    val hydroThrottle: GlMesh,
    val hydroWings: GlMesh,
    val hydroTurnFin: GlMesh,
    // 3. Modern Luxury Motor Superyacht
    val yachtHull: GlMesh,
    val yachtSuperstructure: GlMesh,
    val yachtBridgeGlass: GlMesh,
    val yachtInterior: GlMesh,
    val yachtDisplays: GlMesh,
    val yachtWheel: GlMesh,
    val yachtThrottle: GlMesh,
    val yachtDetails: GlMesh,
    val yachtRails: GlMesh,
    // 4. Modern Container Freighter
    val freighterHull: GlMesh,
    val freighterBridge: GlMesh,
    val freighterHullWindows: GlMesh,
    val freighterBridgeGlass: GlMesh,
    val freighterInterior: GlMesh,
    val freighterDisplays: GlMesh,
    val freighterWheel: GlMesh,
    val freighterThrottle: GlMesh,
    val freighterFunnel: GlMesh,
    val freighterCargoA: GlMesh,
    val freighterCargoB: GlMesh,
    val freighterCargoC: GlMesh,
    val freighterCargoD: GlMesh
) {
    fun destroy() {
        cruiserHull.destroy()
        cruiserCabin.destroy()
        cruiserCabinGlass.destroy()
        cruiserInterior.destroy()
        cruiserDisplays.destroy()
        cruiserWheel.destroy()
        cruiserThrottle.destroy()
        cruiserHardtop.destroy()
        cruiserRigging.destroy()
        cruiserRails.destroy()
        cruiserOutboard.destroy()
        hydroHull.destroy()
        hydroCanopy.destroy()
        hydroCanopyGlass.destroy()
        hydroInterior.destroy()
        hydroDisplays.destroy()
        hydroWheel.destroy()
        hydroThrottle.destroy()
        hydroWings.destroy()
        hydroTurnFin.destroy()
        yachtHull.destroy()
        yachtSuperstructure.destroy()
        yachtBridgeGlass.destroy()
        yachtInterior.destroy()
        yachtDisplays.destroy()
        yachtWheel.destroy()
        yachtThrottle.destroy()
        yachtDetails.destroy()
        yachtRails.destroy()
        freighterHull.destroy()
        freighterBridge.destroy()
        freighterHullWindows.destroy()
        freighterBridgeGlass.destroy()
        freighterInterior.destroy()
        freighterDisplays.destroy()
        freighterWheel.destroy()
        freighterThrottle.destroy()
        freighterFunnel.destroy()
        freighterCargoA.destroy()
        freighterCargoB.destroy()
        freighterCargoC.destroy()
        freighterCargoD.destroy()
    }
}

/**
 * Procedural naval architecture mesh generator creating realistic, multi-part 3D silhouettes
 * with walkable/piloted cabin interiors, lit instrumentation, articulated helm controls, and
 * transparent marine glazing aligned 1:1 with BoatHullProfile hydrodynamic stations.
 */
object VesselMeshFactory {

    fun createAll(): VesselMeshBundle {
        val (cargoA, cargoB, cargoC, cargoD) = createFreighterCargoStacks()
        return VesselMeshBundle(
            cruiserHull = createPatrolCruiserHull(),
            cruiserCabin = createPatrolCruiserCabin(),
            cruiserCabinGlass = createPatrolCruiserGlass(),
            cruiserInterior = createPatrolCruiserInterior(),
            cruiserDisplays = createPatrolCruiserDisplays(),
            cruiserWheel = createHelmWheelMesh(radius = 0.135f, spokeCount = 3, rimRadius = 0.015f, hubDepth = 0.055f),
            cruiserThrottle = createThrottleMesh(leverCount = 2, leverHeight = 0.105f, spacing = 0.036f, knobWidth = 0.055f),
            cruiserHardtop = createPatrolCruiserHardtop(),
            cruiserRigging = createPatrolCruiserRigging(),
            cruiserRails = createPatrolCruiserRails(),
            cruiserOutboard = createSculptedOutboard(),
            hydroHull = createHydroplaneHull(),
            hydroCanopy = createHydroplaneCanopyFrame(),
            hydroCanopyGlass = createHydroplaneCanopyGlass(),
            hydroInterior = createHydroplaneInterior(),
            hydroDisplays = createHydroplaneDisplays(),
            hydroWheel = createRaceYokeMesh(halfWidth = 0.095f, halfHeight = 0.062f),
            hydroThrottle = createThrottleMesh(leverCount = 1, leverHeight = 0.085f, spacing = 0f, knobWidth = 0.038f),
            hydroWings = createHydroplaneWings(),
            hydroTurnFin = createHydroplaneTurnFin(),
            yachtHull = createLuxuryYachtHull(),
            yachtSuperstructure = createLuxuryYachtSuperstructure(),
            yachtBridgeGlass = createLuxuryYachtBridgeGlass(),
            yachtInterior = createLuxuryYachtInterior(),
            yachtDisplays = createLuxuryYachtDisplays(),
            yachtWheel = createHelmWheelMesh(radius = 0.21f, spokeCount = 4, rimRadius = 0.022f, hubDepth = 0.08f),
            yachtThrottle = createThrottleMesh(leverCount = 2, leverHeight = 0.14f, spacing = 0.06f, knobWidth = 0.08f),
            yachtDetails = createLuxuryYachtDetails(),
            yachtRails = createLuxuryYachtRails(),
            freighterHull = createContainerFreighterHull(),
            freighterBridge = createFreighterBridgeTower(),
            freighterHullWindows = createFreighterHullWindows(),
            freighterBridgeGlass = createFreighterBridgeGlass(),
            freighterInterior = createFreighterInterior(),
            freighterDisplays = createFreighterDisplays(),
            freighterWheel = createHelmWheelMesh(radius = 0.22f, spokeCount = 6, rimRadius = 0.024f, hubDepth = 0.09f),
            freighterThrottle = createThrottleMesh(leverCount = 1, leverHeight = 0.18f, spacing = 0f, knobWidth = 0.11f),
            freighterFunnel = createFreighterFunnel(),
            freighterCargoA = cargoA,
            freighterCargoB = cargoB,
            freighterCargoC = cargoC,
            freighterCargoD = cargoD
        )
    }

    // =========================================================================
    // 1. OVERHAULED OFFSHORE PILOTHOUSE PATROL CRUISER / SPORTFISHER
    // =========================================================================

    private fun createPatrolCruiserHull(): GlMesh {
        val spec = BoatHullProfile.specFor(VesselType.PATROL_CRUISER)
        val b = TriBuilder()
        // Outer deep-V flared hull skin + transom
        addLoftedHullShell(b, spec.stations, capTop = false)

        // Foredeck flush decking from bow to cabin front (stations 0..3)
        for (i in 0 until 3) {
            val a = spec.stations[i]
            val c = spec.stations[i + 1]
            b.addQuad(
                floatArrayOf(-a.deckHalfW, a.deckY, a.z),
                floatArrayOf(a.deckHalfW, a.deckY, a.z),
                floatArrayOf(c.deckHalfW, c.deckY, c.z),
                floatArrayOf(-c.deckHalfW, c.deckY, c.z)
            )
        }

        // Recessed self-bailing teak aft cockpit (stations 3..6) with raised perimeter gunwale coaming
        val gunwaleThickness = 0.13f
        val cockpitFloorY = 0.25f
        for (i in 3 until spec.stations.size - 1) {
            val a = spec.stations[i]
            val c = spec.stations[i + 1]
            val aInW = (a.deckHalfW - gunwaleThickness).coerceAtLeast(0.45f)
            val cInW = (c.deckHalfW - gunwaleThickness).coerceAtLeast(0.42f)
            val aCoamY = a.deckY + 0.13f
            val cCoamY = c.deckY + 0.13f

            // Recessed teak cockpit sole
            b.addQuad(
                floatArrayOf(-aInW, cockpitFloorY, a.z),
                floatArrayOf(aInW, cockpitFloorY, a.z),
                floatArrayOf(cInW, cockpitFloorY, c.z),
                floatArrayOf(-cInW, cockpitFloorY, c.z)
            )

            // Raised port (+X) and starboard (-X) gunwale bolster coamings
            for (sSign in floatArrayOf(1f, -1f)) {
                val axOut = sSign * a.deckHalfW
                val axIn = sSign * aInW
                val cxOut = sSign * c.deckHalfW
                val cxIn = sSign * cInW
                b.addOrientedQuad(
                    floatArrayOf(axOut, a.deckY, a.z),
                    floatArrayOf(axOut, aCoamY, a.z),
                    floatArrayOf(cxOut, cCoamY, c.z),
                    floatArrayOf(cxOut, c.deckY, c.z),
                    outwardHintX = sSign
                )
                b.addQuad(
                    floatArrayOf(if (sSign > 0) axIn else axOut, aCoamY, a.z),
                    floatArrayOf(if (sSign > 0) axOut else axIn, aCoamY, a.z),
                    floatArrayOf(if (sSign > 0) cxOut else cxIn, cCoamY, c.z),
                    floatArrayOf(if (sSign > 0) cxIn else cxOut, cCoamY, c.z)
                )
                b.addOrientedQuad(
                    floatArrayOf(axIn, aCoamY, a.z),
                    floatArrayOf(axIn, cockpitFloorY, a.z),
                    floatArrayOf(cxIn, cockpitFloorY, c.z),
                    floatArrayOf(cxIn, cCoamY, c.z),
                    outwardHintX = -sSign
                )
            }
        }

        // Aft transom coaming wall & motorwell bench
        val stern = spec.stations.last()
        b.addBox(0f, 0.40f, stern.z + 0.08f, stern.deckHalfW * 1.94f, 0.28f, 0.16f)
        // Molded aft swim platform protruding cleanly behind transom
        b.addBox(0f, 0.17f, stern.z - 0.14f, stern.chineHalfW * 1.88f, 0.10f, 0.28f)
        // Molded bow anchor pulpit / sprit extending past stem
        b.addTaperedBox(
            cx = 0f,
            yBot = 0.69f, yTop = 0.76f,
            zFront = 2.54f, zBack = 2.04f,
            wFront = 0.14f, wBack = 0.34f
        )
        return b.upload()
    }

    private fun createPatrolCruiserCabin(): GlMesh {
        val b = TriBuilder()
        // Hollow pilothouse floor slab (hull-local coordinates)
        b.addBox(0f, 0.285f, 0.04f, 1.14f, 0.05f, 1.24f)

        // Forward cuddy cabin trunk ahead of the windshield
        b.addSlopedPrism(
            xBot = 0.62f, xTop = 0.44f,
            yBot = 0.45f, yTop = 0.67f,
            zBotFront = 1.38f, zBotBack = 0.62f,
            zTopFront = 1.24f, zTopBack = 0.66f
        )

        // Lower forward pilothouse bulkhead under windshield (y = 0.31..0.68)
        b.addSlopedPrism(
            xBot = 0.60f, xTop = 0.60f,
            yBot = 0.31f, yTop = 0.68f,
            zBotFront = 0.64f, zBotBack = 0.52f,
            zTopFront = 0.67f, zTopBack = 0.54f
        )

        // Port (+X) and Starboard (-X) lower coaming walls & aft partial bulkhead flanking companionway
        for (s in floatArrayOf(-1f, 1f)) {
            // Side lower coaming wall (y = 0.31..0.68)
            b.addBox(s * 0.59f, 0.495f, 0.02f, 0.06f, 0.37f, 1.24f)
            // Aft partial bulkhead left/right of open center companionway (x = +/-0.24..+/-0.60)
            b.addBox(s * 0.41f, 0.73f, -0.57f, 0.36f, 0.84f, 0.06f)
            // Forward reverse-raked A-pillar mullion
            b.addTube(s * 0.57f, 0.67f, 0.65f, s * 0.54f, 1.15f, 0.75f, radius = 0.026f, segments = 6)
            // Mid side mullion
            b.addTube(s * 0.58f, 0.67f, 0.04f, s * 0.55f, 1.15f, 0.06f, radius = 0.022f, segments = 6)
            // Aft C-pillar mullion
            b.addTube(s * 0.57f, 0.67f, -0.55f, s * 0.54f, 1.15f, -0.53f, radius = 0.026f, segments = 6)
            // Top window header beam
            b.addTube(s * 0.54f, 1.14f, 0.75f, s * 0.54f, 1.14f, -0.55f, radius = 0.025f, segments = 6)
        }
        // Center windshield divider mullion & upper windshield brow bar
        b.addTube(0f, 0.67f, 0.66f, 0f, 1.15f, 0.76f, radius = 0.018f, segments = 6)
        b.addTube(-0.55f, 1.14f, 0.75f, 0.55f, 1.14f, 0.75f, radius = 0.026f, segments = 6)
        return b.upload()
    }

    private fun createPatrolCruiserGlass(): GlMesh {
        val b = TriBuilder()
        // Reverse-raked front windshield panes (split around center mullion so zero z-fighting)
        for (s in floatArrayOf(-1f, 1f)) {
            val xIn = s * 0.018f
            val xOutB = s * 0.55f
            val xOutT = s * 0.525f
            val bIn = floatArrayOf(xIn, 0.68f, 0.66f)
            val bOut = floatArrayOf(xOutB, 0.68f, 0.65f)
            val tOut = floatArrayOf(xOutT, 1.14f, 0.75f)
            val tIn = floatArrayOf(xIn, 1.14f, 0.76f)
            b.addOrientedQuad(bIn, bOut, tOut, tIn, outwardHintZ = 1f)

            // Side pilothouse panoramic windows (forward & aft bays)
            val fBot = floatArrayOf(s * 0.58f, 0.68f, 0.62f)
            val mBot = floatArrayOf(s * 0.58f, 0.68f, 0.05f)
            val aBot = floatArrayOf(s * 0.58f, 0.68f, -0.52f)
            val fTop = floatArrayOf(s * 0.545f, 1.14f, 0.72f)
            val mTop = floatArrayOf(s * 0.545f, 1.14f, 0.07f)
            val aTop = floatArrayOf(s * 0.545f, 1.14f, -0.51f)
            b.addOrientedQuad(fBot, mBot, mTop, fTop, outwardHintX = s)
            b.addOrientedQuad(mBot, aBot, aTop, mTop, outwardHintX = s)
        }
        return b.upload()
    }

    private fun createPatrolCruiserInterior(): GlMesh {
        val b = TriBuilder()
        // Starboard helm dash console (x = -0.54..+0.02, z = 0.22..0.55)
        b.addSlopedPrism(
            xBot = 0.28f, xTop = 0.26f,
            yBot = 0.31f, yTop = 0.67f,
            zBotFront = 0.56f, zBotBack = 0.22f,
            zTopFront = 0.58f, zTopBack = 0.26f,
            cx = -0.26f
        )
        // Angled helm instrument binnacle pod facing captain
        b.addSlopedPrism(
            xBot = 0.22f, xTop = 0.20f,
            yBot = 0.65f, yTop = 0.76f,
            zBotFront = 0.54f, zBotBack = 0.31f,
            zTopFront = 0.54f, zTopBack = 0.42f,
            cx = -0.22f
        )
        // Port companion glovebox / chart locker
        b.addBox(0.36f, 0.49f, 0.40f, 0.34f, 0.36f, 0.30f)

        // Captain bolster chair (x = -0.22, z = -0.18) + companion seat (x = +0.28, z = -0.16)
        addHelmSeat(b, cx = -0.22f, floorY = 0.31f, cz = -0.18f, width = 0.28f, scale = 1.0f)
        addHelmSeat(b, cx = 0.28f, floorY = 0.31f, cz = -0.16f, width = 0.26f, scale = 0.94f)
        return b.upload()
    }

    private fun createPatrolCruiserDisplays(): GlMesh {
        val b = TriBuilder()
        // Main chartplotter MFD screen tilted toward captain (-0.22, 0.70, 0.37)
        b.addSlopedPrism(
            xBot = 0.085f, xTop = 0.085f,
            yBot = 0.68f, yTop = 0.75f,
            zBotFront = 0.385f, zBotBack = 0.355f,
            zTopFront = 0.425f, zTopBack = 0.395f,
            cx = -0.20f
        )
        // Auxiliary engine telemetry gauge pod
        b.addSlopedPrism(
            xBot = 0.042f, xTop = 0.042f,
            yBot = 0.68f, yTop = 0.735f,
            zBotFront = 0.385f, zBotBack = 0.36f,
            zTopFront = 0.42f, zTopBack = 0.395f,
            cx = -0.35f
        )
        return b.upload()
    }

    private fun createPatrolCruiserHardtop(): GlMesh {
        val b = TriBuilder()
        // Sleek sculpted white extended hardtop visor with forward brow and generous aft cockpit overhang
        b.addSlopedPrism(
            xBot = 0.66f, xTop = 0.58f,
            yBot = 1.15f, yTop = 1.23f,
            zBotFront = 0.90f, zBotBack = -1.16f,
            zTopFront = 0.80f, zTopBack = -1.08f
        )
        // Raised fiberglass electronics box fairing centered on hardtop
        b.addSlopedPrism(
            xBot = 0.34f, xTop = 0.28f,
            yBot = 1.23f, yTop = 1.31f,
            zBotFront = 0.42f, zBotBack = -0.35f,
            zTopFront = 0.34f, zTopBack = -0.30f
        )
        return b.upload()
    }

    private fun createPatrolCruiserRigging(): GlMesh {
        val b = TriBuilder()
        for (s in floatArrayOf(-1f, 1f)) {
            b.addTube(
                s * 0.76f, 0.54f, -1.26f,
                s * 0.58f, 1.16f, -1.06f,
                radius = 0.026f, segments = 6
            )
            b.addTube(
                s * 0.52f, 1.22f, -0.52f,
                s * 0.36f, 1.56f, -0.76f,
                radius = 0.032f, segments = 6
            )
            b.addTube(
                s * 0.60f, 1.21f, -0.32f,
                s * 1.48f, 1.76f, -1.68f,
                radius = 0.016f, segments = 5
            )
        }
        b.addTube(-0.38f, 1.56f, -0.76f, 0.38f, 1.56f, -0.76f, radius = 0.032f, segments = 6)
        b.addBox(0f, 1.64f, -0.76f, 0.22f, 0.11f, 0.16f)
        b.addBox(0f, 1.72f, -0.76f, 0.74f, 0.06f, 0.09f)
        b.addTube(0f, 1.56f, -0.82f, 0f, 2.02f, -0.92f, radius = 0.015f, segments = 5)
        return b.upload()
    }

    private fun createPatrolCruiserRails(): GlMesh {
        val pts = arrayOf(
            floatArrayOf(0f, 0.96f, 2.48f),
            floatArrayOf(0.46f, 0.88f, 1.76f),
            floatArrayOf(0.78f, 0.79f, 1.08f),
            floatArrayOf(0.92f, 0.72f, 0.35f)
        )
        val deckY = floatArrayOf(0.75f, 0.66f, 0.58f, 0.50f)
        return buildLineRailMesh(pts, deckY)
    }

    private fun createSculptedOutboard(): GlMesh {
        val b = TriBuilder()
        b.addSlopedPrism(
            xBot = 0.12f, xTop = 0.10f,
            yBot = 0.06f, yTop = 0.34f,
            zBotFront = 0.17f, zBotBack = -0.17f,
            zTopFront = 0.13f, zTopBack = -0.14f
        )
        b.addTaperedBox(0f, -0.34f, 0.06f, 0.08f, -0.10f, 0.09f, 0.12f)
        b.addBox(0f, -0.22f, -0.02f, 0.22f, 0.025f, 0.24f)
        b.addBox(0f, -0.36f, -0.04f, 0.09f, 0.10f, 0.26f)
        return b.upload()
    }

    // =========================================================================
    // 2. UNLIMITED RACING HYDROPLANE (~0.75x CRUISER — 3.10m COMPACT PICKLEFORK)
    // =========================================================================

    private fun createHydroplaneHull(): GlMesh {
        val b = TriBuilder()

        // A. Twin compact forward picklefork sponsons (port +X and starboard -X) with open center air tunnel
        for (s in floatArrayOf(1f, -1f)) {
            val sStations = arrayOf(
                floatArrayOf( 1.70f, 0.39f, 0.65f, 0.15f, 0.06f,  0.00f),
                floatArrayOf( 1.22f, 0.35f, 0.77f, 0.21f, 0.03f, -0.10f),
                floatArrayOf( 0.62f, 0.32f, 0.79f, 0.23f, 0.02f, -0.12f),
                floatArrayOf( 0.08f, 0.31f, 0.66f, 0.22f, 0.04f, -0.05f),
                floatArrayOf(-0.36f, 0.30f, 0.50f, 0.19f, 0.07f,  0.01f)
            )
            addSponsonLoft(b, sStations, s)
        }

        // B. Sculpted center turbine fuselage with open recessed cockpit tub (z = +0.52..-0.22)
        val noseStations = arrayOf(
            floatArrayOf(0.94f, 0.38f, 0.17f, 0.04f),
            floatArrayOf(0.52f, 0.40f, 0.24f, 0.03f)
        )
        addBoxLoft(b, noseStations)

        // Hollow cockpit tub section: bottom belly slab + port/starboard cockpit side coamings
        b.addSlopedPrism(
            xBot = 0.25f, xTop = 0.25f,
            yBot = 0.01f, yTop = 0.075f,
            zBotFront = 0.54f, zBotBack = -0.22f,
            zTopFront = 0.54f, zTopBack = -0.22f
        )
        for (s in floatArrayOf(-1f, 1f)) {
            // Side cockpit bolster walls connecting forward fuselage cleanly to aft turbine cowling
            b.addSlopedPrism(
                xBot = 0.105f, xTop = 0.10f,
                yBot = 0.02f, yTop = 0.25f,
                zBotFront = 0.54f, zBotBack = -0.24f,
                zTopFront = 0.54f, zTopBack = -0.24f,
                cx = s * 0.31f
            )
        }

        val aftFuselageStations = arrayOf(
            floatArrayOf(-0.22f, 0.42f, 0.28f, -0.01f),
            floatArrayOf(-0.50f, 0.45f, 0.32f, -0.05f),
            floatArrayOf(-0.98f, 0.48f, 0.29f, -0.08f),
            floatArrayOf(-1.40f, 0.45f, 0.21f, -0.07f)
        )
        addBoxLoft(b, aftFuselageStations)

        // Elevated turbine air-intake scoop embedded deeply into aft deck
        b.addSlopedPrism(
            xBot = 0.18f, xTop = 0.13f,
            yBot = 0.19f, yTop = 0.43f,
            zBotFront = -0.24f, zBotBack = -1.20f,
            zTopFront = -0.30f, zTopBack = -1.10f
        )

        // C. Twin swept vertical rear tail fins
        for (s in floatArrayOf(-1f, 1f)) {
            val xIn = s * 0.41f
            val xOut = s * 0.47f
            val xMin = minOf(xIn, xOut)
            val xMax = maxOf(xIn, xOut)
            val p00 = floatArrayOf(xMin, 0.17f, -0.48f)
            val p10 = floatArrayOf(xMax, 0.17f, -0.48f)
            val p01 = floatArrayOf(xMin, 0.17f, -1.40f)
            val p11 = floatArrayOf(xMax, 0.17f, -1.40f)
            val t00 = floatArrayOf(xMin, 0.72f, -0.96f)
            val t10 = floatArrayOf(xMax, 0.72f, -0.96f)
            val t01 = floatArrayOf(xMin, 0.72f, -1.40f)
            val t11 = floatArrayOf(xMax, 0.72f, -1.40f)
            b.addOrientedQuad(p00, p01, t01, t00, outwardHintX = -1f)
            b.addOrientedQuad(p10, t10, t11, p11, outwardHintX = 1f)
            b.addQuad(t00, t10, t11, t01)
            b.addOrientedQuad(p00, t00, t10, p10, outwardHintZ = 1f)
            b.addOrientedQuad(p01, p11, t11, t01, outwardHintZ = -1f)
        }
        return b.upload()
    }

    private fun createHydroplaneTurnFin(): GlMesh {
        val b = TriBuilder()
        b.addBox(cx = 0.49f, cy = -0.05f, cz = 0.58f, sx = 0.08f, sy = 0.11f, sz = 0.28f)
        val xMin = 0.48f
        val xMax = 0.505f
        val tF = floatArrayOf(xMin, -0.06f, 0.70f); val tFR = floatArrayOf(xMax, -0.06f, 0.70f)
        val tB = floatArrayOf(xMin, -0.06f, 0.45f); val tBR = floatArrayOf(xMax, -0.06f, 0.45f)
        val bF = floatArrayOf(xMin, -0.22f, 0.62f); val bFR = floatArrayOf(xMax, -0.22f, 0.62f)
        val bB = floatArrayOf(xMin, -0.22f, 0.44f); val bBR = floatArrayOf(xMax, -0.22f, 0.44f)
        b.addOrientedQuad(tF, tB, bB, bF, outwardHintX = -1f)
        b.addOrientedQuad(tFR, bFR, bBR, tBR, outwardHintX = 1f)
        b.addOrientedQuad(bF, bB, bBR, bFR, outwardHintY = -1f)
        b.addOrientedQuad(tF, bF, bFR, tFR, outwardHintZ = 1f)
        b.addOrientedQuad(tB, tBR, bBR, bB, outwardHintZ = -1f)
        return b.upload()
    }

    private fun createHydroplaneCanopyFrame(): GlMesh {
        val b = TriBuilder()
        // Carbon canopy sill frame & forward/aft roll-cage hoops framing the transparent fighter bubble
        for (s in floatArrayOf(-1f, 1f)) {
            b.addTube(s * 0.21f, 0.23f, 0.68f, s * 0.21f, 0.23f, -0.24f, radius = 0.015f, segments = 6)
            b.addTube(s * 0.205f, 0.23f, 0.44f, s * 0.125f, 0.475f, 0.34f, radius = 0.013f, segments = 6)
            b.addTube(s * 0.205f, 0.23f, -0.22f, s * 0.125f, 0.475f, -0.14f, radius = 0.016f, segments = 6)
        }
        // Top longitudinal roll-cage canopy spine bar & aft rollover hoop arch
        b.addTube(-0.125f, 0.475f, 0.34f, 0.125f, 0.475f, 0.34f, radius = 0.013f, segments = 6)
        b.addTube(-0.125f, 0.475f, -0.14f, 0.125f, 0.475f, -0.14f, radius = 0.016f, segments = 6)
        return b.upload()
    }

    private fun createHydroplaneCanopyGlass(): GlMesh {
        val b = TriBuilder()
        // Open-bottom transparent teardrop fighter-jet bubble canopy
        val bfl = floatArrayOf(-0.205f, 0.225f, 0.68f)
        val bfr = floatArrayOf( 0.205f, 0.225f, 0.68f)
        val bbl = floatArrayOf(-0.205f, 0.225f, -0.24f)
        val bbr = floatArrayOf( 0.205f, 0.225f, -0.24f)
        val tfl = floatArrayOf(-0.12f, 0.475f, 0.38f)
        val tfr = floatArrayOf( 0.12f, 0.475f, 0.38f)
        val tbl = floatArrayOf(-0.12f, 0.475f, -0.14f)
        val tbr = floatArrayOf( 0.12f, 0.475f, -0.14f)
        b.addOrientedQuad(tfl, tfr, tbr, tbl, outwardHintY = 1f)
        b.addOrientedQuad(bfl, bfr, tfr, tfl, outwardHintZ = 1f)
        b.addOrientedQuad(bfr, bbr, tbr, tfr, outwardHintX = 1f)
        b.addOrientedQuad(bfl, tfl, tbl, bbl, outwardHintX = -1f)
        b.addOrientedQuad(bbl, tbl, tbr, bbr, outwardHintZ = -1f)
        return b.upload()
    }

    private fun createHydroplaneInterior(): GlMesh {
        val b = TriBuilder()
        // Reclined carbon bucket seat (z = -0.04)
        b.addBox(0f, 0.105f, -0.02f, 0.24f, 0.055f, 0.24f)
        b.addSlopedPrism(
            xBot = 0.12f, xTop = 0.10f,
            yBot = 0.11f, yTop = 0.34f,
            zBotFront = -0.09f, zBotBack = -0.16f,
            zTopFront = -0.14f, zTopBack = -0.20f
        )
        // Lateral knee & shoulder bolsters
        for (s in floatArrayOf(-1f, 1f)) {
            b.addBox(s * 0.145f, 0.15f, 0.04f, 0.045f, 0.09f, 0.28f)
        }
        // Forward race dash cowling pod supporting steering yoke
        b.addSlopedPrism(
            xBot = 0.17f, xTop = 0.14f,
            yBot = 0.12f, yTop = 0.26f,
            zBotFront = 0.50f, zBotBack = 0.31f,
            zTopFront = 0.48f, zTopBack = 0.34f
        )
        return b.upload()
    }

    private fun createHydroplaneDisplays(): GlMesh {
        val b = TriBuilder()
        // Digital F1 / turbine telemetry display centered behind yoke
        b.addSlopedPrism(
            xBot = 0.068f, xTop = 0.068f,
            yBot = 0.225f, yTop = 0.275f,
            zBotFront = 0.345f, zBotBack = 0.32f,
            zTopFront = 0.365f, zTopBack = 0.34f,
            cx = 0f
        )
        return b.upload()
    }

    private fun createHydroplaneWings(): GlMesh {
        val b = TriBuilder()
        b.addSlopedPrism(
            xBot = 0.51f, xTop = 0.49f,
            yBot = 0.65f, yTop = 0.71f,
            zBotFront = -0.97f, zBotBack = -1.37f,
            zTopFront = -1.02f, zTopBack = -1.37f
        )
        b.addSlopedPrism(
            xBot = 0.44f, xTop = 0.42f,
            yBot = 0.10f, yTop = 0.15f,
            zBotFront = 1.44f, zBotBack = 1.17f,
            zTopFront = 1.40f, zTopBack = 1.17f
        )
        return b.upload()
    }

    // =========================================================================
    // 3. MODERN LUXURY MOTOR SUPERYACHT (~4.0x CRUISER — 16.6m TRI-DECK)
    // =========================================================================

    private fun createLuxuryYachtHull(): GlMesh {
        val spec = BoatHullProfile.specFor(VesselType.LUXURY_YACHT)
        val b = TriBuilder()
        addLoftedHullShell(b, spec.stations, capTop = true)

        b.addBox(0f, 0.64f, -8.36f, 3.40f, 0.44f, 0.92f)
        for (s in floatArrayOf(-1f, 1f)) {
            b.addBox(s * 1.66f, 1.06f, -7.65f, 0.34f, 0.76f, 1.32f)
        }
        for (i in 0 until 2) {
            val a = spec.stations[i]
            val c = spec.stations[i + 1]
            for (s in floatArrayOf(-1f, 1f)) {
                b.addOrientedQuad(
                    floatArrayOf(s * a.deckHalfW, a.deckY, a.z),
                    floatArrayOf(s * a.deckHalfW, a.deckY + 0.30f, a.z),
                    floatArrayOf(s * c.deckHalfW, c.deckY + 0.30f, c.z),
                    floatArrayOf(s * c.deckHalfW, c.deckY, c.z),
                    outwardHintX = s
                )
            }
        }
        return b.upload()
    }

    private fun createLuxuryYachtSuperstructure(): GlMesh {
        val b = TriBuilder()
        // Tier 1: Main Deck Salon (wide sculpted house with generous aft deck ceiling overhang)
        b.addSlopedPrism(
            xBot = 1.84f, xTop = 1.72f,
            yBot = 1.60f, yTop = 2.94f,
            zBotFront = 4.05f, zBotBack = -5.65f,
            zTopFront = 3.45f, zTopBack = -6.55f
        )

        // Tier 2: Hollowed Walk-In Upper Bridge & Sky Lounge (y = 2.94..4.14)
        // Upper bridge deck floor slab
        b.addBox(0f, 2.97f, -0.96f, 3.22f, 0.08f, 7.30f)
        // Forward sloped coaming wall beneath panoramic windshield (y = 2.94..3.34)
        b.addSlopedPrism(
            xBot = 1.62f, xTop = 1.56f,
            yBot = 2.94f, yTop = 3.34f,
            zBotFront = 2.75f, zBotBack = 2.25f,
            zTopFront = 2.49f, zTopBack = 2.15f
        )
        // Port & Starboard lower bridge walls & aft sliding-door bulkhead jambs
        for (s in floatArrayOf(-1f, 1f)) {
            b.addBox(s * 1.55f, 3.14f, -1.05f, 0.14f, 0.40f, 7.10f)
            b.addBox(s * 1.24f, 3.51f, -4.56f, 0.62f, 1.14f, 0.16f)
            // Forward swept architectural corner A-pillars
            b.addTube(s * 1.53f, 3.33f, 2.46f, s * 1.44f, 4.08f, 1.98f, radius = 0.065f, segments = 6)
            // Side panoramic window mullions
            b.addTube(s * 1.54f, 3.33f, 0.60f, s * 1.46f, 4.08f, 0.45f, radius = 0.055f, segments = 6)
            b.addTube(s * 1.54f, 3.33f, -1.55f, s * 1.46f, 4.08f, -1.70f, radius = 0.055f, segments = 6)
            b.addTube(s * 1.54f, 3.33f, -3.55f, s * 1.46f, 4.08f, -3.70f, radius = 0.055f, segments = 6)
            // Upper window brow header beam
            b.addTube(s * 1.44f, 4.06f, 1.98f, s * 1.46f, 4.06f, -4.56f, radius = 0.062f, segments = 6)
        }
        // Center windshield mullion & forward brow beam
        b.addTube(0f, 3.33f, 2.49f, 0f, 4.08f, 2.00f, radius = 0.042f, segments = 6)
        b.addTube(-1.45f, 4.06f, 1.98f, 1.45f, 4.06f, 1.98f, radius = 0.064f, segments = 6)

        // Upper bridge ceiling / Flybridge floor deck (y = 4.04..4.15)
        b.addSlopedPrism(
            xBot = 1.52f, xTop = 1.48f,
            yBot = 4.04f, yTop = 4.15f,
            zBotFront = 2.04f, zBotBack = -5.45f,
            zTopFront = 1.98f, zTopBack = -5.45f
        )

        // Tier 3: Flybridge / Sun Deck Pavilion
        b.addSlopedPrism(
            xBot = 1.28f, xTop = 1.14f,
            yBot = 4.14f, yTop = 5.06f,
            zBotFront = 1.18f, zBotBack = -3.45f,
            zTopFront = 0.64f, zTopBack = -3.96f
        )
        // Overhanging sun-deck aerodynamic hardtop roof
        b.addSlopedPrism(
            xBot = 1.38f, xTop = 1.24f,
            yBot = 5.06f, yTop = 5.24f,
            zBotFront = 0.88f, zBotBack = -4.38f,
            zTopFront = 0.72f, zTopBack = -4.18f
        )
        return b.upload()
    }

    private fun createLuxuryYachtBridgeGlass(): GlMesh {
        val b = TriBuilder()
        // Swept panoramic Tier 2 Upper Bridge windshield & side sky-lounge glass
        for (s in floatArrayOf(-1f, 1f)) {
            val xIn = s * 0.045f
            val bIn = floatArrayOf(xIn, 3.34f, 2.48f)
            val bOut = floatArrayOf(s * 1.48f, 3.34f, 2.44f)
            val tOut = floatArrayOf(s * 1.40f, 4.04f, 1.98f)
            val tIn = floatArrayOf(xIn, 4.04f, 2.00f)
            b.addOrientedQuad(bIn, bOut, tOut, tIn, outwardHintZ = 1f)

            val zPtsBot = floatArrayOf(2.38f, 0.56f, -1.58f, -3.58f, -4.44f)
            val zPtsTop = floatArrayOf(1.94f, 0.42f, -1.72f, -3.72f, -4.44f)
            for (i in 0 until zPtsBot.size - 1) {
                val p0 = floatArrayOf(s * 1.53f, 3.34f, zPtsBot[i])
                val p1 = floatArrayOf(s * 1.53f, 3.34f, zPtsBot[i + 1])
                val q1 = floatArrayOf(s * 1.45f, 4.04f, zPtsTop[i + 1])
                val q0 = floatArrayOf(s * 1.45f, 4.04f, zPtsTop[i])
                b.addOrientedQuad(p0, p1, q1, q0, outwardHintX = s)
            }
        }
        return b.upload()
    }

    private fun createLuxuryYachtInterior(): GlMesh {
        val b = TriBuilder()
        // Sculpted walnut & leather main helm console (z = 1.18..2.06, y = 3.01..3.52)
        b.addSlopedPrism(
            xBot = 1.04f, xTop = 0.98f,
            yBot = 3.01f, yTop = 3.50f,
            zBotFront = 2.08f, zBotBack = 1.18f,
            zTopFront = 2.12f, zTopBack = 1.24f,
            cx = -0.04f
        )
        // Raised glass-bridge instrument hood ahead of captain & navigator
        b.addSlopedPrism(
            xBot = 0.72f, xTop = 0.66f,
            yBot = 3.48f, yTop = 3.64f,
            zBotFront = 1.96f, zBotBack = 1.38f,
            zTopFront = 1.96f, zTopBack = 1.55f,
            cx = -0.34f
        )
        // Twin cream leather captain & navigator chairs
        addHelmSeat(b, cx = -0.42f, floorY = 3.01f, cz = 0.45f, width = 0.56f, scale = 1.45f)
        addHelmSeat(b, cx = 0.46f, floorY = 3.01f, cz = 0.45f, width = 0.54f, scale = 1.42f)

        // Aft-port sky-lounge sofa & walnut coffee table
        b.addBox(0.95f, 3.22f, -2.35f, 0.72f, 0.42f, 2.55f)
        b.addBox(1.24f, 3.55f, -2.35f, 0.18f, 0.44f, 2.55f)
        b.addBox(0.18f, 3.24f, -2.25f, 0.56f, 0.44f, 1.15f)
        return b.upload()
    }

    private fun createLuxuryYachtDisplays(): GlMesh {
        val b = TriBuilder()
        // Dual wide backlit glass-bridge MFD chartplotters
        for (dx in floatArrayOf(-0.58f, -0.14f)) {
            b.addSlopedPrism(
                xBot = 0.18f, xTop = 0.18f,
                yBot = 3.50f, yTop = 3.63f,
                zBotFront = 1.50f, zBotBack = 1.44f,
                zTopFront = 1.58f, zTopBack = 1.52f,
                cx = dx
            )
        }
        return b.upload()
    }

    private fun createLuxuryYachtDetails(): GlMesh {
        val b = TriBuilder()
        for (s in floatArrayOf(-1f, 1f)) {
            b.addTube(s * 0.76f, 5.20f, -1.45f, s * 0.30f, 6.26f, -1.96f, radius = 0.085f, segments = 6)
        }
        b.addBox(0f, 6.30f, -1.96f, 1.04f, 0.16f, 0.38f)
        b.addSphere(-0.46f, 6.58f, -1.96f, 0.28f, stacks = 6, slices = 8)
        b.addSphere(0.46f, 6.58f, -1.96f, 0.28f, stacks = 6, slices = 8)
        b.addTube(0f, 6.38f, -1.96f, 0f, 7.46f, -2.22f, radius = 0.042f, segments = 5)
        b.addBox(0f, 1.94f, 5.20f, 2.08f, 0.30f, 1.62f)
        for (s in floatArrayOf(-1f, 1f)) {
            b.addTube(s * 1.60f, 1.54f, -6.28f, s * 1.58f, 2.94f, -6.36f, radius = 0.052f, segments = 5)
            b.addTube(s * 1.36f, 2.94f, -5.24f, s * 1.32f, 4.14f, -5.32f, radius = 0.048f, segments = 5)
        }
        return b.upload()
    }

    private fun createLuxuryYachtRails(): GlMesh {
        val pts = arrayOf(
            floatArrayOf(0f, 2.52f, 8.48f),
            floatArrayOf(1.18f, 2.40f, 6.55f),
            floatArrayOf(1.86f, 2.26f, 3.95f),
            floatArrayOf(2.08f, 2.16f, 0.85f)
        )
        val deckY = floatArrayOf(1.98f, 1.88f, 1.76f, 1.68f)
        return buildLineRailMesh(pts, deckY)
    }

    // =========================================================================
    // 4. MODERN CONTAINER FREIGHTER (~10.0x CRUISER — 41.5m ULCS CARGO SHIP)
    // =========================================================================

    private fun createContainerFreighterHull(): GlMesh {
        val spec = BoatHullProfile.specFor(VesselType.CONTAINER_FREIGHTER)
        val b = TriBuilder()
        addLoftedHullShell(b, spec.stations, capTop = true)

        b.addEllipsoid(
            cx = 0f, cy = -0.82f, cz = 21.55f,
            rx = 0.92f, ry = 0.82f, rz = 1.85f,
            stacks = 7, slices = 10
        )
        b.addSlopedPrism(
            xBot = 2.38f, xTop = 2.18f,
            yBot = 3.10f, yTop = 4.02f,
            zBotFront = 21.25f, zBotBack = 16.40f,
            zTopFront = 20.80f, zTopBack = 16.65f
        )
        for (s in floatArrayOf(-1f, 1f)) {
            b.addBox(s * 3.52f, 3.16f, 1.50f, 0.34f, 0.62f, 28.60f)
        }
        b.addBox(0f, -1.36f, -19.25f, 0.28f, 1.48f, 1.15f)
        b.addSphere(0f, -1.38f, -18.05f, 0.56f, stacks = 6, slices = 8)
        return b.upload()
    }

    private fun createFreighterBridgeTower(): GlMesh {
        val b = TriBuilder()
        // Lower 7-deck white accommodation tower rising up to the navigation bridge deck (y = 2.86..9.56)
        b.addBox(0f, 6.21f, -14.85f, 6.40f, 6.70f, 4.65f)

        // Hollowed Full-Beam Navigation Bridge House + Cantilevered Bridge Wings (y = 9.56..10.80)
        // Bridge deck floor slab spanning 8.8m across both wings
        b.addBox(0f, 9.60f, -14.20f, 8.80f, 0.12f, 2.85f)
        // Front waist bulwark (y = 9.66..10.06)
        b.addBox(0f, 9.86f, -12.84f, 8.80f, 0.40f, 0.14f)
        // Aft solid bridge wall (y = 9.66..10.80)
        b.addBox(0f, 10.23f, -15.54f, 8.80f, 1.14f, 0.16f)
        // Wing outer waist bulwarks (y = 9.66..10.06)
        for (s in floatArrayOf(-1f, 1f)) {
            b.addBox(s * 4.33f, 9.86f, -14.20f, 0.14f, 0.40f, 2.84f)
        }
        // Structural bridge window mullions along full 8.8m front & cantilevered wings
        for (mx in floatArrayOf(-4.33f, -2.90f, -1.45f, 0f, 1.45f, 2.90f, 4.33f)) {
            b.addBox(mx, 10.42f, -12.84f, 0.12f, 0.74f, 0.12f)
        }
        for (s in floatArrayOf(-1f, 1f)) {
            b.addBox(s * 4.33f, 10.42f, -14.18f, 0.12f, 0.74f, 0.14f)
        }

        // Full-width bridge roof deck overhang + comms & radar mast
        b.addBox(0f, 10.92f, -14.24f, 8.96f, 0.26f, 2.98f)
        b.addTube(0f, 11.00f, -14.35f, 0f, 13.50f, -14.55f, radius = 0.14f, segments = 6)
        b.addBox(0f, 12.65f, -14.42f, 2.40f, 0.16f, 0.22f)
        // Enclosed freefall lifeboats mounted on tower flanks
        for (s in floatArrayOf(-1f, 1f)) {
            b.addBox(s * 3.48f, 5.40f, -14.95f, 0.58f, 0.62f, 2.15f)
        }
        return b.upload()
    }

    private fun createFreighterHullWindows(): GlMesh {
        val b = TriBuilder()
        // Four opaque dark accommodation cabin window strips across the lower white superstructure front
        for (wy in floatArrayOf(8.65f, 7.45f, 6.25f, 5.05f)) {
            b.addBox(0f, wy, -12.50f, 5.65f, 0.36f, 0.12f)
        }
        return b.upload()
    }

    private fun createFreighterBridgeGlass(): GlMesh {
        val b = TriBuilder()
        // Panoramic transparent wraparound glass panes across upper navigation bridge & cantilevered wings
        val frontXSects = arrayOf(-4.26f to -2.97f, -2.83f to -1.52f, -1.38f to -0.07f, 0.07f to 1.38f, 1.52f to 2.83f, 2.97f to 4.26f)
        for ((x0, x1) in frontXSects) {
            b.addOrientedQuad(
                floatArrayOf(x0, 10.06f, -12.83f),
                floatArrayOf(x1, 10.06f, -12.83f),
                floatArrayOf(x1, 10.78f, -12.83f),
                floatArrayOf(x0, 10.78f, -12.83f),
                outwardHintZ = 1f
            )
        }
        for (s in floatArrayOf(-1f, 1f)) {
            val zSects = arrayOf(-12.90f to -14.10f, -14.26f to -15.46f)
            for ((z0, z1) in zSects) {
                b.addOrientedQuad(
                    floatArrayOf(s * 4.33f, 10.06f, z0),
                    floatArrayOf(s * 4.33f, 10.06f, z1),
                    floatArrayOf(s * 4.33f, 10.78f, z1),
                    floatArrayOf(s * 4.33f, 10.78f, z0),
                    outwardHintX = s
                )
            }
        }
        return b.upload()
    }

    private fun createFreighterInterior(): GlMesh {
        val b = TriBuilder()
        // Full-beam dark-slate main navigation bridge command console
        b.addBox(0f, 9.86f, -13.18f, 4.90f, 0.40f, 0.56f)
        b.addSlopedPrism(
            xBot = 2.38f, xTop = 2.34f,
            yBot = 10.04f, yTop = 10.18f,
            zBotFront = -12.92f, zBotBack = -13.44f,
            zTopFront = -12.94f, zTopBack = -13.24f
        )
        // Wing docking repeater pods on port & starboard bridge wings
        for (s in floatArrayOf(-1f, 1f)) {
            b.addBox(s * 3.78f, 9.88f, -13.45f, 0.56f, 0.44f, 0.42f)
        }
        // High-back Captain helm chair (centerline) + First Officer chair (port)
        addHelmSeat(b, cx = 0f, floorY = 9.66f, cz = -13.95f, width = 0.58f, scale = 1.55f)
        addHelmSeat(b, cx = 1.45f, floorY = 9.66f, cz = -13.95f, width = 0.54f, scale = 1.45f)
        // Aft bridge chart table
        b.addBox(-1.65f, 9.86f, -14.95f, 1.30f, 0.40f, 0.72f)
        return b.upload()
    }

    private fun createFreighterDisplays(): GlMesh {
        val b = TriBuilder()
        // Multi-screen backlit ECDIS & X-Band radar displays along command console
        for (dx in floatArrayOf(-1.10f, 0.0f, 1.10f)) {
            b.addSlopedPrism(
                xBot = 0.24f, xTop = 0.24f,
                yBot = 10.08f, yTop = 10.22f,
                zBotFront = -13.16f, zBotBack = -13.22f,
                zTopFront = -13.08f, zTopBack = -13.14f,
                cx = dx
            )
        }
        return b.upload()
    }

    private fun createFreighterFunnel(): GlMesh {
        val b = TriBuilder()
        b.addSlopedPrism(
            xBot = 1.45f, xTop = 1.12f,
            yBot = 4.60f, yTop = 11.65f,
            zBotFront = -16.85f, zBotBack = -19.10f,
            zTopFront = -17.25f, zTopBack = -19.40f
        )
        return b.upload()
    }

    /**
     * Generates 4 batched multi-tier ISO container stack meshes across 11 longitudinal 40-ft cargo bays
     * (6 columns wide x 3-6 tiers high across 4 distinct maritime shipping colors for true ULCS scale).
     */
    private fun createFreighterCargoStacks(): List<GlMesh> {
        val builders = Array(4) { TriBuilder() }
        val bayCount = 11
        val bayPitch = 2.54f
        val bayLen = 2.38f
        val startZ = -11.20f
        val colWidth = 1.04f
        val colPitch = 1.12f
        val tierH = 0.96f
        val tierPitch = 1.00f
        val baseDeckY = 2.94f

        for (bayIdx in 0 until bayCount) {
            val zc = startZ + bayIdx * bayPitch
            val cols = when (bayIdx) {
                10 -> 4
                9 -> 5
                else -> 6
            }
            val maxTiers = when {
                bayIdx == 0 -> 4
                bayIdx in 1..6 -> 6
                bayIdx in 7..8 -> 5
                bayIdx == 9 -> 4
                else -> 3
            }
            for (c in 0 until cols) {
                val xc = (c - (cols - 1) * 0.5f) * colPitch
                val edgeDrop = if (c == 0 || c == cols - 1) 1 else 0
                val stackH = (maxTiers - edgeDrop - ((bayIdx * 3 + c * 5) % 2)).coerceAtLeast(2)
                for (t in 0 until stackH) {
                    val yc = baseDeckY + (t + 0.5f) * tierPitch
                    val colorSlot = (bayIdx * 7 + c * 3 + t * 5) and 3
                    builders[colorSlot].addBox(xc, yc, zc, colWidth, tierH, bayLen)
                }
            }
        }
        return builders.map { it.upload() }
    }

    // =========================================================================
    // SHARED COCKPIT FURNITURE & ARTICULATED HELM CONTROL BUILDERS
    // =========================================================================

    private fun addHelmSeat(
        b: TriBuilder,
        cx: Float,
        floorY: Float,
        cz: Float,
        width: Float,
        scale: Float
    ) {
        val pedH = 0.17f * scale
        val seatY = floorY + pedH
        // Pedestal base & column
        b.addTube(cx, floorY, cz, cx, seatY, cz, radius = 0.042f * scale, segments = 8)
        b.addBox(cx, floorY + 0.014f * scale, cz, width * 0.52f, 0.024f * scale, width * 0.52f)
        // Seat cushion
        b.addBox(cx, seatY + 0.032f * scale, cz + 0.02f * scale, width, 0.065f * scale, width * 0.92f)
        // Contoured backrest leaning slightly aft (-Z)
        b.addSlopedPrism(
            xBot = width * 0.46f,
            xTop = width * 0.40f,
            yBot = seatY + 0.05f * scale,
            yTop = seatY + 0.34f * scale,
            zBotFront = cz - width * 0.32f,
            zBotBack = cz - width * 0.46f,
            zTopFront = cz - width * 0.39f,
            zTopBack = cz - width * 0.52f,
            cx = cx
        )
        // Side armrests
        for (s in floatArrayOf(-1f, 1f)) {
            b.addBox(
                cx + s * width * 0.50f,
                seatY + 0.13f * scale,
                cz - 0.03f * scale,
                0.04f * scale,
                0.032f * scale,
                width * 0.72f
            )
        }
    }

    private fun createHelmWheelMesh(
        radius: Float,
        spokeCount: Int,
        rimRadius: Float,
        hubDepth: Float
    ): GlMesh {
        val b = TriBuilder()
        // Steering column shaft along +Z into console & center boss
        b.addTube(0f, 0f, -hubDepth * 0.32f, 0f, 0f, hubDepth, radius = rimRadius * 1.65f, segments = 8)
        b.addSphere(0f, 0f, -hubDepth * 0.28f, rimRadius * 1.9f, stacks = 5, slices = 8)

        // Spokes radiating from center hub to outer wheel rim
        for (i in 0 until spokeCount) {
            val ang = (PI * 0.5 + 2.0 * PI * i / spokeCount).toFloat()
            b.addTube(
                0f, 0f, 0f,
                cos(ang) * radius, sin(ang) * radius, 0f,
                radius = rimRadius * 0.72f,
                segments = 6
            )
        }

        // Segmented outer steering wheel rim in X-Y plane
        val rimSegs = 20
        for (i in 0 until rimSegs) {
            val a0 = (2.0 * PI * i / rimSegs).toFloat()
            val a1 = (2.0 * PI * (i + 1) / rimSegs).toFloat()
            b.addTube(
                cos(a0) * radius, sin(a0) * radius, 0f,
                cos(a1) * radius, sin(a1) * radius, 0f,
                radius = rimRadius,
                segments = 6
            )
        }
        return b.upload()
    }

    private fun createRaceYokeMesh(halfWidth: Float, halfHeight: Float): GlMesh {
        val b = TriBuilder()
        // Central steering hub & quick-release column shaft along +Z
        b.addTube(0f, 0f, -0.025f, 0f, 0f, 0.08f, radius = 0.024f, segments = 8)
        b.addBox(0f, 0f, -0.008f, halfWidth * 1.65f, halfHeight * 0.56f, 0.020f)
        // Left & right butterfly grip horns
        for (s in floatArrayOf(-1f, 1f)) {
            b.addTube(
                s * halfWidth, -halfHeight, 0f,
                s * halfWidth, halfHeight, 0f,
                radius = 0.015f,
                segments = 6
            )
        }
        return b.upload()
    }

    private fun createThrottleMesh(
        leverCount: Int,
        leverHeight: Float,
        spacing: Float,
        knobWidth: Float
    ): GlMesh {
        val b = TriBuilder()
        // Base pivot housing
        val baseW = if (leverCount > 1) spacing + knobWidth * 0.9f else knobWidth * 0.85f
        b.addBox(0f, 0f, 0f, baseW, 0.032f, 0.08f)
        val offsets = if (leverCount > 1) floatArrayOf(-spacing * 0.5f, spacing * 0.5f) else floatArrayOf(0f)
        for (ox in offsets) {
            b.addTube(ox, 0f, 0f, ox, leverHeight, 0f, radius = 0.010f, segments = 6)
            b.addBox(ox, leverHeight, 0f, knobWidth * 0.65f, 0.024f, 0.028f)
        }
        return b.upload()
    }

    // =========================================================================
    // SHARED PROCEDURAL GEOMETRY HELPERS
    // =========================================================================

    private fun addLoftedHullShell(b: TriBuilder, stations: List<HullStation>, capTop: Boolean) {
        for (i in 0 until stations.size - 1) {
            val a = stations[i]
            val c = stations[i + 1]

            // Starboard (-X) and Port (+X) bottom deadrise & topside flare
            val aKeel = floatArrayOf(0f, a.keelY, a.z)
            val cKeel = floatArrayOf(0f, c.keelY, c.z)
            val aPortChine = floatArrayOf(a.chineHalfW, a.chineY, a.z)
            val cPortChine = floatArrayOf(c.chineHalfW, c.chineY, c.z)
            val aPortDeck = floatArrayOf(a.deckHalfW, a.deckY, a.z)
            val cPortDeck = floatArrayOf(c.deckHalfW, c.deckY, c.z)
            val aStarChine = floatArrayOf(-a.chineHalfW, a.chineY, a.z)
            val cStarChine = floatArrayOf(-c.chineHalfW, c.chineY, c.z)
            val aStarDeck = floatArrayOf(-a.deckHalfW, a.deckY, a.z)
            val cStarDeck = floatArrayOf(-c.deckHalfW, c.deckY, c.z)

            // Port (+X) bottom & flared hull side
            b.addOrientedQuad(aKeel, cKeel, cPortChine, aPortChine, outwardHintX = 1f, outwardHintY = -1f)
            b.addOrientedQuad(aPortChine, cPortChine, cPortDeck, aPortDeck, outwardHintX = 1f)

            // Starboard (-X) bottom & flared hull side
            b.addOrientedQuad(aKeel, aStarChine, cStarChine, cKeel, outwardHintX = -1f, outwardHintY = -1f)
            b.addOrientedQuad(aStarChine, aStarDeck, cStarDeck, cStarChine, outwardHintX = -1f)

            if (capTop) {
                b.addQuad(aStarDeck, aPortDeck, cPortDeck, cStarDeck)
            }
        }

        // Bow stem cap (station 0)
        val bow = stations.first()
        if (bow.deckHalfW > 0.03f || bow.chineHalfW > 0.03f) {
            b.addOrientedQuad(
                floatArrayOf(-bow.chineHalfW, bow.chineY, bow.z),
                floatArrayOf(bow.chineHalfW, bow.chineY, bow.z),
                floatArrayOf(bow.deckHalfW, bow.deckY, bow.z),
                floatArrayOf(-bow.deckHalfW, bow.deckY, bow.z),
                outwardHintZ = 1f
            )
            b.addOrientedTri(
                floatArrayOf(0f, bow.keelY, bow.z),
                floatArrayOf(bow.chineHalfW, bow.chineY, bow.z),
                floatArrayOf(-bow.chineHalfW, bow.chineY, bow.z),
                outwardHintZ = 1f
            )
        }

        // Stern transom cap (last station)
        val stern = stations.last()
        b.addOrientedQuad(
            floatArrayOf(-stern.chineHalfW, stern.chineY, stern.z),
            floatArrayOf(-stern.deckHalfW, stern.deckY, stern.z),
            floatArrayOf(stern.deckHalfW, stern.deckY, stern.z),
            floatArrayOf(stern.chineHalfW, stern.chineY, stern.z),
            outwardHintZ = -1f
        )
        b.addOrientedTri(
            floatArrayOf(0f, stern.keelY, stern.z),
            floatArrayOf(-stern.chineHalfW, stern.chineY, stern.z),
            floatArrayOf(stern.chineHalfW, stern.chineY, stern.z),
            outwardHintZ = -1f
        )
    }

    private fun addSponsonLoft(b: TriBuilder, stations: Array<FloatArray>, sideSign: Float) {
        for (i in 0 until stations.size - 1) {
            val a = stations[i]
            val c = stations[i + 1]
            val aInTop = floatArrayOf(sideSign * a[1], a[3], a[0])
            val aOutTop = floatArrayOf(sideSign * a[2], a[3] * 0.90f, a[0])
            val aOutChine = floatArrayOf(sideSign * a[2], a[4], a[0])
            val aInKeel = floatArrayOf(sideSign * (a[1] + 0.10f), a[5], a[0])

            val cInTop = floatArrayOf(sideSign * c[1], c[3], c[0])
            val cOutTop = floatArrayOf(sideSign * c[2], c[3] * 0.90f, c[0])
            val cOutChine = floatArrayOf(sideSign * c[2], c[4], c[0])
            val cInKeel = floatArrayOf(sideSign * (c[1] + 0.10f), c[5], c[0])

            b.addOrientedQuad(aInTop, aOutTop, cOutTop, cInTop, outwardHintY = 1f)
            b.addOrientedQuad(aOutTop, aOutChine, cOutChine, cOutTop, outwardHintX = sideSign)
            b.addOrientedQuad(aOutChine, aInKeel, cInKeel, cOutChine, outwardHintY = -1f)
            b.addOrientedQuad(aInKeel, aInTop, cInTop, cInKeel, outwardHintX = -sideSign)
        }
        // Cap front nose tip
        val f = stations.first()
        b.addOrientedQuad(
            floatArrayOf(sideSign * f[1], f[3], f[0]),
            floatArrayOf(sideSign * f[2], f[3] * 0.90f, f[0]),
            floatArrayOf(sideSign * f[2], f[4], f[0]),
            floatArrayOf(sideSign * (f[1] + 0.10f), f[5], f[0]),
            outwardHintZ = 1f
        )
        // Seal aft sponson end-cap so hull is 100% watertight from every angle
        val l = stations.last()
        b.addOrientedQuad(
            floatArrayOf(sideSign * l[1], l[3], l[0]),
            floatArrayOf(sideSign * (l[1] + 0.10f), l[5], l[0]),
            floatArrayOf(sideSign * l[2], l[4], l[0]),
            floatArrayOf(sideSign * l[2], l[3] * 0.90f, l[0]),
            outwardHintZ = -1f
        )
    }

    private fun addBoxLoft(b: TriBuilder, stations: Array<FloatArray>) {
        for (i in 0 until stations.size - 1) {
            val a = stations[i]
            val c = stations[i + 1]
            val aTL = floatArrayOf(-a[1], a[2], a[0])
            val aTR = floatArrayOf(a[1], a[2], a[0])
            val aBL = floatArrayOf(-a[1], a[3], a[0])
            val aBR = floatArrayOf(a[1], a[3], a[0])

            val cTL = floatArrayOf(-c[1], c[2], c[0])
            val cTR = floatArrayOf(c[1], c[2], c[0])
            val cBL = floatArrayOf(-c[1], c[3], c[0])
            val cBR = floatArrayOf(c[1], c[3], c[0])

            b.addOrientedQuad(aTL, aTR, cTR, cTL, outwardHintY = 1f)
            b.addOrientedQuad(aBL, cBL, cBR, aBR, outwardHintY = -1f)
            b.addOrientedQuad(aTR, aBR, cBR, cTR, outwardHintX = 1f)
            b.addOrientedQuad(aTL, cTL, cBL, aBL, outwardHintX = -1f)
        }
        val f = stations.first()
        b.addOrientedQuad(
            floatArrayOf(-f[1], f[3], f[0]), floatArrayOf(f[1], f[3], f[0]),
            floatArrayOf(f[1], f[2], f[0]), floatArrayOf(-f[1], f[2], f[0]),
            outwardHintZ = 1f
        )
        val l = stations.last()
        b.addOrientedQuad(
            floatArrayOf(-l[1], l[3], l[0]), floatArrayOf(-l[1], l[2], l[0]),
            floatArrayOf(l[1], l[2], l[0]), floatArrayOf(l[1], l[3], l[0]),
            outwardHintZ = -1f
        )
    }

    private fun buildLineRailMesh(pts: Array<FloatArray>, deckY: FloatArray): GlMesh {
        val verts = ArrayList<Float>()
        val indices = ArrayList<Int>()
        var idx = 0
        fun addSeg(ax: Float, ay: Float, az: Float, bx: Float, by: Float, bz: Float) {
            verts.add(ax); verts.add(ay); verts.add(az); verts.add(0f); verts.add(1f); verts.add(0f)
            verts.add(bx); verts.add(by); verts.add(bz); verts.add(0f); verts.add(1f); verts.add(0f)
            indices.add(idx++); indices.add(idx++)
        }
        for (side in floatArrayOf(-1f, 1f)) {
            for (i in 0 until pts.size - 1) {
                addSeg(
                    pts[i][0] * side, pts[i][1], pts[i][2],
                    pts[i + 1][0] * side, pts[i + 1][1], pts[i + 1][2]
                )
            }
            for (i in pts.indices) {
                if (i == 0 && side > 0f) continue
                addSeg(
                    pts[i][0] * side, deckY[i], pts[i][2],
                    pts[i][0] * side, pts[i][1], pts[i][2]
                )
            }
        }
        return uploadPosNormalMesh(verts.toFloatArray(), indices.toIntArray(), GLES30.GL_LINES)
    }

    private class TriBuilder {
        private val verts = ArrayList<Float>(1024)
        private val indices = ArrayList<Int>(512)
        private var vCount = 0

        fun addTri(a: FloatArray, b: FloatArray, c: FloatArray) {
            val ux = b[0] - a[0]; val uy = b[1] - a[1]; val uz = b[2] - a[2]
            val vx = c[0] - a[0]; val vy = c[1] - a[1]; val vz = c[2] - a[2]
            var nx = uy * vz - uz * vy
            var ny = uz * vx - ux * vz
            var nz = ux * vy - uy * vx
            val len = sqrt(nx * nx + ny * ny + nz * nz)
            if (len < 1e-6f) return
            nx /= len; ny /= len; nz /= len
            emit(a, nx, ny, nz)
            emit(b, nx, ny, nz)
            emit(c, nx, ny, nz)
        }

        fun addOrientedTri(
            a: FloatArray,
            b: FloatArray,
            c: FloatArray,
            outwardHintX: Float = 0f,
            outwardHintY: Float = 0f,
            outwardHintZ: Float = 0f
        ) {
            val ux = b[0] - a[0]; val uy = b[1] - a[1]; val uz = b[2] - a[2]
            val vx = c[0] - a[0]; val vy = c[1] - a[1]; val vz = c[2] - a[2]
            val nx = uy * vz - uz * vy
            val ny = uz * vx - ux * vz
            val nz = ux * vy - uy * vx
            val dot = nx * outwardHintX + ny * outwardHintY + nz * outwardHintZ
            if (dot < 0f) addTri(a, c, b) else addTri(a, b, c)
        }

        fun addQuad(a: FloatArray, b: FloatArray, c: FloatArray, d: FloatArray) {
            addOrientedTri(a, b, c, outwardHintY = 1f)
            addOrientedTri(a, c, d, outwardHintY = 1f)
        }

        fun addOrientedQuad(
            a: FloatArray,
            b: FloatArray,
            c: FloatArray,
            d: FloatArray,
            outwardHintX: Float = 0f,
            outwardHintY: Float = 0f,
            outwardHintZ: Float = 0f
        ) {
            addOrientedTri(a, b, c, outwardHintX, outwardHintY, outwardHintZ)
            addOrientedTri(a, c, d, outwardHintX, outwardHintY, outwardHintZ)
        }

        fun addBox(cx: Float, cy: Float, cz: Float, sx: Float, sy: Float, sz: Float) {
            val hx = sx * 0.5f; val hy = sy * 0.5f; val hz = sz * 0.5f
            addSlopedPrism(
                xBot = hx, xTop = hx,
                yBot = cy - hy, yTop = cy + hy,
                zBotFront = cz + hz, zBotBack = cz - hz,
                zTopFront = cz + hz, zTopBack = cz - hz,
                cx = cx
            )
        }

        fun addTaperedBox(
            cx: Float,
            yBot: Float,
            yTop: Float,
            zFront: Float,
            zBack: Float,
            wFront: Float,
            wBack: Float
        ) {
            val hf = wFront * 0.5f
            val hb = wBack * 0.5f
            val bfl = floatArrayOf(cx - hf, yBot, zFront)
            val bfr = floatArrayOf(cx + hf, yBot, zFront)
            val bbl = floatArrayOf(cx - hb, yBot, zBack)
            val bbr = floatArrayOf(cx + hb, yBot, zBack)
            val tfl = floatArrayOf(cx - hf, yTop, zFront)
            val tfr = floatArrayOf(cx + hf, yTop, zFront)
            val tbl = floatArrayOf(cx - hb, yTop, zBack)
            val tbr = floatArrayOf(cx + hb, yTop, zBack)
            addOrientedQuad(tfl, tfr, tbr, tbl, outwardHintY = 1f)
            addOrientedQuad(bfl, bbl, bbr, bfr, outwardHintY = -1f)
            addOrientedQuad(bfl, bfr, tfr, tfl, outwardHintZ = 1f)
            addOrientedQuad(bbl, tbl, tbr, bbr, outwardHintZ = -1f)
            addOrientedQuad(bfr, bbr, tbr, tfr, outwardHintX = 1f)
            addOrientedQuad(bfl, tfl, tbl, bbl, outwardHintX = -1f)
        }

        fun addSlopedPrism(
            xBot: Float,
            xTop: Float,
            yBot: Float,
            yTop: Float,
            zBotFront: Float,
            zBotBack: Float,
            zTopFront: Float,
            zTopBack: Float,
            cx: Float = 0f
        ) {
            val bfl = floatArrayOf(cx - xBot, yBot, zBotFront)
            val bfr = floatArrayOf(cx + xBot, yBot, zBotFront)
            val bbl = floatArrayOf(cx - xBot, yBot, zBotBack)
            val bbr = floatArrayOf(cx + xBot, yBot, zBotBack)
            val tfl = floatArrayOf(cx - xTop, yTop, zTopFront)
            val tfr = floatArrayOf(cx + xTop, yTop, zTopFront)
            val tbl = floatArrayOf(cx - xTop, yTop, zTopBack)
            val tbr = floatArrayOf(cx + xTop, yTop, zTopBack)
            addOrientedQuad(tfl, tfr, tbr, tbl, outwardHintY = 1f)
            addOrientedQuad(bfl, bbl, bbr, bfr, outwardHintY = -1f)
            addOrientedQuad(bfl, bfr, tfr, tfl, outwardHintZ = 1f)
            addOrientedQuad(bbl, tbl, tbr, bbr, outwardHintZ = -1f)
            addOrientedQuad(bfr, bbr, tbr, tfr, outwardHintX = 1f)
            addOrientedQuad(bfl, tfl, tbl, bbl, outwardHintX = -1f)
        }

        fun addTube(
            ax: Float, ay: Float, az: Float,
            bx: Float, by: Float, bz: Float,
            radius: Float,
            segments: Int = 6
        ) {
            val dx = bx - ax; val dy = by - ay; val dz = bz - az
            val len = sqrt(dx * dx + dy * dy + dz * dz)
            if (len < 1e-5f) return
            val ux = dx / len; val uy = dy / len; val uz = dz / len
            // Pick stable perpendicular basis
            val refX = if (kotlin.math.abs(uy) > 0.9f) 1f else 0f
            val refY = if (kotlin.math.abs(uy) > 0.9f) 0f else 1f
            val refZ = 0f
            var sx = uy * refZ - uz * refY
            var sy = uz * refX - ux * refZ
            var sz = ux * refY - uy * refX
            val sLen = sqrt(sx * sx + sy * sy + sz * sz).coerceAtLeast(1e-5f)
            sx /= sLen; sy /= sLen; sz /= sLen
            val tx = uy * sz - uz * sy
            val ty = uz * sx - ux * sz
            val tz = ux * sy - uy * sx

            val ringA = Array(segments) { FloatArray(3) }
            val ringB = Array(segments) { FloatArray(3) }
            for (i in 0 until segments) {
                val ang = (2.0 * PI * i / segments).toFloat()
                val ca = cos(ang) * radius
                val sa = sin(ang) * radius
                val ox = sx * ca + tx * sa
                val oy = sy * ca + ty * sa
                val oz = sz * ca + tz * sa
                ringA[i][0] = ax + ox; ringA[i][1] = ay + oy; ringA[i][2] = az + oz
                ringB[i][0] = bx + ox; ringB[i][1] = by + oy; ringB[i][2] = bz + oz
            }
            for (i in 0 until segments) {
                val next = (i + 1) % segments
                val midX = (ringA[i][0] + ringA[next][0]) * 0.5f - ax
                val midY = (ringA[i][1] + ringA[next][1]) * 0.5f - ay
                val midZ = (ringA[i][2] + ringA[next][2]) * 0.5f - az
                addOrientedQuad(ringA[i], ringA[next], ringB[next], ringB[i], midX, midY, midZ)
            }
        }

        fun addSphere(cx: Float, cy: Float, cz: Float, r: Float, stacks: Int, slices: Int) {
            addEllipsoid(cx, cy, cz, r, r, r, stacks, slices)
        }

        fun addEllipsoid(
            cx: Float, cy: Float, cz: Float,
            rx: Float, ry: Float, rz: Float,
            stacks: Int, slices: Int
        ) {
            for (i in 0 until stacks) {
                val p0 = (PI * i / stacks).toFloat()
                val p1 = (PI * (i + 1) / stacks).toFloat()
                for (j in 0 until slices) {
                    val t0 = (2.0 * PI * j / slices).toFloat()
                    val t1 = (2.0 * PI * (j + 1) / slices).toFloat()
                    val v00 = ellipPt(cx, cy, cz, rx, ry, rz, p0, t0)
                    val v10 = ellipPt(cx, cy, cz, rx, ry, rz, p1, t0)
                    val v11 = ellipPt(cx, cy, cz, rx, ry, rz, p1, t1)
                    val v01 = ellipPt(cx, cy, cz, rx, ry, rz, p0, t1)
                    val hx = (v00[0] + v11[0]) * 0.5f - cx
                    val hy = (v00[1] + v11[1]) * 0.5f - cy
                    val hz = (v00[2] + v11[2]) * 0.5f - cz
                    if (i > 0) addOrientedTri(v00, v10, v01, hx, hy, hz)
                    if (i < stacks - 1) addOrientedTri(v10, v11, v01, hx, hy, hz)
                }
            }
        }

        private fun ellipPt(
            cx: Float, cy: Float, cz: Float,
            rx: Float, ry: Float, rz: Float,
            phi: Float, theta: Float
        ): FloatArray {
            val sp = sin(phi)
            return floatArrayOf(
                cx + cos(theta) * sp * rx,
                cy + cos(phi) * ry,
                cz + sin(theta) * sp * rz
            )
        }

        private fun emit(p: FloatArray, nx: Float, ny: Float, nz: Float) {
            verts.add(p[0]); verts.add(p[1]); verts.add(p[2])
            verts.add(nx); verts.add(ny); verts.add(nz)
            indices.add(vCount++)
        }

        fun upload(): GlMesh = uploadPosNormalMesh(verts.toFloatArray(), indices.toIntArray())
    }

    private fun uploadPosNormalMesh(
        verts: FloatArray,
        indices: IntArray,
        drawMode: Int = GLES30.GL_TRIANGLES
    ): GlMesh {
        val vaos = IntArray(1)
        val bufs = IntArray(2)
        GLES30.glGenVertexArrays(1, vaos, 0)
        GLES30.glGenBuffers(2, bufs, 0)

        val fb = ByteBuffer.allocateDirect(verts.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        fb.put(verts).position(0)
        val ib = ByteBuffer.allocateDirect(indices.size * 4).order(ByteOrder.nativeOrder()).asIntBuffer()
        ib.put(indices).position(0)

        GLES30.glBindVertexArray(vaos[0])
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, bufs[0])
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, verts.size * 4, fb, GLES30.GL_STATIC_DRAW)

        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, 24, 0)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 3, GLES30.GL_FLOAT, false, 24, 12)

        GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, bufs[1])
        GLES30.glBufferData(GLES30.GL_ELEMENT_ARRAY_BUFFER, indices.size * 4, ib, GLES30.GL_STATIC_DRAW)

        GLES30.glBindVertexArray(0)
        return GlMesh(vaos[0], bufs[0], bufs[1], indices.size, drawMode)
    }
}
