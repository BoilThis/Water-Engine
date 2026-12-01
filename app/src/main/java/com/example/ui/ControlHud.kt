package com.example.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AddBox
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material.icons.filled.DirectionsBoat
import androidx.compose.material.icons.filled.ExpandLess
import androidx.compose.material.icons.filled.ExpandMore
import androidx.compose.material.icons.filled.Explore
import androidx.compose.material.icons.filled.Flight
import androidx.compose.material.icons.filled.Grain
import androidx.compose.material.icons.filled.Layers
import androidx.compose.material.icons.filled.MyLocation
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Pool
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Sailing
import androidx.compose.material.icons.filled.Science
import androidx.compose.material.icons.filled.TouchApp
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.Water
import androidx.compose.material.icons.filled.WaterDrop
import androidx.compose.material.icons.filled.Waves
import androidx.compose.material.icons.filled.WbSunny
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.engine.model.CameraViewMode
import com.example.engine.model.CloudType
import com.example.engine.model.PropKind
import com.example.engine.model.QualityTier
import com.example.engine.model.SimulationMode
import com.example.engine.model.SimulationParams
import com.example.engine.model.SimulationPreset
import com.example.engine.model.TouchMode
import com.example.engine.model.VesselType
import com.example.engine.model.WaterColorMode
import com.example.engine.physics.BoatHullProfile
import com.example.ui.theme.AbyssalSlate
import com.example.ui.theme.BuoySafetyAmber
import com.example.ui.theme.GlassHairlineBorder
import com.example.ui.theme.GlassPanelElevated
import com.example.ui.theme.GlassPanelSurface
import com.example.ui.theme.IceWhite
import com.example.ui.theme.OceanicCyan
import com.example.ui.theme.SeaMist
import com.example.ui.theme.ShallowReefTeal
import kotlin.math.roundToInt

/**
 * Maritime Instrument Glass HUD overlay floating cleanly over the full-screen 3D viewport.
 */
@Composable
fun ControlHud(
    state: SimulationUiState,
    onSelectMode: (SimulationMode) -> Unit,
    onSelectPreset: (SimulationPreset) -> Unit,
    onSelectVessel: (VesselType) -> Unit,
    onUpdateParams: ((SimulationParams) -> SimulationParams) -> Unit,
    onCycleQuality: () -> Unit,
    onSetQuality: (QualityTier) -> Unit,
    onEnableAutoQuality: () -> Unit,
    onCycleCameraViewMode: () -> Unit,
    onToggleTouchMode: () -> Unit,
    onSpawnProp: (PropKind) -> Unit,
    onClearProps: () -> Unit,
    onToggleBoat: () -> Unit,
    onToggleAnchor: () -> Unit,
    onToggleFollowBoat: () -> Unit,
    onBoatControl: (Float, Float) -> Unit,
    onSkyFlightControl: (Float, Float, Float, Boolean) -> Unit,
    onTogglePaddle: () -> Unit,
    onToggleRain: () -> Unit,
    onTogglePause: () -> Unit,
    onResetScene: () -> Unit,
    onToggleSheet: () -> Unit,
    onSelectTab: (ControlTab) -> Unit,
    modifier: Modifier = Modifier
) {
    BoxWithConstraints(modifier = modifier.fillMaxSize()) {
        val isWideScreen = maxWidth >= 680.dp
        val isTank = state.params.mode == SimulationMode.PARTICLE_TANK

        // 1. Top Mode Switcher & Live Telemetry Bar
        TopTelemetryBar(
            state = state,
            onSelectMode = onSelectMode,
            onCycleQuality = onCycleQuality,
            modifier = Modifier
                .align(Alignment.TopCenter)
                .statusBarsPadding()
                .padding(horizontal = 12.dp, vertical = 10.dp)
                .fillMaxWidth()
        )

        // 2. Floating Right Quick-Action Rail
        QuickActionRail(
            state = state,
            onToggleTouchMode = onToggleTouchMode,
            onCycleCameraViewMode = onCycleCameraViewMode,
            onToggleFollowBoat = onToggleFollowBoat,
            onDropProp = {
                val nextKind = if (state.telemetry.propCount % 2 == 0) PropKind.BUOY else PropKind.CRATE
                onSpawnProp(nextKind)
            },
            onToggleBoatOrPaddle = {
                if (isTank) onTogglePaddle() else onToggleBoat()
            },
            onToggleRain = onToggleRain,
            onTogglePause = onTogglePause,
            onResetScene = onResetScene,
            modifier = Modifier
                .align(Alignment.CenterEnd)
                .padding(end = 12.dp, top = 48.dp, bottom = 88.dp)
        )

        // 2b. Floating Bottom-Left Controls (Sky Free-Flight Drone Stick OR Boat Helm Cluster)
        val isSkyFly = state.params.cameraViewMode == CameraViewMode.SKY_FLY
        AnimatedVisibility(
            visible = !isTank && !state.sheetExpanded && (isSkyFly || state.telemetry.hasBoat),
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier
                .align(Alignment.BottomStart)
                .navigationBarsPadding()
                .padding(start = 12.dp, bottom = if (isWideScreen) 18.dp else 114.dp)
        ) {
            if (isSkyFly) {
                SkyFlightCluster(
                    altitudeMeters = state.telemetry.cameraAltitudeMeters,
                    onSkyFlightControl = onSkyFlightControl
                )
            } else if (state.telemetry.hasBoat) {
                BoatHelmCluster(
                    activeVessel = state.params.vesselType,
                    anchored = state.params.boatAnchored || state.telemetry.boatAnchored,
                    grounded = state.telemetry.boatGrounded,
                    planing = state.telemetry.boatPlaning,
                    airborne = state.telemetry.boatAirborne,
                    autopilot = state.params.boatAutopilot,
                    speedKnots = state.telemetry.boatSpeedKnots,
                    onSelectVessel = onSelectVessel,
                    onBoatControl = onBoatControl,
                    onToggleAnchor = onToggleAnchor
                )
            }
        }

        // 3. Collapsible Glass Control Sheet (Bottom on phones, Right-docked panel on wide tablets)
        val sheetAlignment = if (isWideScreen) Alignment.BottomEnd else Alignment.BottomCenter
        Column(
            horizontalAlignment = if (isWideScreen) Alignment.End else Alignment.CenterHorizontally,
            modifier = Modifier
                .align(sheetAlignment)
                .navigationBarsPadding()
                .padding(horizontal = 12.dp, vertical = 10.dp)
                .then(if (isWideScreen) Modifier.widthIn(max = 390.dp) else Modifier.fillMaxWidth())
        ) {
            state.telemetry.shaderError?.let { err ->
                Surface(
                    color = MaterialTheme.colorScheme.error.copy(alpha = 0.88f),
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier
                        .padding(bottom = 8.dp)
                        .testTag("shader_error_banner")
                ) {
                    Text(
                        text = err,
                        style = MaterialTheme.typography.labelSmall,
                        color = AbyssalSlate,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                    )
                }
            }

            AnimatedVisibility(
                visible = !state.sheetExpanded,
                enter = fadeIn(),
                exit = fadeOut()
            ) {
                GestureHintPill(
                    mode = state.params.mode,
                    touchMode = state.touchMode,
                    cameraViewMode = state.params.cameraViewMode,
                    modifier = Modifier.padding(bottom = 8.dp)
                )
            }

            CollapsibleControlSheet(
                state = state,
                onToggleSheet = onToggleSheet,
                onSelectTab = onSelectTab,
                onSelectPreset = onSelectPreset,
                onSelectVessel = onSelectVessel,
                onUpdateParams = onUpdateParams,
                onSetQuality = onSetQuality,
                onEnableAutoQuality = onEnableAutoQuality,
                onSpawnProp = onSpawnProp,
                onClearProps = onClearProps,
                onToggleBoat = onToggleBoat,
                onToggleAnchor = onToggleAnchor,
                onToggleFollowBoat = onToggleFollowBoat,
                onResetScene = onResetScene
            )
        }
    }
}

@Composable
private fun TopTelemetryBar(
    state: SimulationUiState,
    onSelectMode: (SimulationMode) -> Unit,
    onCycleQuality: () -> Unit,
    modifier: Modifier = Modifier
) {
    Row(
        modifier = modifier,
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        // Segmented Mode Pill
        Surface(
            color = GlassPanelSurface,
            shape = RoundedCornerShape(24.dp),
            border = BorderStroke(1.dp, GlassHairlineBorder)
        ) {
            Row(
                modifier = Modifier.padding(4.dp),
                horizontalArrangement = Arrangement.spacedBy(2.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                ModeChip(
                    label = stringResource(R.string.mode_coastal),
                    icon = Icons.Filled.Water,
                    selected = state.params.mode == SimulationMode.COASTAL_SHORE,
                    testTag = "mode_coastal_button",
                    onClick = { onSelectMode(SimulationMode.COASTAL_SHORE) }
                )
                ModeChip(
                    label = stringResource(R.string.mode_ocean),
                    icon = Icons.Filled.Waves,
                    selected = state.params.mode == SimulationMode.OPEN_OCEAN,
                    testTag = "mode_ocean_button",
                    onClick = { onSelectMode(SimulationMode.OPEN_OCEAN) }
                )
                ModeChip(
                    label = stringResource(R.string.mode_particle_tank),
                    icon = Icons.Filled.Science,
                    selected = state.params.mode == SimulationMode.PARTICLE_TANK,
                    testTag = "mode_tank_button",
                    onClick = { onSelectMode(SimulationMode.PARTICLE_TANK) }
                )
            }
        }

        Spacer(modifier = Modifier.width(8.dp))

        // Compact FPS + Quality Tier Telemetry Badge
        Surface(
            color = GlassPanelSurface,
            shape = RoundedCornerShape(20.dp),
            border = BorderStroke(1.dp, GlassHairlineBorder),
            modifier = Modifier
                .testTag("quality_telemetry_pill")
                .clip(RoundedCornerShape(20.dp))
                .clickable(onClick = onCycleQuality)
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                val fpsColor = when {
                    state.telemetry.fps >= 45 -> ShallowReefTeal
                    state.telemetry.fps >= 28 -> BuoySafetyAmber
                    else -> MaterialTheme.colorScheme.error
                }
                Box(
                    modifier = Modifier
                        .size(7.dp)
                        .clip(CircleShape)
                        .background(fpsColor)
                )
                Text(
                    text = "${state.telemetry.fps} FPS",
                    style = MaterialTheme.typography.labelMedium,
                    color = IceWhite
                )
                val tierLabel = if (state.params.autoQualityEnabled) {
                    "AUTO·${state.telemetry.qualityTier.label}"
                } else {
                    state.params.qualityTier.label
                }
                Text(
                    text = tierLabel,
                    style = MaterialTheme.typography.labelSmall,
                    color = OceanicCyan
                )
            }
        }
    }
}

@Composable
private fun ModeChip(
    label: String,
    icon: ImageVector,
    selected: Boolean,
    testTag: String,
    onClick: () -> Unit
) {
    val bgColor = if (selected) OceanicCyan else Color.Transparent
    val contentColor = if (selected) AbyssalSlate else SeaMist
    Row(
        modifier = Modifier
            .testTag(testTag)
            .heightIn(min = 40.dp)
            .clip(RoundedCornerShape(20.dp))
            .background(bgColor)
            .clickable(onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(5.dp)
    ) {
        Icon(
            imageVector = icon,
            contentDescription = label,
            tint = contentColor,
            modifier = Modifier.size(16.dp)
        )
        Text(
            text = label,
            style = MaterialTheme.typography.labelLarge,
            color = contentColor,
            maxLines = 1
        )
    }
}

@Composable
private fun QuickActionRail(
    state: SimulationUiState,
    onToggleTouchMode: () -> Unit,
    onCycleCameraViewMode: () -> Unit,
    onToggleFollowBoat: () -> Unit,
    onDropProp: () -> Unit,
    onToggleBoatOrPaddle: () -> Unit,
    onToggleRain: () -> Unit,
    onTogglePause: () -> Unit,
    onResetScene: () -> Unit,
    modifier: Modifier = Modifier
) {
    val isTank = state.params.mode == SimulationMode.PARTICLE_TANK
    Column(
        modifier = modifier,
        verticalArrangement = Arrangement.spacedBy(8.dp),
        horizontalAlignment = Alignment.End
    ) {
        QuickToolButton(
            icon = if (state.touchMode == TouchMode.STIR_WATER) Icons.Filled.TouchApp else Icons.Filled.CameraAlt,
            contentDescription = stringResource(R.string.cd_touch_mode),
            active = state.touchMode == TouchMode.STIR_WATER,
            activeColor = ShallowReefTeal,
            testTag = "quick_touch_mode_button",
            onClick = onToggleTouchMode
        )

        if (!isTank) {
            val camIcon = when (state.params.cameraViewMode) {
                CameraViewMode.CAPTAIN_FPV -> Icons.Filled.Explore
                CameraViewMode.SKY_FLY -> Icons.Filled.Flight
                CameraViewMode.WATERLINE_SPLIT -> Icons.Filled.Water
                else -> Icons.Filled.Pool
            }
            QuickToolButton(
                icon = camIcon,
                contentDescription = stringResource(R.string.cd_camera_view_mode),
                active = state.params.cameraViewMode != CameraViewMode.ORBIT,
                activeColor = ShallowReefTeal,
                testTag = "quick_camera_dive_button",
                onClick = onCycleCameraViewMode
            )

            QuickToolButton(
                icon = Icons.Filled.MyLocation,
                contentDescription = stringResource(R.string.cd_follow_boat),
                active = state.params.followBoatCamera,
                activeColor = ShallowReefTeal,
                testTag = "quick_follow_boat_button",
                onClick = onToggleFollowBoat
            )
        }

        QuickToolButton(
            icon = Icons.Filled.AddBox,
            contentDescription = stringResource(R.string.cd_drop_object),
            active = false,
            activeColor = BuoySafetyAmber,
            iconTint = BuoySafetyAmber,
            testTag = "quick_drop_prop_button",
            onClick = onDropProp
        )

        QuickToolButton(
            icon = if (isTank) Icons.Filled.Waves else Icons.Filled.DirectionsBoat,
            contentDescription = stringResource(R.string.cd_toggle_boat),
            active = if (isTank) state.params.paddleEnabled else state.params.boatAutopilot,
            activeColor = OceanicCyan,
            testTag = "quick_boat_paddle_button",
            onClick = onToggleBoatOrPaddle
        )

        if (!isTank) {
            QuickToolButton(
                icon = Icons.Filled.Grain,
                contentDescription = stringResource(R.string.cd_toggle_rain),
                active = state.params.rainEnabled,
                activeColor = OceanicCyan,
                testTag = "quick_rain_button",
                onClick = onToggleRain
            )
        }

        QuickToolButton(
            icon = if (state.params.paused) Icons.Filled.PlayArrow else Icons.Filled.Pause,
            contentDescription = stringResource(R.string.cd_toggle_pause),
            active = state.params.paused,
            activeColor = BuoySafetyAmber,
            testTag = "quick_pause_button",
            onClick = onTogglePause
        )

        QuickToolButton(
            icon = Icons.Filled.Refresh,
            contentDescription = stringResource(R.string.cd_reset_scene),
            active = false,
            activeColor = OceanicCyan,
            testTag = "quick_reset_button",
            onClick = onResetScene
        )
    }
}

@Composable
private fun QuickToolButton(
    icon: ImageVector,
    contentDescription: String,
    active: Boolean,
    activeColor: Color,
    iconTint: Color = IceWhite,
    testTag: String,
    onClick: () -> Unit
) {
    Surface(
        color = if (active) activeColor else GlassPanelSurface,
        shape = RoundedCornerShape(16.dp),
        border = BorderStroke(1.dp, if (active) activeColor else GlassHairlineBorder),
        modifier = Modifier
            .testTag(testTag)
            .size(48.dp)
            .clip(RoundedCornerShape(16.dp))
            .clickable(onClick = onClick)
    ) {
        Box(contentAlignment = Alignment.Center) {
            Icon(
                imageVector = icon,
                contentDescription = contentDescription,
                tint = if (active) AbyssalSlate else iconTint,
                modifier = Modifier.size(22.dp)
            )
        }
    }
}

@Composable
private fun GestureHintPill(
    mode: SimulationMode,
    touchMode: TouchMode,
    cameraViewMode: CameraViewMode,
    modifier: Modifier = Modifier
) {
    val hint = when {
        cameraViewMode == CameraViewMode.SKY_FLY -> stringResource(R.string.hint_sky_fly)
        touchMode == TouchMode.STIR_WATER && mode == SimulationMode.PARTICLE_TANK -> stringResource(R.string.hint_stir_tank)
        touchMode == TouchMode.STIR_WATER -> stringResource(R.string.hint_stir_ocean)
        cameraViewMode == CameraViewMode.CAPTAIN_FPV -> stringResource(R.string.hint_captain)
        cameraViewMode == CameraViewMode.WATERLINE_SPLIT -> stringResource(R.string.hint_split)
        cameraViewMode == CameraViewMode.UNDERWATER -> stringResource(R.string.hint_dive)
        else -> stringResource(R.string.hint_orbit)
    }
    Surface(
        color = AbyssalSlate.copy(alpha = 0.62f),
        shape = RoundedCornerShape(16.dp),
        border = BorderStroke(1.dp, GlassHairlineBorder.copy(alpha = 0.5f)),
        modifier = modifier
    ) {
        Text(
            text = hint,
            style = MaterialTheme.typography.bodySmall,
            color = SeaMist,
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp)
        )
    }
}

@Composable
private fun CollapsibleControlSheet(
    state: SimulationUiState,
    onToggleSheet: () -> Unit,
    onSelectTab: (ControlTab) -> Unit,
    onSelectPreset: (SimulationPreset) -> Unit,
    onSelectVessel: (VesselType) -> Unit,
    onUpdateParams: ((SimulationParams) -> SimulationParams) -> Unit,
    onSetQuality: (QualityTier) -> Unit,
    onEnableAutoQuality: () -> Unit,
    onSpawnProp: (PropKind) -> Unit,
    onClearProps: () -> Unit,
    onToggleBoat: () -> Unit,
    onToggleAnchor: () -> Unit,
    onToggleFollowBoat: () -> Unit,
    onResetScene: () -> Unit
) {
    val presetName = presetTitle(state.params.activePreset)

    Surface(
        color = GlassPanelElevated,
        shape = RoundedCornerShape(24.dp),
        border = BorderStroke(1.dp, GlassHairlineBorder),
        modifier = Modifier
            .fillMaxWidth()
            .animateContentSize(
                animationSpec = spring(
                    dampingRatio = Spring.DampingRatioNoBouncy,
                    stiffness = Spring.StiffnessMediumLow
                )
            )
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            // Sheet Handle Header (Always visible, 48dp+ touch target)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .testTag("toggle_controls_sheet_button")
                    .clickable(onClick = onToggleSheet)
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Icon(
                        imageVector = Icons.Filled.Tune,
                        contentDescription = stringResource(R.string.cd_toggle_sheet),
                        tint = OceanicCyan,
                        modifier = Modifier.size(20.dp)
                    )
                    Column {
                        Text(
                            text = presetName,
                            style = MaterialTheme.typography.titleMedium,
                            color = IceWhite,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        val subtitle = if (state.params.mode == SimulationMode.PARTICLE_TANK) {
                            "${state.telemetry.particleCount} PBF Particles • ${state.params.pbfSubsteps} substeps"
                        } else {
                            "Wind ${state.params.windSpeed.roundToInt()} m/s • Wave ${"%.1f".format(state.params.waveHeight)}m • ${state.telemetry.propCount} props"
                        }
                        Text(
                            text = subtitle,
                            style = MaterialTheme.typography.labelSmall,
                            color = SeaMist
                        )
                    }
                }

                Icon(
                    imageVector = if (state.sheetExpanded) Icons.Filled.ExpandMore else Icons.Filled.ExpandLess,
                    contentDescription = stringResource(R.string.cd_toggle_sheet),
                    tint = IceWhite,
                    modifier = Modifier.size(24.dp)
                )
            }

            if (state.sheetExpanded) {
                HorizontalDivider(color = GlassHairlineBorder)

                // Four concise tabs
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 10.dp, vertical = 8.dp),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    SheetTabChip(
                        label = stringResource(R.string.tab_presets),
                        icon = Icons.Filled.Layers,
                        selected = state.activeTab == ControlTab.PRESETS,
                        testTag = "tab_presets_button",
                        modifier = Modifier.weight(1f),
                        onClick = { onSelectTab(ControlTab.PRESETS) }
                    )
                    SheetTabChip(
                        label = stringResource(R.string.tab_waves),
                        icon = Icons.Filled.Waves,
                        selected = state.activeTab == ControlTab.PHYSICS,
                        testTag = "tab_physics_button",
                        modifier = Modifier.weight(1f),
                        onClick = { onSelectTab(ControlTab.PHYSICS) }
                    )
                    SheetTabChip(
                        label = stringResource(R.string.tab_optics),
                        icon = Icons.Filled.WbSunny,
                        selected = state.activeTab == ControlTab.OPTICS,
                        testTag = "tab_optics_button",
                        modifier = Modifier.weight(1f),
                        onClick = { onSelectTab(ControlTab.OPTICS) }
                    )
                    SheetTabChip(
                        label = stringResource(R.string.tab_props),
                        icon = Icons.Filled.Sailing,
                        selected = state.activeTab == ControlTab.OBJECTS,
                        testTag = "tab_objects_button",
                        modifier = Modifier.weight(1f),
                        onClick = { onSelectTab(ControlTab.OBJECTS) }
                    )
                }

                // Scrollable Tab Body (capped height so live 3D water remains visible above)
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(max = 265.dp)
                        .verticalScroll(rememberScrollState())
                        .padding(start = 14.dp, end = 14.dp, bottom = 14.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    when (state.activeTab) {
                        ControlTab.PRESETS -> PresetsTabContent(
                            activePreset = state.params.activePreset,
                            onSelectPreset = onSelectPreset
                        )
                        ControlTab.PHYSICS -> PhysicsTabContent(
                            params = state.params,
                            onUpdateParams = onUpdateParams,
                            onSetQuality = onSetQuality,
                            onEnableAutoQuality = onEnableAutoQuality
                        )
                        ControlTab.OPTICS -> OpticsTabContent(
                            params = state.params,
                            onUpdateParams = onUpdateParams
                        )
                        ControlTab.OBJECTS -> ObjectsTabContent(
                            params = state.params,
                            onSelectVessel = onSelectVessel,
                            onUpdateParams = onUpdateParams,
                            onSpawnProp = onSpawnProp,
                            onClearProps = onClearProps,
                            onToggleBoat = onToggleBoat,
                            onToggleAnchor = onToggleAnchor,
                            onToggleFollowBoat = onToggleFollowBoat,
                            onResetScene = onResetScene
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun SheetTabChip(
    label: String,
    icon: ImageVector,
    selected: Boolean,
    testTag: String,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    val bg = if (selected) OceanicCyan.copy(alpha = 0.22f) else Color.Transparent
    val border = if (selected) OceanicCyan else Color.Transparent
    val tint = if (selected) OceanicCyan else SeaMist

    Column(
        modifier = modifier
            .testTag(testTag)
            .heightIn(min = 48.dp)
            .clip(RoundedCornerShape(14.dp))
            .background(bg)
            .border(1.dp, border, RoundedCornerShape(14.dp))
            .clickable(onClick = onClick)
            .padding(vertical = 6.dp, horizontal = 4.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center
    ) {
        Icon(imageVector = icon, contentDescription = label, tint = tint, modifier = Modifier.size(17.dp))
        Spacer(modifier = Modifier.height(2.dp))
        Text(text = label, style = MaterialTheme.typography.bodySmall, color = tint, maxLines = 1)
    }
}

@Composable
private fun PresetsTabContent(
    activePreset: SimulationPreset,
    onSelectPreset: (SimulationPreset) -> Unit
) {
    val items = listOf(
        Triple(SimulationPreset.TROPICAL_COVE, R.string.preset_tropical_cove, R.string.preset_tropical_cove_desc),
        Triple(SimulationPreset.GOLDEN_HOUR, R.string.preset_golden_hour, R.string.preset_golden_hour_desc),
        Triple(SimulationPreset.OPEN_OCEAN, R.string.preset_open_ocean, R.string.preset_open_ocean_desc),
        Triple(SimulationPreset.ATLANTIC_STORM, R.string.preset_atlantic_storm, R.string.preset_atlantic_storm_desc),
        Triple(SimulationPreset.DAM_BREAK, R.string.preset_dam_break, R.string.preset_dam_break_desc),
        Triple(SimulationPreset.WAVE_CHAMBER, R.string.preset_wave_chamber, R.string.preset_wave_chamber_desc)
    )
    items.forEach { (preset, titleRes, descRes) ->
        val selected = preset == activePreset
        val accent = when (preset) {
            SimulationPreset.TROPICAL_COVE -> ShallowReefTeal
            SimulationPreset.GOLDEN_HOUR, SimulationPreset.ATLANTIC_STORM -> BuoySafetyAmber
            else -> OceanicCyan
        }
        Surface(
            color = if (selected) accent.copy(alpha = 0.16f) else AbyssalSlate.copy(alpha = 0.55f),
            shape = RoundedCornerShape(16.dp),
            border = BorderStroke(1.dp, if (selected) accent else GlassHairlineBorder),
            modifier = Modifier
                .fillMaxWidth()
                .testTag("preset_${preset.titleResKey}_card")
                .clip(RoundedCornerShape(16.dp))
                .clickable { onSelectPreset(preset) }
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(
                            text = stringResource(titleRes),
                            style = MaterialTheme.typography.titleSmall,
                            color = IceWhite,
                            fontWeight = FontWeight.SemiBold
                        )
                        Text(
                            text = preset.mode.name.replace("_", " "),
                            style = MaterialTheme.typography.labelSmall,
                            color = accent
                        )
                    }
                    Spacer(modifier = Modifier.height(2.dp))
                    Text(
                        text = stringResource(descRes),
                        style = MaterialTheme.typography.bodySmall,
                        color = SeaMist
                    )
                }
                Icon(
                    imageVector = Icons.Filled.ChevronRight,
                    contentDescription = null,
                    tint = if (selected) accent else SeaMist,
                    modifier = Modifier.size(20.dp)
                )
            }
        }
    }
}

@Composable
private fun PhysicsTabContent(
    params: SimulationParams,
    onUpdateParams: ((SimulationParams) -> SimulationParams) -> Unit,
    onSetQuality: (QualityTier) -> Unit,
    onEnableAutoQuality: () -> Unit
) {
    if (params.mode == SimulationMode.PARTICLE_TANK) {
        ToggleRow(
            label = stringResource(R.string.label_tank_liquid_surface),
            checked = params.tankLiquidSurface,
            testTag = "switch_tank_liquid_surface",
            onCheckedChange = { on -> onUpdateParams { it.copy(tankLiquidSurface = on) } }
        )
        ParamSliderRow(
            label = stringResource(R.string.label_pbf_substeps),
            valueText = "${params.pbfSubsteps}x",
            value = params.pbfSubsteps.toFloat(),
            range = 2f..5f,
            steps = 2,
            testTag = "slider_pbf_substeps",
            onValueChange = { v -> onUpdateParams { it.copy(pbfSubsteps = v.roundToInt()) } }
        )
        ParamSliderRow(
            label = stringResource(R.string.label_surface_tension),
            valueText = "${(params.surfaceTension * 100).roundToInt()}%",
            value = params.surfaceTension,
            range = 0f..1f,
            testTag = "slider_surface_tension",
            onValueChange = { v -> onUpdateParams { it.copy(surfaceTension = v) } }
        )
        ParamSliderRow(
            label = stringResource(R.string.label_viscosity),
            valueText = "${"%.2f".format(params.viscosity)}",
            value = params.viscosity,
            range = 0.02f..0.45f,
            testTag = "slider_viscosity",
            onValueChange = { v -> onUpdateParams { it.copy(viscosity = v) } }
        )
        ToggleRow(
            label = stringResource(R.string.action_toggle_paddle),
            checked = params.paddleEnabled,
            testTag = "switch_wave_paddle",
            onCheckedChange = { on -> onUpdateParams { it.copy(paddleEnabled = on) } }
        )
    } else {
        ParamSliderRow(
            label = stringResource(R.string.label_wind_speed),
            valueText = "${"%.1f".format(params.windSpeed)} m/s",
            value = params.windSpeed,
            range = 1.5f..28f,
            testTag = "slider_wind_speed",
            onValueChange = { v -> onUpdateParams { it.copy(windSpeed = v) } }
        )
        ParamSliderRow(
            label = stringResource(R.string.label_wave_height),
            valueText = "${"%.2f".format(params.waveHeight)} m",
            value = params.waveHeight,
            range = 0.15f..2.3f,
            testTag = "slider_wave_height",
            onValueChange = { v -> onUpdateParams { it.copy(waveHeight = v) } }
        )
        ParamSliderRow(
            label = stringResource(R.string.label_choppiness),
            valueText = "${(params.choppiness * 100).roundToInt()}%",
            value = params.choppiness,
            range = 0.1f..1.35f,
            testTag = "slider_choppiness",
            onValueChange = { v -> onUpdateParams { it.copy(choppiness = v) } }
        )
        ParamSliderRow(
            label = stringResource(R.string.label_wind_dir),
            valueText = "${params.windDirectionDeg.roundToInt()}°",
            value = params.windDirectionDeg,
            range = 0f..360f,
            testTag = "slider_wind_dir",
            onValueChange = { v -> onUpdateParams { it.copy(windDirectionDeg = v) } }
        )
        ParamSliderRow(
            label = stringResource(R.string.label_peak_wavelength),
            valueText = "${params.peakWavelengthM.roundToInt()} m",
            value = params.peakWavelengthM,
            range = 12f..160f,
            testTag = "slider_peak_wavelength",
            onValueChange = { v -> onUpdateParams { it.copy(peakWavelengthM = v) } }
        )
        ParamSliderRow(
            label = stringResource(R.string.label_cross_wind),
            valueText = "${(params.crossWind * 100).roundToInt()}%",
            value = params.crossWind,
            range = 0f..1f,
            testTag = "slider_cross_wind",
            onValueChange = { v -> onUpdateParams { it.copy(crossWind = v) } }
        )
        ParamSliderRow(
            label = stringResource(R.string.label_foam_decay),
            valueText = "${"%.1f".format(params.foamDecayTime)} s",
            value = params.foamDecayTime,
            range = 0.6f..10f,
            testTag = "slider_foam_decay",
            onValueChange = { v -> onUpdateParams { it.copy(foamDecayTime = v) } }
        )
    }

    // Scalable Quality LOD Selector with AUTO 60 FPS Adaptive Mode
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(
            text = stringResource(R.string.label_quality_tier),
            style = MaterialTheme.typography.bodyMedium,
            color = IceWhite
        )
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            val autoSelected = params.autoQualityEnabled
            Surface(
                color = if (autoSelected) ShallowReefTeal else AbyssalSlate.copy(alpha = 0.65f),
                shape = RoundedCornerShape(12.dp),
                border = BorderStroke(1.dp, if (autoSelected) ShallowReefTeal else GlassHairlineBorder),
                modifier = Modifier
                    .weight(1f)
                    .heightIn(min = 42.dp)
                    .testTag("quality_auto_button")
                    .clip(RoundedCornerShape(12.dp))
                    .clickable(onClick = onEnableAutoQuality)
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Text(
                        text = stringResource(R.string.quality_auto).uppercase(),
                        style = MaterialTheme.typography.labelLarge,
                        color = if (autoSelected) AbyssalSlate else IceWhite
                    )
                }
            }
            QualityTier.entries.forEach { tier ->
                val selected = !params.autoQualityEnabled && tier == params.qualityTier
                Surface(
                    color = if (selected) OceanicCyan else AbyssalSlate.copy(alpha = 0.65f),
                    shape = RoundedCornerShape(12.dp),
                    border = BorderStroke(1.dp, if (selected) OceanicCyan else GlassHairlineBorder),
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 42.dp)
                        .testTag("quality_${tier.name.lowercase()}_button")
                        .clip(RoundedCornerShape(12.dp))
                        .clickable { onSetQuality(tier) }
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Text(
                            text = tier.label,
                            style = MaterialTheme.typography.labelLarge,
                            color = if (selected) AbyssalSlate else IceWhite
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun OpticsTabContent(
    params: SimulationParams,
    onUpdateParams: ((SimulationParams) -> SimulationParams) -> Unit
) {
    // 1. Sky & 24-Hour Atmosphere Section
    SectionHeaderText(text = stringResource(R.string.section_sky_atmosphere))
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        val presetsTod = listOf(
            Triple("Dawn", "tod_dawn_button", Triple(3f, 92f, 0.54f)),
            Triple("Noon", "tod_noon_button", Triple(54f, 195f, 0.34f)),
            Triple("Golden", "tod_golden_button", Triple(8f, 228f, 0.62f)),
            Triple("Dusk", "tod_dusk_button", Triple(-2.5f, 248f, 0.66f)),
            Triple("Night", "tod_night_button", Triple(-13f, 275f, 0.38f))
        )
        presetsTod.forEach { (label, tag, cfg) ->
            val selected = kotlin.math.abs(params.sunElevationDeg - cfg.first) < 4.5f
            OpticsChoiceChip(
                label = label,
                selected = selected,
                accentColor = if (cfg.first < 0f) ShallowReefTeal else BuoySafetyAmber,
                testTag = tag,
                onClick = {
                    onUpdateParams {
                        it.copy(
                            sunElevationDeg = cfg.first,
                            sunAzimuthDeg = cfg.second,
                            atmosphereHaze = cfg.third
                        )
                    }
                }
            )
        }
    }

    val sunPhase = when {
        params.sunElevationDeg < -6f -> "Night"
        params.sunElevationDeg < 3f -> "Twilight"
        params.sunElevationDeg < 15f -> "Golden"
        else -> "Day"
    }
    ParamSliderRow(
        label = stringResource(R.string.label_sun_elevation),
        valueText = "${params.sunElevationDeg.roundToInt()}° · $sunPhase",
        value = params.sunElevationDeg,
        range = -18f..80f,
        testTag = "slider_sun_elevation",
        onValueChange = { v -> onUpdateParams { it.copy(sunElevationDeg = v) } }
    )
    ParamSliderRow(
        label = stringResource(R.string.label_sun_azimuth),
        valueText = "${params.sunAzimuthDeg.roundToInt()}°",
        value = params.sunAzimuthDeg,
        range = 0f..360f,
        testTag = "slider_sun_azimuth",
        onValueChange = { v -> onUpdateParams { it.copy(sunAzimuthDeg = v) } }
    )

    HorizontalDivider(color = GlassHairlineBorder.copy(alpha = 0.65f))

    // 2. Volumetric Clouds Section
    SectionHeaderText(text = stringResource(R.string.section_volumetric_clouds))
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        CloudType.entries.forEach { type ->
            val selected = params.cloudType == type
            OpticsChoiceChip(
                label = type.label,
                selected = selected,
                accentColor = OceanicCyan,
                testTag = "cloud_type_${type.name.lowercase()}_button",
                onClick = { onUpdateParams { it.copy(cloudType = type) } }
            )
        }
    }
    ParamSliderRow(
        label = stringResource(R.string.label_cloud_coverage),
        valueText = "${(params.cloudCoverage * 100).roundToInt()}%",
        value = params.cloudCoverage,
        range = 0.0f..1.0f,
        testTag = "slider_cloud_coverage",
        onValueChange = { v -> onUpdateParams { it.copy(cloudCoverage = v) } }
    )
    ParamSliderRow(
        label = stringResource(R.string.label_cloud_altitude),
        valueText = "${(params.cloudAltitude * 100).roundToInt()}%",
        value = params.cloudAltitude,
        range = 0.0f..1.0f,
        testTag = "slider_cloud_altitude",
        onValueChange = { v -> onUpdateParams { it.copy(cloudAltitude = v) } }
    )
    ParamSliderRow(
        label = stringResource(R.string.label_atmosphere_haze),
        valueText = "${(params.atmosphereHaze * 100).roundToInt()}%",
        value = params.atmosphereHaze,
        range = 0.0f..1.0f,
        testTag = "slider_atmosphere_haze",
        onValueChange = { v -> onUpdateParams { it.copy(atmosphereHaze = v) } }
    )
    ToggleRow(
        label = stringResource(R.string.label_cloud_shadows),
        checked = params.cloudShadowsEnabled,
        testTag = "switch_cloud_shadows",
        onCheckedChange = { on -> onUpdateParams { it.copy(cloudShadowsEnabled = on) } }
    )

    HorizontalDivider(color = GlassHairlineBorder.copy(alpha = 0.65f))

    // 3. Water Optics Section
    SectionHeaderText(text = stringResource(R.string.section_water_optics))
    ParamSliderRow(
        label = stringResource(R.string.label_fresnel),
        valueText = "${(params.fresnelStrength * 100).roundToInt()}%",
        value = params.fresnelStrength,
        range = 0.2f..1.4f,
        testTag = "slider_fresnel",
        onValueChange = { v -> onUpdateParams { it.copy(fresnelStrength = v) } }
    )
    ParamSliderRow(
        label = stringResource(R.string.label_surface_detail),
        valueText = "${(params.surfaceDetail * 100).roundToInt()}%",
        value = params.surfaceDetail,
        range = 0.0f..1.0f,
        testTag = "slider_surface_detail",
        onValueChange = { v -> onUpdateParams { it.copy(surfaceDetail = v) } }
    )
    ParamSliderRow(
        label = stringResource(R.string.label_foam_threshold),
        valueText = "${((1f - params.foamThreshold) * 100).roundToInt()}%",
        value = 1f - params.foamThreshold,
        range = 0.08f..0.85f,
        testTag = "slider_foam_lace",
        onValueChange = { v -> onUpdateParams { it.copy(foamThreshold = (1f - v).coerceIn(0.15f, 0.92f)) } }
    )
    ParamSliderRow(
        label = stringResource(R.string.label_sss),
        valueText = "${(params.subsurfaceIntensity * 100).roundToInt()}%",
        value = params.subsurfaceIntensity,
        range = 0f..1.5f,
        testTag = "slider_sss",
        onValueChange = { v -> onUpdateParams { it.copy(subsurfaceIntensity = v) } }
    )
    ParamSliderRow(
        label = stringResource(R.string.label_caustics),
        valueText = "${(params.causticIntensity * 100).roundToInt()}%",
        value = params.causticIntensity,
        range = 0f..1.8f,
        testTag = "slider_caustics",
        onValueChange = { v -> onUpdateParams { it.copy(causticIntensity = v) } }
    )
    ParamSliderRow(
        label = stringResource(R.string.label_water_clarity),
        valueText = "${(params.waterClarity * 100).roundToInt()}%",
        value = params.waterClarity,
        range = 0.2f..1.0f,
        testTag = "slider_water_clarity",
        onValueChange = { v -> onUpdateParams { it.copy(waterClarity = v) } }
    )
    ToggleRow(
        label = stringResource(R.string.label_jerlov),
        checked = params.colorMode == WaterColorMode.JERLOV,
        testTag = "switch_jerlov",
        onCheckedChange = { on ->
            onUpdateParams {
                it.copy(colorMode = if (on) WaterColorMode.JERLOV else WaterColorMode.ARTIST)
            }
        }
    )
    ToggleRow(
        label = stringResource(R.string.label_ssr),
        checked = params.ssrEnabled,
        testTag = "switch_ssr",
        onCheckedChange = { on -> onUpdateParams { it.copy(ssrEnabled = on) } }
    )
    ParamSliderRow(
        label = stringResource(R.string.label_god_rays),
        valueText = "${(params.godRaysIntensity * 100).roundToInt()}%",
        value = params.godRaysIntensity,
        range = 0f..1.5f,
        testTag = "slider_god_rays",
        onValueChange = { v -> onUpdateParams { it.copy(godRaysIntensity = v) } }
    )
}

@Composable
private fun SectionHeaderText(text: String) {
    Text(
        text = text.uppercase(),
        style = MaterialTheme.typography.labelSmall,
        color = OceanicCyan,
        fontWeight = FontWeight.SemiBold,
        modifier = Modifier.padding(top = 2.dp)
    )
}

@Composable
private fun OpticsChoiceChip(
    label: String,
    selected: Boolean,
    accentColor: Color,
    testTag: String,
    onClick: () -> Unit
) {
    Surface(
        color = if (selected) accentColor else AbyssalSlate.copy(alpha = 0.62f),
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(1.dp, if (selected) accentColor else GlassHairlineBorder),
        modifier = Modifier
            .heightIn(min = 48.dp)
            .testTag(testTag)
            .clip(RoundedCornerShape(12.dp))
            .clickable(onClick = onClick)
    ) {
        Box(
            contentAlignment = Alignment.Center,
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp)
        ) {
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium,
                color = if (selected) AbyssalSlate else IceWhite,
                fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                maxLines = 1
            )
        }
    }
}

@Composable
private fun ObjectsTabContent(
    params: SimulationParams,
    onSelectVessel: (VesselType) -> Unit,
    onUpdateParams: ((SimulationParams) -> SimulationParams) -> Unit,
    onSpawnProp: (PropKind) -> Unit,
    onClearProps: () -> Unit,
    onToggleBoat: () -> Unit,
    onToggleAnchor: () -> Unit,
    onToggleFollowBoat: () -> Unit,
    onResetScene: () -> Unit
) {
    if (params.mode == SimulationMode.PARTICLE_TANK) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            FilledTonalButton(
                onClick = onResetScene,
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = OceanicCyan.copy(alpha = 0.22f),
                    contentColor = IceWhite
                ),
                modifier = Modifier
                    .weight(1f)
                    .heightIn(min = 48.dp)
                    .testTag("tank_drop_dam_button")
            ) {
                Icon(Icons.Filled.WaterDrop, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text(stringResource(R.string.action_trigger_dam))
            }
            OutlinedButton(
                onClick = { onSpawnProp(PropKind.BUOY) },
                border = BorderStroke(1.dp, BuoySafetyAmber),
                colors = ButtonDefaults.outlinedButtonColors(contentColor = BuoySafetyAmber),
                modifier = Modifier
                    .weight(1f)
                    .heightIn(min = 48.dp)
                    .testTag("tank_drop_balls_button")
            ) {
                Text(stringResource(R.string.action_drop_prop))
            }
        }
        ToggleRow(
            label = stringResource(R.string.action_toggle_paddle),
            checked = params.paddleEnabled,
            testTag = "objects_switch_paddle",
            onCheckedChange = { on -> onUpdateParams { it.copy(paddleEnabled = on) } }
        )
    } else {
        // Active Vessel Fleet Selector (2x2 Maritime Glass grid)
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(
                text = stringResource(R.string.label_active_vessel),
                style = MaterialTheme.typography.bodyMedium,
                color = IceWhite
            )
            val vessels = VesselType.entries
            for (rowIndex in 0 until 2) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    for (colIndex in 0 until 2) {
                        val vessel = vessels[rowIndex * 2 + colIndex]
                        val selected = params.vesselType == vessel
                        Surface(
                            color = if (selected) OceanicCyan.copy(alpha = 0.22f) else AbyssalSlate.copy(alpha = 0.58f),
                            shape = RoundedCornerShape(14.dp),
                            border = BorderStroke(1.dp, if (selected) OceanicCyan else GlassHairlineBorder),
                            modifier = Modifier
                                .weight(1f)
                                .heightIn(min = 52.dp)
                                .testTag("sheet_vessel_${vessel.name.lowercase()}")
                                .clip(RoundedCornerShape(14.dp))
                                .clickable { onSelectVessel(vessel) }
                        ) {
                            Column(
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp),
                                verticalArrangement = Arrangement.Center
                            ) {
                                Text(
                                    text = vessel.displayName,
                                    style = MaterialTheme.typography.labelLarge,
                                    color = if (selected) OceanicCyan else IceWhite,
                                    fontWeight = FontWeight.SemiBold,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                                Text(
                                    text = vessel.subtitle,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = SeaMist,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        }
                    }
                }
            }
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            FilledTonalButton(
                onClick = { onSpawnProp(PropKind.BUOY) },
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = BuoySafetyAmber.copy(alpha = 0.22f),
                    contentColor = IceWhite
                ),
                modifier = Modifier
                    .heightIn(min = 48.dp)
                    .testTag("spawn_buoy_button")
            ) {
                Text(stringResource(R.string.action_spawn_buoy))
            }
            FilledTonalButton(
                onClick = { onSpawnProp(PropKind.CRATE) },
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = ShallowReefTeal.copy(alpha = 0.22f),
                    contentColor = IceWhite
                ),
                modifier = Modifier
                    .heightIn(min = 48.dp)
                    .testTag("spawn_crate_button")
            ) {
                Text(stringResource(R.string.action_spawn_crate))
            }
            FilledTonalButton(
                onClick = { onSpawnProp(PropKind.BOAT) },
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = OceanicCyan.copy(alpha = 0.22f),
                    contentColor = IceWhite
                ),
                modifier = Modifier
                    .heightIn(min = 48.dp)
                    .testTag("spawn_boat_button")
            ) {
                Text(stringResource(R.string.action_spawn_boat))
            }
            OutlinedButton(
                onClick = onClearProps,
                border = BorderStroke(1.dp, GlassHairlineBorder),
                colors = ButtonDefaults.outlinedButtonColors(contentColor = SeaMist),
                modifier = Modifier
                    .heightIn(min = 48.dp)
                    .testTag("clear_props_button")
            ) {
                Text(stringResource(R.string.action_clear_props))
            }
        }

        ToggleRow(
            label = stringResource(R.string.label_boat_autopilot),
            checked = params.boatAutopilot,
            testTag = "switch_boat_autopilot",
            onCheckedChange = { onToggleBoat() }
        )
        ToggleRow(
            label = stringResource(R.string.label_boat_anchor),
            checked = params.boatAnchored,
            testTag = "switch_boat_anchor",
            onCheckedChange = { onToggleAnchor() }
        )
        ToggleRow(
            label = stringResource(R.string.label_follow_boat),
            checked = params.followBoatCamera,
            testTag = "switch_follow_boat",
            onCheckedChange = { onToggleFollowBoat() }
        )
        val vesselTons = BoatHullProfile.specFor(params.vesselType).displayTonsAt1x * params.boatWeightScale
        val tonsText = when {
            vesselTons >= 1000f -> "${"%,.0f".format(vesselTons)} t"
            vesselTons >= 50f -> "${"%.0f".format(vesselTons)} t"
            else -> "${"%.1f".format(vesselTons)} t"
        }
        ParamSliderRow(
            label = stringResource(R.string.label_boat_weight),
            valueText = tonsText,
            value = params.boatWeightScale,
            range = 0.5f..3.0f,
            testTag = "slider_boat_weight",
            onValueChange = { v -> onUpdateParams { it.copy(boatWeightScale = v) } }
        )
        ParamSliderRow(
            label = stringResource(R.string.label_boat_engine_power),
            valueText = "${(params.boatEnginePower * 100).roundToInt()}%",
            value = params.boatEnginePower,
            range = 0.6f..4.0f,
            testTag = "slider_boat_engine_power",
            onValueChange = { v -> onUpdateParams { it.copy(boatEnginePower = v) } }
        )
        ToggleRow(
            label = stringResource(R.string.label_spray),
            checked = params.sprayEnabled,
            testTag = "switch_spray_enabled",
            onCheckedChange = { on -> onUpdateParams { it.copy(sprayEnabled = on) } }
        )
        ToggleRow(
            label = stringResource(R.string.action_rain),
            checked = params.rainEnabled,
            testTag = "switch_rain_enabled",
            onCheckedChange = { on -> onUpdateParams { it.copy(rainEnabled = on) } }
        )
        if (params.rainEnabled) {
            ParamSliderRow(
                label = stringResource(R.string.label_rain_intensity),
                valueText = "${(params.rainIntensity * 100).roundToInt()}%",
                value = params.rainIntensity,
                range = 0.2f..1.0f,
                testTag = "slider_rain_intensity",
                onValueChange = { v -> onUpdateParams { it.copy(rainIntensity = v) } }
            )
        }
    }
}

@Composable
private fun ParamSliderRow(
    label: String,
    valueText: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    steps: Int = 0,
    testTag: String,
    onValueChange: (Float) -> Unit
) {
    Column(modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(text = label, style = MaterialTheme.typography.bodyMedium, color = IceWhite)
            Text(text = valueText, style = MaterialTheme.typography.labelMedium, color = OceanicCyan)
        }
        Slider(
            value = value.coerceIn(range.start, range.endInclusive),
            onValueChange = onValueChange,
            valueRange = range,
            steps = steps,
            colors = SliderDefaults.colors(
                thumbColor = OceanicCyan,
                activeTrackColor = OceanicCyan,
                inactiveTrackColor = AbyssalSlate.copy(alpha = 0.7f)
            ),
            modifier = Modifier
                .fillMaxWidth()
                .testTag(testTag)
        )
    }
}

@Composable
private fun ToggleRow(
    label: String,
    checked: Boolean,
    testTag: String,
    onCheckedChange: (Boolean) -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 48.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(text = label, style = MaterialTheme.typography.bodyMedium, color = IceWhite)
        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(
                checkedThumbColor = AbyssalSlate,
                checkedTrackColor = OceanicCyan,
                uncheckedThumbColor = SeaMist,
                uncheckedTrackColor = AbyssalSlate
            ),
            modifier = Modifier.testTag(testTag)
        )
    }
}

@Composable
private fun presetTitle(preset: SimulationPreset): String = when (preset) {
    SimulationPreset.TROPICAL_COVE -> stringResource(R.string.preset_tropical_cove)
    SimulationPreset.GOLDEN_HOUR -> stringResource(R.string.preset_golden_hour)
    SimulationPreset.OPEN_OCEAN -> stringResource(R.string.preset_open_ocean)
    SimulationPreset.ATLANTIC_STORM -> stringResource(R.string.preset_atlantic_storm)
    SimulationPreset.DAM_BREAK -> stringResource(R.string.preset_dam_break)
    SimulationPreset.WAVE_CHAMBER -> stringResource(R.string.preset_wave_chamber)
}
