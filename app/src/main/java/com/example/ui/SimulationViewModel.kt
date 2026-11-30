package com.example.ui

import androidx.lifecycle.ViewModel
import com.example.engine.gl.EngineCommand
import com.example.engine.gl.WaterEngineRenderer
import com.example.engine.model.CameraViewMode
import com.example.engine.model.EngineTelemetry
import com.example.engine.model.PropKind
import com.example.engine.model.QualityTier
import com.example.engine.model.SimulationMode
import com.example.engine.model.SimulationParams
import com.example.engine.model.SimulationPreset
import com.example.engine.model.TouchMode
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

enum class ControlTab {
    PRESETS,
    PHYSICS,
    OPTICS,
    OBJECTS
}

data class SimulationUiState(
    val params: SimulationParams = SimulationParams.forPreset(SimulationPreset.TROPICAL_COVE),
    val touchMode: TouchMode = TouchMode.ORBIT_CAMERA,
    val telemetry: EngineTelemetry = EngineTelemetry(),
    val sheetExpanded: Boolean = false,
    val activeTab: ControlTab = ControlTab.PRESETS,
    val bannerMessage: String? = null
)

class SimulationViewModel : ViewModel() {

    private val _uiState = MutableStateFlow(SimulationUiState())
    val uiState: StateFlow<SimulationUiState> = _uiState.asStateFlow()

    val renderer: WaterEngineRenderer = WaterEngineRenderer(
        onTelemetry = { t ->
            _uiState.update { it.copy(telemetry = t) }
        }
    )

    init {
        renderer.updateParams(_uiState.value.params)
    }

    fun selectMode(mode: SimulationMode) {
        val cur = _uiState.value.params
        val targetPreset = when (mode) {
            SimulationMode.COASTAL_SHORE -> SimulationPreset.TROPICAL_COVE
            SimulationMode.OPEN_OCEAN -> SimulationPreset.OPEN_OCEAN
            SimulationMode.PARTICLE_TANK -> SimulationPreset.DAM_BREAK
        }
        val nextParams = SimulationParams.forPreset(targetPreset, cur.qualityTier, cur.autoQualityEnabled)
        applyParams(nextParams)
    }

    fun selectPreset(preset: SimulationPreset) {
        val cur = _uiState.value.params
        val nextParams = SimulationParams.forPreset(preset, cur.qualityTier, cur.autoQualityEnabled)
        applyParams(nextParams)
        renderer.enqueue(EngineCommand.ResetScene)
    }

    fun updateParams(transform: (SimulationParams) -> SimulationParams) {
        val updated = transform(_uiState.value.params)
        applyParams(updated)
    }

    /** Cycles AUTO -> HIGH -> MED -> LOW -> AUTO directly from the telemetry pill. */
    fun cycleQualityTier() {
        val cur = _uiState.value.params
        when {
            cur.autoQualityEnabled -> updateParams { it.copy(autoQualityEnabled = false, qualityTier = QualityTier.HIGH) }
            cur.qualityTier == QualityTier.HIGH -> updateParams { it.copy(autoQualityEnabled = false, qualityTier = QualityTier.MEDIUM) }
            cur.qualityTier == QualityTier.MEDIUM -> updateParams { it.copy(autoQualityEnabled = false, qualityTier = QualityTier.LOW) }
            else -> updateParams { it.copy(autoQualityEnabled = true, qualityTier = QualityTier.HIGH) }
        }
    }

    fun setQualityTier(tier: QualityTier) {
        updateParams { it.copy(autoQualityEnabled = false, qualityTier = tier) }
    }

    fun enableAutoQuality() {
        updateParams { it.copy(autoQualityEnabled = true) }
    }

    /** Cycles Orbit -> Waterline Split -> Underwater Dive camera views smoothly. */
    fun cycleCameraViewMode() {
        val cur = _uiState.value.params
        if (cur.mode == SimulationMode.PARTICLE_TANK) return
        val next = when (cur.cameraViewMode) {
            CameraViewMode.ORBIT -> CameraViewMode.WATERLINE_SPLIT
            CameraViewMode.WATERLINE_SPLIT -> CameraViewMode.UNDERWATER
            CameraViewMode.UNDERWATER -> CameraViewMode.ORBIT
        }
        updateParams { it.copy(cameraViewMode = next) }
        renderer.enqueue(EngineCommand.SetCameraViewMode(next))
    }

    fun toggleTouchMode() {
        _uiState.update {
            val next = if (it.touchMode == TouchMode.ORBIT_CAMERA) TouchMode.STIR_WATER else TouchMode.ORBIT_CAMERA
            it.copy(touchMode = next)
        }
    }

    fun togglePause() {
        updateParams { it.copy(paused = !it.paused) }
    }

    fun toggleRain() {
        updateParams { it.copy(rainEnabled = !it.rainEnabled) }
    }

    fun toggleBoatAutopilot() {
        updateParams { it.copy(boatAutopilot = !it.boatAutopilot) }
    }

    fun togglePaddle() {
        updateParams { it.copy(paddleEnabled = !it.paddleEnabled) }
    }

    fun toggleSheet() {
        _uiState.update { it.copy(sheetExpanded = !it.sheetExpanded) }
    }

    fun setSheetExpanded(expanded: Boolean) {
        _uiState.update { it.copy(sheetExpanded = expanded) }
    }

    fun selectTab(tab: ControlTab) {
        _uiState.update { it.copy(activeTab = tab, sheetExpanded = true) }
    }

    fun spawnProp(kind: PropKind) {
        renderer.enqueue(EngineCommand.SpawnProp(kind))
    }

    fun clearProps() {
        renderer.enqueue(EngineCommand.ClearProps)
    }

    fun resetScene() {
        renderer.enqueue(EngineCommand.ResetScene)
    }

    fun resetCamera() {
        updateParams { it.copy(cameraViewMode = CameraViewMode.ORBIT) }
        renderer.enqueue(EngineCommand.ResetCamera)
    }

    fun onOrbit(dxNorm: Float, dyNorm: Float) {
        renderer.enqueue(EngineCommand.Orbit(dxNorm, dyNorm))
    }

    fun onZoom(scale: Float) {
        renderer.enqueue(EngineCommand.Zoom(scale))
    }

    fun onStir(normX: Float, normY: Float, dxNorm: Float, dyNorm: Float) {
        renderer.enqueue(EngineCommand.Stir(normX, normY, dxNorm, dyNorm))
    }

    private fun applyParams(params: SimulationParams) {
        _uiState.update { it.copy(params = params) }
        renderer.updateParams(params)
    }
}
