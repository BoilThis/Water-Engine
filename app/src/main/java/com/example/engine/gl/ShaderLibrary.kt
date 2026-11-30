package com.example.engine.gl

import android.opengl.GLES30
import android.util.Log

/**
 * Core GLSL #version 300 es shader suite for TideForge Water Lab:
 * - Vivid sunlit azure sky with sculpted 2-layer cumulus & wispy cirrus clouds
 * - 4-biome crescent tropical island cove with wet sand & chromatic seafloor caustics
 * - Wind-swaying tropical coconut palm foliage shader with backlit leaf translucency
 * - 3-cascade 2D FFT Tessendorf spectral ocean (64x64 swell + 64x64 chop + dual 256x256 mipmapped
 *   capillary normal maps), GGX micro-facet sun glitter path, 32-node drifting Kelvin V-wake,
 *   3-scale cellular bubble lace, Jacobian crest whitecaps, and underwater Snell's Window
 * - Multi-material solid prop shader (patrol cruiser hull/glass, buoys, crates, coastal granite)
 */
object ShaderLibrary {
    private const val TAG = "TideForgeShaders"

    @Volatile
    var lastError: String? = null
        private set

    fun compileProgram(vertexSrc: String, fragmentSrc: String, label: String): Int {
        val vs = compileShader(GLES30.GL_VERTEX_SHADER, vertexSrc, "$label.vert")
        val fs = compileShader(GLES30.GL_FRAGMENT_SHADER, fragmentSrc, "$label.frag")
        if (vs == 0 || fs == 0) {
            if (vs != 0) GLES30.glDeleteShader(vs)
            if (fs != 0) GLES30.glDeleteShader(fs)
            return 0
        }

        val program = GLES30.glCreateProgram()
        GLES30.glAttachShader(program, vs)
        GLES30.glAttachShader(program, fs)
        GLES30.glLinkProgram(program)

        val status = IntArray(1)
        GLES30.glGetProgramiv(program, GLES30.GL_LINK_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES30.glGetProgramInfoLog(program)
            lastError = "Link failed ($label): $log"
            Log.e(TAG, lastError!!)
            GLES30.glDeleteProgram(program)
            GLES30.glDeleteShader(vs)
            GLES30.glDeleteShader(fs)
            return 0
        }
        GLES30.glDeleteShader(vs)
        GLES30.glDeleteShader(fs)
        return program
    }

    private fun compileShader(type: Int, src: String, label: String): Int {
        val shader = GLES30.glCreateShader(type)
        GLES30.glShaderSource(shader, src)
        GLES30.glCompileShader(shader)
        val status = IntArray(1)
        GLES30.glGetShaderiv(shader, GLES30.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES30.glGetShaderInfoLog(shader)
            lastError = "Compile failed ($label): $log"
            Log.e(TAG, lastError!!)
            GLES30.glDeleteShader(shader)
            return 0
        }
        return shader
    }

    fun allShaderSources(): List<Pair<String, String>> = listOf(
        "SKY_VERT" to SKY_VERT,
        "SKY_FRAG" to SKY_FRAG,
        "SEABED_VERT" to SEABED_VERT,
        "SEABED_FRAG" to SEABED_FRAG,
        "FOLIAGE_VERT" to FOLIAGE_VERT,
        "FOLIAGE_FRAG" to FOLIAGE_FRAG,
        "WATER_VERT" to WATER_VERT,
        "WATER_FRAG" to WATER_FRAG,
        "SOLID_VERT" to SOLID_VERT,
        "SOLID_FRAG" to SOLID_FRAG,
        "PBF_VERT" to PBF_VERT,
        "PBF_FRAG" to PBF_FRAG,
        "PARTICLE_VERT" to PARTICLE_VERT,
        "PARTICLE_FRAG" to PARTICLE_FRAG,
        "SPRAY_BILLBOARD_VERT" to SPRAY_BILLBOARD_VERT,
        "SPRAY_BILLBOARD_FRAG" to SPRAY_BILLBOARD_FRAG
    ) + FluidPostShaders.allShaderSources()

    internal const val GLSL_TONEMAP_COMMON = """
        vec3 acesToneMap(vec3 x) {
            vec3 a = x * (2.51 * x + 0.03);
            vec3 b = x * (2.43 * x + 0.59) + 0.14;
            return clamp(a / max(b, vec3(0.0001)), 0.0, 1.0);
        }
    """

    internal const val GLSL_SKY_COMMON = """
        vec3 computeSkyColor(vec3 dir, vec3 sunDir, float stormFactor) {
            float up = clamp(dir.y, 0.0001, 1.0);
            float sunElev = clamp(sunDir.y, 0.05, 1.0);
            float sunsetFactor = (1.0 - smoothstep(0.08, 0.34, sunElev)) * (1.0 - stormFactor * 0.75);

            // Vivid sunlit azure day sky transitioning to cinematic indigo-apricot Golden Hour sunset
            vec3 dayZenith = vec3(0.06, 0.36, 0.82);
            vec3 goldenZenith = vec3(0.05, 0.13, 0.36);
            vec3 clearZenith = mix(dayZenith, goldenZenith, sunsetFactor);

            vec3 dayHorizon = vec3(0.50, 0.78, 0.98);
            vec3 goldenHorizon = vec3(1.00, 0.50, 0.24);
            vec3 clearHorizon = mix(dayHorizon, goldenHorizon, sunsetFactor);

            vec3 stormZenith = vec3(0.07, 0.12, 0.18);
            vec3 stormHorizon = vec3(0.24, 0.32, 0.40);

            vec3 zenith = mix(clearZenith, stormZenith, stormFactor);
            vec3 horizon = mix(clearHorizon, stormHorizon, stormFactor);

            vec3 col = mix(horizon, zenith, pow(up, mix(0.48, 0.38, sunsetFactor)));

            // Warm rose-gold sunset band hugging the low horizon
            if (sunsetFactor > 0.01) {
                float horizonBand = exp(-up * 6.5) * sunsetFactor;
                col += vec3(0.42, 0.16, 0.07) * horizonBand;
            }

            float sunDot = max(dot(dir, sunDir), 0.0001);
            vec3 sunTint = mix(vec3(1.0, 0.97, 0.88), vec3(1.0, 0.56, 0.24), sunsetFactor);
            float mieGlow = pow(sunDot, mix(7.0, 4.5, sunsetFactor)) * (mix(0.28, 0.58, sunsetFactor) * (1.0 - stormFactor * 0.75));
            float halo = pow(sunDot, 22.0) * (mix(0.48, 0.88, sunsetFactor) * (1.0 - stormFactor * 0.78));
            float disc = smoothstep(0.9982, 0.9995, sunDot) * (mix(2.10, 3.20, sunsetFactor) * (1.0 - stormFactor * 0.88));
            col += sunTint * (mieGlow + halo + disc);

            // Crisp horizon mist (subdued so ocean reflections stay rich)
            float haze = exp(-up * 9.5);
            col = mix(col, horizon * 1.04, haze * mix(0.18, 0.28, sunsetFactor));
            return col;
        }
    """

    internal const val GLSL_NOISE_COMMON = """
        float hash21(vec2 p) {
            p = fract(p * vec2(123.34, 456.21));
            p += dot(p, p + 45.32);
            return fract(p.x * p.y);
        }

        // Perlin Quintic C2 value noise (eliminates Hermite C1 derivative creases)
        float valueNoise(vec2 p) {
            vec2 i = floor(p);
            vec2 f = fract(p);
            vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
            float a = hash21(i);
            float b = hash21(i + vec2(1.0, 0.0));
            float c = hash21(i + vec2(0.0, 1.0));
            float d = hash21(i + vec2(1.0, 1.0));
            return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
        }

        float fbm2(vec2 p) {
            float v = 0.0;
            float a = 0.5;
            mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
            for (int i = 0; i < 4; i++) {
                v += a * valueNoise(p);
                p = rot * p * 2.03 + vec2(13.1, 7.7);
                a *= 0.5;
            }
            return v;
        }

        float causticPattern(vec2 uv, float t) {
            vec2 p1 = uv * 1.15 + vec2(t * 0.24, t * 0.16);
            vec2 p2 = uv * 1.48 - vec2(t * 0.19, -t * 0.22);
            float n1 = abs(sin(p1.x + sin(p1.y * 1.3 + t * 0.8)) * cos(p1.y + cos(p1.x * 1.1 - t * 0.6)));
            float n2 = abs(sin(p2.x - cos(p2.y * 1.2 - t * 0.7)) * cos(p2.y + sin(p2.x * 1.4 + t * 0.9)));
            float ridge1 = pow(clamp(1.0 - n1, 0.0001, 1.0), 3.6);
            float ridge2 = pow(clamp(1.0 - n2, 0.0001, 1.0), 3.6);
            return clamp((ridge1 + ridge2) * 0.85, 0.0, 1.4);
        }

        // Exact seabed bathymetry matching Kotlin WaterSurfaceField.getSeabedHeight 1:1.
        float getSeabedHeight(vec2 xz, int mode) {
            if (mode == 0) {
                return -14.5 + 1.4 * sin(xz.x * 0.08) * cos(xz.y * 0.07);
            }
            vec2 shelfD = vec2(xz.x / 24.0, (xz.y + 8.5) / 17.5);
            float reefShelf = 8.4 * exp(-dot(shelfD, shelfD));

            vec2 mainD = vec2(xz.x / 13.8, (xz.y + 15.8) / 6.2);
            float mainIsland = 5.4 * exp(-dot(mainD, mainD));

            vec2 leftD = vec2((xz.x + 11.2) / 6.6, (xz.y + 9.2) / 5.4);
            float leftHeadland = 3.1 * exp(-dot(leftD, leftD));

            vec2 rightD = vec2((xz.x - 11.4) / 6.4, (xz.y + 8.6) / 5.2);
            float rightHeadland = 3.25 * exp(-dot(rightD, rightD));

            vec2 bayD = vec2(xz.x / 7.8, (xz.y + 6.8) / 5.8);
            float bayCarve = 2.55 * exp(-dot(bayD, bayD));

            vec2 barD = vec2((xz.x - 1.2) / 9.5, (xz.y - 0.5) / 4.2);
            float sandbar = 1.05 * exp(-dot(barD, barD));

            float microSand = 0.08 * sin(xz.x * 0.85 + xz.y * 0.55) * cos(xz.y * 0.7);
            return -10.8 + reefShelf + mainIsland + leftHeadland + rightHeadland - bayCarve + sandbar + microSand;
        }
    """

    // =========================================================================
    // 1. FAST 2-LAYER SUNLIT CUMULUS & CIRRUS SKY SHADER (6x faster than raymarch)
    // =========================================================================
    const val SKY_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec2 aPos;
        out vec2 vNdc;
        void main() {
            vNdc = aPos;
            gl_Position = vec4(aPos, 0.9999, 1.0);
        }
    """

    val SKY_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        in vec2 vNdc;
        out vec4 fragColor;

        uniform mat4 uInvViewProj;
        uniform vec3 uCamPos;
        uniform vec3 uSunDir;
        uniform float uTime;
        uniform float uStormFactor;
        uniform float uCloudCoverage;

        $GLSL_TONEMAP_COMMON
        $GLSL_NOISE_COMMON
        $GLSL_SKY_COMMON

        void main() {
            vec4 farClip = uInvViewProj * vec4(vNdc, 1.0, 1.0);
            vec3 worldFar = farClip.xyz / farClip.w;
            vec3 dir = normalize(worldFar - uCamPos);
            vec3 L = normalize(uSunDir);

            vec3 sky = computeSkyColor(dir, L, uStormFactor);

            // Fast 2-layer sunlit cumulus deck + high wispy cirrus veil (~7 noise taps total)
            float effCover = clamp(mix(uCloudCoverage, 0.90, uStormFactor * 0.65), 0.04, 0.95);
            if (dir.y > 0.015 && effCover > 0.06) {
                float horizonFade = smoothstep(0.015, 0.24, dir.y);
                float sunDot = max(dot(dir, L), 0.0);
                float silverLining = pow(max(sunDot, 0.0001), 10.0) * (1.0 - uStormFactor * 0.65);

                vec3 litTop = mix(vec3(1.0, 0.99, 0.96), vec3(0.46, 0.52, 0.58), uStormFactor);
                vec3 shadowBase = mix(vec3(0.40, 0.55, 0.76), vec3(0.17, 0.21, 0.28), uStormFactor);
                vec3 sunRim = mix(vec3(1.0, 0.76, 0.46), vec3(1.0, 0.98, 0.90), smoothstep(0.08, 0.42, L.y));

                // Layer 1: High-altitude wispy cirrus veil
                vec2 cirrusUv = (dir.xz / (dir.y + 0.28)) * vec2(0.55, 1.35) + vec2(uTime * 0.004, uTime * 0.002);
                float cirrusN = valueNoise(cirrusUv * 2.4) * 0.65 + valueNoise(cirrusUv * 5.2 + vec2(3.1, 1.7)) * 0.35;
                float cirrusMask = smoothstep(0.58, 0.86, cirrusN) * 0.26 * (1.0 - uStormFactor * 0.5) * horizonFade;
                sky = mix(sky, mix(litTop, sunRim, 0.32), cirrusMask);

                // Layer 2: Crisp sunlit maritime cumulus deck with sculpted self-shadowing
                vec2 uv = (dir.xz / (dir.y + 0.16)) * 0.95 + vec2(uTime * 0.011, uTime * 0.005);
                float thresh = 0.70 - effCover * 0.36;
                float nMain = fbm2(uv * 1.50);
                float density = smoothstep(thresh, thresh + 0.24, nMain);

                if (density > 0.01) {
                    vec2 sunUv = uv * 1.50 + L.xz * 0.26;
                    float nSun = valueNoise(sunUv) * 0.65 + valueNoise(sunUv * 2.2 + vec2(7.3, 4.1)) * 0.35;
                    float sunOcc = smoothstep(thresh - 0.05, thresh + 0.26, nSun);
                    float lightAmt = clamp(0.88 - sunOcc * 0.62 + (1.0 - density) * 0.16, 0.06, 1.0);

                    vec3 cloudCol = mix(shadowBase, litTop, lightAmt)
                        + sunRim * silverLining * (1.0 - density * 0.48) * 0.65;
                    float cloudAlpha = density * (0.86 + uStormFactor * 0.10) * horizonFade;
                    sky = mix(sky, cloudCol, clamp(cloudAlpha, 0.0, 0.96));
                }
            } else if (dir.y <= 0.015) {
                sky = mix(sky, vec3(0.01, 0.06, 0.15), smoothstep(0.015, -0.18, dir.y));
            }

            fragColor = vec4(acesToneMap(sky * 1.12), 1.0);
        }
    """

    // =========================================================================
    // 2. TROPICAL ISLAND COVE & SEABED SHADER (Wet Sand + Foliage + Caustics)
    // =========================================================================
    const val SEABED_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec3 aPos;
        layout(location = 1) in vec3 aNormal;

        uniform mat4 uViewProj;
        out vec3 vWorldPos;
        out vec3 vNormal;

        void main() {
            vWorldPos = aPos;
            vNormal = normalize(aNormal);
            gl_Position = uViewProj * vec4(aPos, 1.0);
        }
    """

    val SEABED_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        in vec3 vWorldPos;
        in vec3 vNormal;
        out vec4 fragColor;

        uniform vec3 uCamPos;
        uniform vec3 uSunDir;
        uniform float uTime;
        uniform float uStormFactor;
        uniform float uCausticIntensity;
        uniform float uWaterClarity;
        uniform vec4 uShadowCasters[8];
        uniform int uShadowCount;
        uniform sampler2D uNormTex0;
        uniform float uTileL0;
        uniform int uClipMode;        // 1 = clip submerged geometry below y = -0.08 during planar reflection pass
        uniform int uCameraUnderwater;

        $GLSL_TONEMAP_COMMON
        $GLSL_NOISE_COMMON
        $GLSL_SKY_COMMON

        void main() {
            if (uClipMode == 1 && vWorldPos.y < -0.08) discard;

            vec3 N = normalize(vNormal);
            vec3 L = normalize(uSunDir);
            vec3 V = normalize(uCamPos - vWorldPos);

            float grain = fbm2(vWorldPos.xz * 1.25);
            float detail = valueNoise(vWorldPos.xz * 4.5);
            float microDetail = valueNoise(vWorldPos.xz * 11.0);
            float rippleSand = sin(vWorldPos.x * 2.4 + vWorldPos.z * 1.8 + grain * 2.2) * 0.5 + 0.5;

            // Rich multi-biome tropical island terrain: coral beach sand, stratified basalt cliffs, lush greenery
            vec3 drySand = mix(vec3(0.92, 0.82, 0.62), vec3(0.79, 0.68, 0.49), grain * 0.65 + rippleSand * 0.25);
            float strata = sin(vWorldPos.y * 8.5 + grain * 3.8) * 0.5 + 0.5;
            vec3 basaltCliff = mix(vec3(0.18, 0.20, 0.21), vec3(0.35, 0.34, 0.31), strata * 0.65 + detail * 0.35);
            basaltCliff *= (0.78 + 0.22 * microDetail);
            vec3 tropicalGrass = mix(vec3(0.13, 0.40, 0.16), vec3(0.28, 0.56, 0.20), grain * 0.7 + detail * 0.3);

            float vegMask = smoothstep(0.96, 1.74, vWorldPos.y + (grain - 0.5) * 0.45) * smoothstep(0.66, 0.86, N.y);
            float rockMask = smoothstep(0.52, 0.76, 1.0 - N.y) * smoothstep(0.24, 0.98, vWorldPos.y);

            vec3 albedo = mix(drySand, tropicalGrass, clamp(vegMask, 0.0, 1.0));
            albedo = mix(albedo, basaltCliff, clamp(rockMask, 0.0, 1.0));

            // Underwater coral reef clusters & dark seagrass beds visible through clear Snell refraction
            float depth = max(0.0, -vWorldPos.y);
            if (depth > 0.25) {
                float reefPatch = fbm2(vWorldPos.xz * 0.36 + vec2(4.2, -2.7));
                float coralHeads = smoothstep(0.56, 0.76, reefPatch) * smoothstep(0.32, 1.15, depth) * (1.0 - smoothstep(3.8, 6.2, depth));
                float coralVar = valueNoise(vWorldPos.xz * 3.2);
                vec3 coralCol = mix(vec3(0.58, 0.30, 0.22), vec3(0.66, 0.52, 0.24), coralVar);
                coralCol = mix(coralCol, vec3(0.26, 0.34, 0.22), smoothstep(0.62, 0.85, detail));

                float kelpPatch = fbm2(vWorldPos.xz * 0.28 - vec2(7.1, 3.4));
                float kelpMask = smoothstep(0.54, 0.74, kelpPatch) * smoothstep(0.75, 1.85, depth) * (1.0 - smoothstep(4.6, 7.5, depth));
                vec3 seagrassCol = mix(vec3(0.08, 0.24, 0.14), vec3(0.14, 0.32, 0.18), microDetail);

                albedo = mix(albedo, seagrassCol, clamp(kelpMask * 0.78, 0.0, 1.0));
                albedo = mix(albedo, coralCol, clamp(coralHeads * 0.82, 0.0, 1.0));
            }

            // Dual-phase surging/receding wet-sand shoreline band (darkened wet sand + mirror-gloss film)
            float swashA = 0.20 * sin(uTime * 1.45 + vWorldPos.x * 0.28);
            float swashB = 0.11 * sin(uTime * 2.35 - vWorldPos.x * 0.42 + 1.4);
            float wetLimit = 0.72 + max(swashA, swashB) + (grain - 0.5) * 0.14;
            float wetFactor = (1.0 - smoothstep(-0.08, wetLimit, vWorldPos.y)) * (1.0 - vegMask);
            float slickFilm = (1.0 - smoothstep(-0.04, wetLimit * 0.68, vWorldPos.y)) * (1.0 - vegMask);
            albedo *= mix(1.0, 0.50, wetFactor);

            float sunsetTint = (1.0 - smoothstep(0.08, 0.34, L.y)) * (1.0 - uStormFactor * 0.75);
            float diff = max(dot(N, L), 0.0);
            vec3 ambient = mix(vec3(0.28, 0.36, 0.46), vec3(0.14, 0.18, 0.22), uStormFactor);
            vec3 sunColor = mix(mix(vec3(1.0, 0.94, 0.84), vec3(1.0, 0.62, 0.34), sunsetTint), vec3(0.55, 0.60, 0.68), uStormFactor);

            vec3 color = albedo * (ambient + sunColor * diff * 0.98);

            // Wet sand glossy sky & sun reflection above water
            if (vWorldPos.y > -0.08 && wetFactor > 0.02) {
                vec3 H = normalize(L + V);
                float wetSpec = pow(max(dot(N, H), 0.0001), 76.0) * wetFactor * (1.0 - uStormFactor * 0.68);
                float wetFresnel = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 3.4);
                vec3 wetSky = computeSkyColor(reflect(-V, N), L, uStormFactor);
                color = mix(color, wetSky * 0.86, slickFilm * wetFresnel * 0.46 * (1.0 - uStormFactor * 0.45));
                color += sunColor * wetSpec * 0.65;
            }

            // Underwater live FFT-warped chromatic caustics + floating hull shadow occlusion
            if (depth > 0.01) {
                float hullShadow = 1.0;
                for (int i = 0; i < 8; i++) {
                    if (i >= uShadowCount) break;
                    vec4 sc = uShadowCasters[i];
                    vec2 projected = sc.xy - L.xz * (depth / max(L.y, 0.25));
                    float d = length(vWorldPos.xz - projected);
                    float occ = smoothstep(sc.z * 0.35, sc.z * 1.35, d);
                    hullShadow = min(hullShadow, mix(0.26, 1.0, occ));
                }

                // Warp seafloor caustics directly with the overhead live FFT swell normals
                vec4 surfN = texture(uNormTex0, vWorldPos.xz / max(uTileL0, 1.0));
                vec2 surfSlope = (surfN.rg * 2.0 - 1.0) * 1.5;
                vec2 caustUv = vWorldPos.xz * 0.56 + L.xz * depth * 0.26 + surfSlope * clamp(depth * 0.24, 0.04, 1.15);

                // Dual-scale RGB chromatic dispersion caustics (sharp emerald/cyan/gold prism edges)
                vec2 dispOff = vec2(0.036, 0.018) * (1.0 + depth * 0.08);
                float cR = causticPattern(caustUv + dispOff, uTime * 1.05);
                float cG = causticPattern(caustUv, uTime * 1.05);
                float cB = causticPattern(caustUv - dispOff, uTime * 1.05);
                float cFine = causticPattern(caustUv * 1.85 - surfSlope * 0.25, uTime * 1.25) * smoothstep(5.5, 0.3, depth);
                vec3 caustics = vec3(cR, cG, cB) + vec3(0.85, 0.96, 1.05) * cFine * 0.38;

                float depthFade = exp(-depth * (0.20 / max(uWaterClarity, 0.2)));
                float shallowBoost = smoothstep(0.02, 0.26, depth);
                color += caustics * sunColor * uCausticIntensity * depthFade * shallowBoost * hullShadow * 0.92;
                color *= mix(0.54, 1.0, hullShadow);
            }

            // Cohesive fog: Beer-Lambert exponential underwater depth fog when submerged, else horizon sky fog
            float camDist = length(vWorldPos - uCamPos);
            if (uCameraUnderwater == 1) {
                float uFog = 1.0 - exp(-camDist * (0.072 / max(uWaterClarity, 0.24)));
                vec3 underFogCol = mix(vec3(0.008, 0.14, 0.26), vec3(0.015, 0.28, 0.38), clamp(uWaterClarity * 0.85, 0.0, 1.0));
                color = mix(color, underFogCol, clamp(uFog, 0.0, 0.95));
            } else {
                float fogAmt = 1.0 - exp(-pow(max(camDist * 0.0068, 0.0001), 2.0));
                vec3 skyHorizon = computeSkyColor(normalize(vec3(vWorldPos.x - uCamPos.x, 0.03, vWorldPos.z - uCamPos.z)), L, uStormFactor);
                color = mix(color, skyHorizon, clamp(fogAmt, 0.0, 1.0));
            }

            fragColor = vec4(acesToneMap(color * 1.15), 1.0);
        }
    """

    // =========================================================================
    // 2B. WIND-SWAYING TROPICAL COCONUT PALM FOLIAGE SHADER
    // =========================================================================
    const val FOLIAGE_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec3 aPos;
        layout(location = 1) in vec3 aNormal;

        uniform mat4 uModel;
        uniform mat4 uViewProj;
        uniform float uTime;
        uniform vec2 uWindDir;
        uniform float uWindSpeed;
        uniform float uPhaseOffset;

        out vec3 vWorldPos;
        out vec3 vNormal;
        out float vHeight;

        void main() {
            vec3 local = aPos;
            float heightFactor = clamp(local.y / 4.2, 0.0, 1.3);
            float swayAmt = heightFactor * heightFactor * (0.08 + uWindSpeed * 0.014);
            float gust = sin(uTime * (1.8 + uWindSpeed * 0.08) + uPhaseOffset + local.x * 0.6)
                       + 0.35 * sin(uTime * 4.2 + local.z * 1.5 + uPhaseOffset);
            vec4 world = uModel * vec4(local, 1.0);
            world.x += uWindDir.x * swayAmt * (0.55 + gust * 0.45);
            world.z += uWindDir.y * swayAmt * (0.55 + gust * 0.45);
            world.y -= abs(swayAmt * gust) * 0.12;

            vWorldPos = world.xyz;
            vNormal = normalize(mat3(uModel) * aNormal);
            vHeight = local.y;
            gl_Position = uViewProj * world;
        }
    """

    val FOLIAGE_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        in vec3 vWorldPos;
        in vec3 vNormal;
        in float vHeight;
        out vec4 fragColor;

        uniform vec3 uCamPos;
        uniform vec3 uSunDir;
        uniform vec3 uBaseColor;
        uniform vec3 uTipColor;
        uniform int uIsFrond;
        uniform float uStormFactor;
        uniform int uClipMode;

        $GLSL_TONEMAP_COMMON
        $GLSL_SKY_COMMON

        void main() {
            if (uClipMode == 1 && vWorldPos.y < -0.08) discard;

            vec3 N = normalize(vNormal);
            if (!gl_FrontFacing) N = -N;
            vec3 L = normalize(uSunDir);
            vec3 V = normalize(uCamPos - vWorldPos);

            float grad = (uIsFrond == 1)
                ? clamp((vHeight - 2.6) / 2.2, 0.0, 1.0)
                : clamp(vHeight / 4.1, 0.0, 1.0);
            vec3 albedo = mix(uBaseColor, uTipColor, grad);
            if (uIsFrond == 0) {
                // Organic palm bark ring striations
                float ring = 0.86 + 0.14 * sin(vHeight * 14.0);
                albedo *= ring;
            }

            float sunsetTint = (1.0 - smoothstep(0.08, 0.34, L.y)) * (1.0 - uStormFactor * 0.75);
            float diff = max(dot(N, L), 0.0);
            vec3 ambient = mix(vec3(0.24, 0.34, 0.42), vec3(0.12, 0.16, 0.20), uStormFactor);
            vec3 sunCol = mix(mix(vec3(1.0, 0.94, 0.84), vec3(1.0, 0.58, 0.28), sunsetTint), vec3(0.55, 0.60, 0.66), uStormFactor);
            vec3 col = albedo * (ambient + sunCol * diff * 0.96);

            // Backlit leaf subsurface translucency on palm fronds (golden-rimmed at sunset)
            if (uIsFrond == 1) {
                float backlit = pow(clamp(dot(V, -L), 0.0001, 1.0), 2.6);
                vec3 leafSss = mix(vec3(0.28, 0.68, 0.16), vec3(0.86, 0.58, 0.16), sunsetTint);
                col += leafSss * backlit * (1.0 - uStormFactor * 0.6) * 0.56;
            }

            float camDist = length(vWorldPos - uCamPos);
            float fogAmt = 1.0 - exp(-pow(max(camDist * 0.0068, 0.0001), 2.0));
            vec3 skyHorizon = computeSkyColor(normalize(vec3(vWorldPos.x - uCamPos.x, 0.03, vWorldPos.z - uCamPos.z)), L, uStormFactor);
            col = mix(col, skyHorizon, clamp(fogAmt, 0.0, 1.0));

            fragColor = vec4(acesToneMap(col * 1.15), 1.0);
        }
    """

    // =========================================================================
    // 3. MULTI-CASCADE 2D FFT OCEAN SHADER (Water Pro Architecture)
    //    - Vertex: Nyquist-clean Cascade 0 FFT displacement (48m..6m) + gentle near-field
    //      Cascade 1 lift with smooth coastal shoaling (zero spiky foreground triangles)
    //    - Fragment: 3-cascade mipmapped 2D FFT normals (73,728+ physical frequencies),
    //      physically-based GGX micro-facet sun glitter path, Jacobian crest whitecaps,
    //      32-node drifting Kelvin V-wake, 3-scale cellular bubble lace, deep cobalt
    //      opaque open sea, translucent turquoise cove, and Underwater Snell's Window!
    // =========================================================================
    val WATER_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec4 aClip;
        layout(location = 1) in float aMorph;

        uniform mat4 uViewProj;
        uniform mat4 uReflViewProj;
        uniform float uTime;
        uniform int uMode;
        uniform vec3 uTileLengths; // (L0, L1, L2) in meters
        uniform vec2 uClipOrigin;
        uniform vec2 uFarFade;
        uniform sampler2D uDispTex0; // RGBA: Dx, H, Dz, Fold (Cascade 0)
        uniform sampler2D uNormTex1; // RGBA: Sx, Sz, Fold, H (Cascade 1)
        uniform sampler2D uGpuHeightTex; // RGBA16F: R cascade0 height, G cascade1 height
        uniform int uUseGpuHeight;

        out vec3 vWorldPos;
        out vec2 vBaseXZ;
        out float vDepth;
        out float vWaveElev;
        out float vShoalAtten;
        out float vFarFade;
        out vec4 vReflClip;
        out float vShoreBreak;

        $GLSL_NOISE_COMMON

        void main() {
            vec2 local = mix(aClip.xy, aClip.zw, clamp(aMorph, 0.0, 1.0));
            vec2 baseXZ = local + uClipOrigin;
            float seabed = getSeabedHeight(baseXZ, uMode);
            float stillDepth = max(0.0, -seabed);

            // Smooth coastal shoaling dampens open-sea swells cleanly toward the beach
            float shoalAtten = (uMode == 1) ? (0.08 + 0.92 * smoothstep(0.0, 2.8, stillDepth)) : 1.0;
            float radialDist = length(baseXZ);
            float farFade = 1.0 - smoothstep(uFarFade.x, max(uFarFade.y, uFarFade.x + 1.0), length(local));
            float nearMidFade = 1.0 - smoothstep(14.0, 44.0, length(local));

            // Cascade 0 smooth rolling ocean swell displacement (wavelengths 48m..6m)
            vec2 uv0 = baseXZ / uTileLengths.x;
            vec4 d0 = textureLod(uDispTex0, uv0, 0.0);
            float dx0 = (d0.r * 2.0 - 1.0) * 3.2;
            float h0 = (d0.g * 2.0 - 1.0) * 3.2;
            float dz0 = (d0.b * 2.0 - 1.0) * 3.2;

            vec2 uv1 = baseXZ / uTileLengths.y;
            float h1Raw = (textureLod(uNormTex1, uv1, 0.0).a * 2.0 - 1.0) * 1.4;
            float h1 = h1Raw * nearMidFade * shoalAtten * 0.42;
            if (uUseGpuHeight == 1) {
                h0 = textureLod(uGpuHeightTex, uv0, 0.0).r;
                h1 = textureLod(uGpuHeightTex, uv1, 0.0).g * nearMidFade * shoalAtten * 0.42;
            }

            // Subtract Tessendorf horizontal chop so wave crests pinch smoothly & troughs broaden
            float swellScale = shoalAtten * farFade;
            vec3 pos;
            pos.x = baseXZ.x - dx0 * swellScale;
            pos.z = baseXZ.y - dz0 * swellScale;
            pos.y = h0 * swellScale + h1;

            // Bathymetry-refracted asymmetric forward-pitching shoreline breakers (Coastal Shore mode)
            float shoreBreak = 0.0;
            if (uMode == 1 && stillDepth > 0.04 && stillDepth < 3.6 && radialDist < 28.0) {
                float sx = getSeabedHeight(baseXZ + vec2(0.45, 0.0), uMode) - seabed;
                float sz = getSeabedHeight(baseXZ + vec2(0.0, 0.45), uMode) - seabed;
                vec2 grad = vec2(sx, sz);
                float gLen = length(grad);
                vec2 shoreDir = (gLen > 0.001) ? (grad / gLen) : vec2(0.0, -1.0);

                // Wave fronts bend naturally parallel to the crescent cove bathymetry contours
                float breakerEnv = smoothstep(0.06, 0.72, stillDepth) * (1.0 - smoothstep(1.35, 3.45, stillDepth));
                float shorePhase = stillDepth * 3.15 - uTime * 2.15 + sin(baseXZ.x * 0.24) * 0.75;
                float asymWave = sin(shorePhase) + 0.36 * sin(2.0 * shorePhase - 0.55);
                float crestLift = max(asymWave, -0.35) * 0.21 * breakerEnv;
                float forwardPitch = (cos(shorePhase) + 0.40 * cos(2.0 * shorePhase - 0.55)) * 0.24 * breakerEnv;

                pos.x += shoreDir.x * forwardPitch;
                pos.z += shoreDir.y * forwardPitch;
                pos.y += crestLift;
                shoreBreak = smoothstep(0.42, 1.18, asymWave) * breakerEnv;
            }

            float dynamicDepth = pos.y - seabed;

            vWorldPos = pos;
            vBaseXZ = baseXZ;
            vDepth = dynamicDepth;
            vWaveElev = pos.y;
            vShoalAtten = shoalAtten;
            vFarFade = farFade;
            vShoreBreak = shoreBreak;
            vReflClip = uReflViewProj * vec4(pos.x, 0.0, pos.z, 1.0);

            gl_Position = uViewProj * vec4(pos, 1.0);
        }
    """

    val WATER_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        in vec3 vWorldPos;
        in vec2 vBaseXZ;
        in float vDepth;
        in float vWaveElev;
        in float vShoalAtten;
        in float vFarFade;
        in vec4 vReflClip;
        in float vShoreBreak;

        out vec4 fragColor;

        uniform vec3 uCamPos;
        uniform vec3 uSunDir;
        uniform float uTime;
        uniform int uMode;
        uniform vec3 uTileLengths; // (L0=48.0, L1=13.7, L2=3.1)
        uniform float uStormFactor;
        uniform float uCloudCoverage;
        uniform float uFresnelStrength;
        uniform float uFoamThreshold;
        uniform float uSubsurfaceIntensity;
        uniform float uCausticIntensity;
        uniform float uWaterClarity;
        uniform float uSurfaceDetail;
        uniform vec2 uWindDir;
        uniform float uWindSpeed;
        uniform vec4 uRipples[24];
        uniform vec4 uWakePoints[32];
        uniform vec4 uWakeDirs[32];
        uniform sampler2D uFoamTex;
        uniform sampler2D uWakeTex;
        uniform vec2 uFoamOrigin;
        uniform vec2 uWakeOrigin;
        uniform float uFoamWorldSize;
        uniform float uWakeWorldSize;
        uniform int uUseWorldFields;
        uniform int uColorMode;
        uniform vec3 uJerlovAbsorb;
        uniform int uSsrSteps;
        uniform mat4 uViewProj;

        uniform sampler2D uNormTex0;  // 64x64 mipmapped Cascade 0 slopes + temporal persistent foam
        uniform sampler2D uNormTex1;  // 64x64 mipmapped Cascade 1 mid-chop slopes + temporal foam
        uniform sampler2D uMicroTexA; // 256x256 mipmapped 65,536-freq capillary normal + ridge A
        uniform sampler2D uMicroTexB; // 256x256 mipmapped 65,536-freq capillary normal + ridge B

        // Water Pro v4.5 Screen-Space Refraction, 24-Bit Depth & Real-Time Planar Reflections
        uniform sampler2D uSceneColorTex;
        uniform sampler2D uSceneDepthTex;
        uniform int uHasSceneRefraction;
        uniform sampler2D uReflTex;
        uniform int uHasPlanarRefl;
        uniform vec2 uInvViewport;
        uniform vec2 uNearFar;

        $GLSL_TONEMAP_COMMON
        $GLSL_NOISE_COMMON
        $GLSL_SKY_COMMON

        float linearizeDepth(float d, float nearP, float farP) {
            return (nearP * farP) / max(farP - d * (farP - nearP), 0.0001);
        }

        // Crisp 2-tap reflected azure sky + sculpted cumulus clouds matching SKY_FRAG
        vec3 computeSkyWithClouds(vec3 dir, vec3 sunDir, float stormFactor, float cover, float t) {
            vec3 sky = computeSkyColor(dir, sunDir, stormFactor);
            float effCover = clamp(mix(cover, 0.90, stormFactor * 0.65), 0.04, 0.95);
            if (dir.y > 0.02 && effCover > 0.08) {
                vec2 uv = (dir.xz / (dir.y + 0.16)) * 0.95 + vec2(t * 0.011, t * 0.005);
                float c = valueNoise(uv * 1.50) * 0.65 + valueNoise(uv * 3.15 + vec2(5.1, 2.7)) * 0.35;
                float thresh = 0.68 - effCover * 0.36;
                float mask = smoothstep(thresh, thresh + 0.25, c) * smoothstep(0.02, 0.22, dir.y);
                vec3 cloudLit = mix(vec3(0.98, 0.98, 0.97), vec3(0.32, 0.36, 0.42), stormFactor);
                sky = mix(sky, cloudLit, mask * 0.62);
            }
            return sky;
        }

        // Infinite-resolution 3-scale cellular bubble lace (zero pixel blocks at any zoom)
        float computeCellularBubbleLace(vec2 xz, vec2 flow1, vec2 flow2, float fineFade) {
            float macro = valueNoise(xz * 1.75 - flow1 * 0.68);
            float webA = 1.0 - abs(valueNoise(xz * 5.8 - flow1 * 0.98) * 2.0 - 1.0);
            float webB = 1.0 - abs(valueNoise(xz * 12.8 + flow2 * 1.25 + vec2(4.7, 2.3)) * 2.0 - 1.0);
            float web = pow(clamp(webA * 0.60 + webB * 0.40, 0.0001, 1.0), 1.90);
            float bubbles = valueNoise(xz * 24.0 - flow1 * 1.35 + flow2 * 0.75) * fineFade + 0.45 * (1.0 - fineFade);
            return clamp(macro * 0.28 + web * 0.50 + bubbles * 0.22, 0.0, 1.0);
        }

        // Physically-based GGX (Trowbridge-Reitz) micro-facet specular distribution
        float distributionGGX(float NdotH, float alpha) {
            float a2 = alpha * alpha;
            float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
            return a2 / max(3.14159265 * denom * denom, 0.00008);
        }

        void main() {
            if (uMode == 1 && vDepth < -0.05) discard;

            vec3 L = normalize(uSunDir);
            vec3 V = normalize(uCamPos - vWorldPos);
            float camDist = length(vWorldPos - uCamPos);
            float midFade = 1.0 - smoothstep(34.0, 136.0, camDist);
            float microFade = 1.0 - smoothstep(18.0, 92.0, camDist);
            float fineFade = 1.0 - smoothstep(10.0, 52.0, camDist);

            // 1. MULTI-CASCADE JONSWAP 2D FFT NORMALS & HORIZON ANTI-TILING (Mipmapped!)
            vec4 n0 = texture(uNormTex0, vBaseXZ / uTileLengths.x);
            vec2 slope0 = (n0.rg * 2.0 - 1.0) * 1.95 * vShoalAtten * vFarFade;
            float fold0 = n0.b * vShoalAtten * vFarFade;

            // Golden-ratio 37-degree rotated distant swell octave breaks open-ocean periodicity near horizon
            float farTileMix = smoothstep(24.0, 88.0, camDist);
            if (farTileMix > 0.01) {
                mat2 rotFar = mat2(0.7986, -0.6018, 0.6018, 0.7986);
                vec2 farUv = (rotFar * vBaseXZ) / (uTileLengths.x * 1.618);
                vec4 n0Far = texture(uNormTex0, farUv);
                vec2 farSlopeRaw = (n0Far.rg * 2.0 - 1.0) * 1.85;
                vec2 farSlopeWorld = vec2(
                    farSlopeRaw.x * 0.7986 + farSlopeRaw.y * 0.6018,
                    -farSlopeRaw.x * 0.6018 + farSlopeRaw.y * 0.7986
                ) * vShoalAtten * vFarFade;
                slope0 = mix(slope0, (slope0 * 0.56 + farSlopeWorld * 0.60), farTileMix * 0.72);
                fold0 = mix(fold0, max(fold0, n0Far.b * vShoalAtten * vFarFade * 0.85), farTileMix * 0.55);
            }

            // Storm-bounded Cascade 1 mid-chop slopes keep swells glossy & liquid even at 25 m/s
            vec4 n1 = texture(uNormTex1, vWorldPos.xz / uTileLengths.y);
            float chopDamp = 1.0 / (1.0 + uStormFactor * 0.28);
            vec2 slope1 = (n1.rg * 2.0 - 1.0) * (1.92 * chopDamp) * (0.28 + 0.72 * vShoalAtten) * midFade;
            float fold1 = n1.b * vShoalAtten * midFade;

            // Cascade 2: Live Surface-Detail-scaled glossy capillary ripples (capped in storms)
            float detailScale = 0.14 + uSurfaceDetail * 0.92;
            float windCap = 0.56 + clamp(uWindSpeed / 22.0, 0.0, 0.54);
            vec2 windDriftA = uWindDir * (uTime * (0.13 + uWindSpeed * 0.011));
            vec2 perpWind = vec2(-uWindDir.y, uWindDir.x);
            vec2 windDriftB = (uWindDir * 0.74 + perpWind * 0.67) * (uTime * (0.18 + uWindSpeed * 0.014));

            vec2 microUvA = vWorldPos.xz / uTileLengths.z - windDriftA;
            mat2 rotMicro = mat2(0.82, -0.57, 0.57, 0.82);
            vec2 microUvB = (rotMicro * vWorldPos.xz) / (uTileLengths.z * 0.29) - windDriftB;

            vec4 mA = texture(uMicroTexA, microUvA);
            vec4 mB = texture(uMicroTexB, microUvB);
            vec2 slopeMicroA = (mA.rg * 2.0 - 1.0) * 1.65;
            vec2 slopeMicroB = (mB.rg * 2.0 - 1.0) * 1.65;
            vec2 slopeMicroBWorld = vec2(
                slopeMicroB.x * 0.82 + slopeMicroB.y * 0.57,
                -slopeMicroB.x * 0.57 + slopeMicroB.y * 0.82
            );
            vec2 microSlope = (slopeMicroA * 0.34 * microFade + slopeMicroBWorld * 0.19 * fineFade) * windCap * detailScale;

            // 2. Infinite-resolution 32-node drifting Kelvin V-Wake normal tilt & lacy prop wash
            vec2 wakeSlope = vec2(0.0);
            float propWashFoam = 0.0;
            float kelvinCrestFoam = 0.0;
            if (uUseWorldFields == 1) {
                vec2 wakeUv = (vWorldPos.xz - uWakeOrigin) / max(uWakeWorldSize, 1.0);
                if (wakeUv.x > 0.02 && wakeUv.x < 0.98 && wakeUv.y > 0.02 && wakeUv.y < 0.98) {
                    float texel = 1.0 / 96.0;
                    float hC = (texture(uWakeTex, wakeUv).r - 0.5) * 0.70;
                    float hX = (texture(uWakeTex, wakeUv + vec2(texel, 0.0)).r - 0.5) * 0.70;
                    float hZ = (texture(uWakeTex, wakeUv + vec2(0.0, texel)).r - 0.5) * 0.70;
                    float metersPerTexel = max(uWakeWorldSize * texel, 0.05);
                    wakeSlope += vec2(hX - hC, hZ - hC) / metersPerTexel * 1.25;
                    kelvinCrestFoam = max(kelvinCrestFoam, max(hC, 0.0) * 2.2);
                    propWashFoam = max(propWashFoam, max(hC, 0.0) * 1.7);
                }
            } else if (camDist < 85.0) {
                for (int i = 0; i < 32; i++) {
                    vec4 wp = uWakePoints[i];
                    float age = uTime - wp.z;
                    if (age <= 0.02 || age > 6.5 || wp.w <= 0.05) continue;

                    vec2 delta = vWorldPos.xz - wp.xy;
                    if (dot(delta, delta) > 42.0) continue;

                    vec2 fwd = uWakeDirs[i].xy;
                    vec2 right = vec2(-fwd.y, fwd.x);
                    float along = dot(delta, fwd);
                    float across = dot(delta, right);

                    float alongEnv = exp(-(along * along) / 1.40);
                    if (alongEnv < 0.012) continue;

                    float lifeFade = smoothstep(0.02, 0.18, age) * exp(-age * 0.34) * wp.w;

                    float propWidth = 0.30 + age * 0.19;
                    float propMask = exp(-(across * across) / (propWidth * propWidth)) * alongEnv * lifeFade;
                    propWashFoam = max(propWashFoam, propMask * 0.86);

                    float armOffset = 0.42 + age * 0.84;
                    float armWidth = 0.22 + age * 0.11;
                    float sideDist = abs(across) - armOffset;
                    float armEnv = exp(-(sideDist * sideDist) / (armWidth * armWidth)) * alongEnv * lifeFade;

                    float wavePhase = sideDist * 6.4;
                    float slopeMag = armEnv * (-sin(wavePhase) * 0.28 - (sideDist / max(armWidth * armWidth, 0.05)) * cos(wavePhase) * 0.05);
                    float sideSign = (across >= 0.0) ? 1.0 : -1.0;
                    wakeSlope += right * (sideSign * slopeMag);
                    kelvinCrestFoam = max(kelvinCrestFoam, armEnv * smoothstep(3.9, 0.15, age) * 0.64);
                }
            }

            // 3. Per-pixel interactive touch, raindrop & buoy splash ripples
            vec2 rippleSlope = vec2(0.0);
            float touchFoam = 0.0;
            if (camDist < 68.0) {
                for (int i = 0; i < 24; i++) {
                    vec4 r = uRipples[i];
                    float age = uTime - r.z;
                    if (age <= 0.0 || age > 3.8 || r.w <= 0.001) continue;
                    vec2 diff = vWorldPos.xz - r.xy;
                    float dist = length(diff) + 0.001;
                    float waveFront = age * 3.8;
                    float d = dist - waveFront;
                    if (abs(d) > 2.6) continue;
                    float env = exp(-d * d * 1.45) * exp(-age * 0.95) * r.w;
                    float arg = d * 6.2;
                    float slope = env * (cos(arg) * 2.3 - sin(arg) * 1.4 * d) / dist;
                    rippleSlope += diff * slope;
                    touchFoam = max(touchFoam, env * 1.35 * smoothstep(2.0, 0.0, age));
                }
            }

            // Reconstruct smooth liquid per-pixel FFT surface normal
            vec2 totalSlope = slope0 + slope1 + microSlope + wakeSlope + rippleSlope;
            vec3 N = normalize(vec3(-totalSlope.x, 1.0, -totalSlope.y));

            // 4. UNDERWATER UNDERSIDE PATH (Snell's Window + Total Internal Reflection)
            bool cameraBelowSurface = (uCamPos.y < vWorldPos.y - 0.01) && (dot(N, V) < 0.0);
            if (cameraBelowSurface) {
                vec3 Ndown = -N;
                float cosI = clamp(dot(Ndown, V), 0.0, 1.0);
                float eta = 1.3333;
                float sinT2 = eta * eta * (1.0 - cosI * cosI);
                float snellMask = 1.0 - smoothstep(0.86, 1.02, sinT2);

                vec3 refrRay = refract(-V, Ndown, eta);
                if (length(refrRay) < 0.01) refrRay = vec3(0.0, 1.0, 0.0);
                vec3 refrSky = computeSkyWithClouds(normalize(vec3(refrRay.x, max(refrRay.y, 0.04), refrRay.z)), L, uStormFactor, uCloudCoverage, uTime);
                refrSky *= vec3(0.82, 0.96, 1.06);

                vec3 tirCol = mix(vec3(0.008, 0.14, 0.25), vec3(0.03, 0.38, 0.48), clamp(cosI * 1.3, 0.0, 1.0));
                float underCaust = causticPattern(vWorldPos.xz * 0.65 + Ndown.xz * 0.8, uTime);
                tirCol += vec3(0.10, 0.46, 0.50) * underCaust * 0.36;

                float ringBand = smoothstep(0.75, 0.94, sinT2) * (1.0 - smoothstep(0.94, 1.06, sinT2));
                vec3 colUnder = mix(tirCol, refrSky, snellMask) + vec3(0.35, 0.84, 0.98) * ringBand * 0.34;

                float uFog = 1.0 - exp(-camDist * (0.065 / max(uWaterClarity, 0.25)));
                vec3 deepUnderFog = vec3(0.008, 0.16, 0.28);
                colUnder = mix(colUnder, deepUnderFog, clamp(uFog, 0.0, 0.92));
                fragColor = vec4(acesToneMap(colUnder * 1.15), 0.97);
                return;
            }

            // 5. ABOVE-WATER PATH: Physically-Based Schlick Fresnel & Vivid Sky Reflection
            float NdotV = max(dot(N, V), 0.0);
            float F0 = 0.020;
            float fresnel = clamp((F0 + (1.0 - F0) * pow(max(1.0 - NdotV, 0.0001), 4.6)) * uFresnelStrength, 0.0, 0.94);

            vec3 R = reflect(-V, N);
            R.y = max(R.y, 0.022);
            vec3 reflectedSky = computeSkyWithClouds(normalize(R), L, uStormFactor, uCloudCoverage, uTime);

            // Real-Time Half-Res Planar Water Reflections of Island Cliffs, Swaying Palms, Rocks & Patrol Cruiser
            vec3 finalReflection = reflectedSky;
            if (uHasPlanarRefl == 1 && vReflClip.w > 0.02) {
                vec2 baseReflUv = (vReflClip.xy / vReflClip.w) * 0.5 + 0.5;
                vec2 reflPerturb = totalSlope * (0.040 / (1.0 + camDist * 0.024));
                vec2 reflUv = baseReflUv + reflPerturb;
                float edgeMask = smoothstep(0.0, 0.07, reflUv.x) * smoothstep(1.0, 0.93, reflUv.x)
                    * smoothstep(0.0, 0.07, reflUv.y) * smoothstep(1.0, 0.93, reflUv.y);
                float distFade = 1.0 - smoothstep(45.0, 105.0, camDist);
                float planarWeight = edgeMask * distFade * (1.0 - uStormFactor * 0.35);
                if (planarWeight > 0.01) {
                    vec3 planarDisp = texture(uReflTex, clamp(reflUv, vec2(0.002), vec2(0.998))).rgb;
                    // Smooth inverse-ACES remap preserves sunlit vibrancy of palms, cliffs & boat without double-crushing
                    vec3 planarLinear = planarDisp / max(1.16 - planarDisp * 0.78, 0.22);
                    finalReflection = mix(reflectedSky, planarLinear, clamp(planarWeight * 0.90, 0.0, 0.92));
                }
            }

            // 6. True Screen-Space Snell Refraction & Physical Beer-Lambert RGB Depth Absorption
            float safeDepth = max(vDepth, 0.0);
            float NdotL = max(dot(N, L), 0.0);
            vec3 shallowScatter = mix(vec3(0.014, 0.56, 0.64), vec3(0.05, 0.26, 0.34), uStormFactor);
            vec3 deepScatter = mix(vec3(0.005, 0.065, 0.21), vec3(0.016, 0.055, 0.11), uStormFactor);
            float clarity = max(uWaterClarity, 0.20);

            float rawWaterDist = safeDepth;
            float refrWaterDist = safeDepth;
            vec3 waterBody;

            if (uHasSceneRefraction == 1) {
                vec2 screenUv = clamp(gl_FragCoord.xy * uInvViewport, vec2(0.001), vec2(0.999));
                float waterLinearZ = linearizeDepth(gl_FragCoord.z, uNearFar.x, uNearFar.y);
                float sceneLinearZ = linearizeDepth(texture(uSceneDepthTex, screenUv).r, uNearFar.x, uNearFar.y);
                rawWaterDist = max(sceneLinearZ - waterLinearZ, 0.0);

                // Snell refraction UV perturbation with above-water hull/rock/beach rejection (zero bleed!)
                float refrDistScale = clamp(rawWaterDist * 0.18, 0.0, 1.0);
                vec2 refrOffset = N.xz * (0.030 * refrDistScale / max(1.0 + camDist * 0.032, 1.0));
                vec2 refrUv = clamp(screenUv + refrOffset, vec2(0.002), vec2(0.998));
                float refrSceneZ = linearizeDepth(texture(uSceneDepthTex, refrUv).r, uNearFar.x, uNearFar.y);
                if (refrSceneZ < waterLinearZ - 0.02) {
                    refrUv = screenUv;
                    refrSceneZ = sceneLinearZ;
                }
                refrWaterDist = max(refrSceneZ - waterLinearZ, 0.0);

                // Decode scene color back to linear space to prevent double-tonemapping washout
                vec3 refrDisplay = texture(uSceneColorTex, refrUv).rgb;
                vec3 refrLinear = pow(max(refrDisplay, vec3(0.0001)), vec3(2.2));

                // Physical RGB Beer-Lambert. Jerlov types replace the artist clarity curve.
                vec3 absorptionCoeff = (uColorMode == 1)
                    ? uJerlovAbsorb
                    : (vec3(0.46, 0.14, 0.055) / clarity);
                vec3 transmittance = exp(-refrWaterDist * absorptionCoeff);
                float deepTurbidity = exp(-refrWaterDist * ((uMode == 0 ? 0.38 : 0.11) / clarity));

                float scatterMix = exp(-refrWaterDist * (0.28 / clarity));
                vec3 waterScatter = mix(deepScatter, shallowScatter, clamp(scatterMix, 0.0, 1.0));
                waterScatter *= (0.68 + 0.44 * NdotL);

                waterBody = mix(waterScatter, refrLinear * (0.94 + 0.12 * NdotL), transmittance * deepTurbidity);

                // Half-resolution-equivalent SSR: fixed step count, sky on a miss, off when uSsrSteps is 0.
                if (uSsrSteps > 0) {
                    vec3 rd = normalize(R);
                    vec3 marchPos = vWorldPos + rd * 0.6;
                    float stepLen = 0.85;
                    for (int s = 0; s < 24; s++) {
                        if (s >= uSsrSteps) break;
                        marchPos += rd * stepLen;
                        stepLen *= 1.15;
                        vec4 clip = uViewProj * vec4(marchPos, 1.0);
                        if (clip.w <= 0.05) break;
                        vec2 suv = clip.xy / clip.w * 0.5 + 0.5;
                        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) break;
                        float sceneZ = linearizeDepth(texture(uSceneDepthTex, suv).r, uNearFar.x, uNearFar.y);
                        float rayZ = linearizeDepth(clip.z / clip.w, uNearFar.x, uNearFar.y);
                        float gap = rayZ - sceneZ;
                        if (sceneZ > waterLinearZ + 0.15 && gap > 0.0 && gap < stepLen * 1.8) {
                            vec3 hit = texture(uSceneColorTex, suv).rgb;
                            float fade = 1.0 - float(s) / float(max(uSsrSteps, 1));
                            float roughFade = 1.0 - smoothstep(50.0, 200.0, camDist);
                            finalReflection = mix(finalReflection, hit, clamp(fade * roughFade, 0.0, 0.72));
                            break;
                        }
                    }
                }
            } else {
                float absorb = exp(-safeDepth * (0.34 / clarity));
                waterBody = mix(deepScatter, shallowScatter, clamp(absorb, 0.0, 1.0));
                if (uColorMode == 1) {
                    float path = safeDepth / max(dot(V, vec3(0.0, 1.0, 0.0)), 0.22);
                    waterBody *= exp(-uJerlovAbsorb * path);
                }
                waterBody *= (0.68 + 0.44 * NdotL);
                if (uMode == 1 && safeDepth < 6.5) {
                    float cShimmer = causticPattern(vWorldPos.xz * 0.58 + N.xz * 0.42, uTime);
                    waterBody += vec3(0.08, 0.44, 0.44) * cShimmer * absorb * uCausticIntensity * 0.36;
                }
            }

            // 7. Luminous Jade-Emerald Backlit Subsurface Scattering (SSS) through wave crests
            vec3 backLightDir = normalize(L + N * 0.46);
            float sssView = pow(clamp(dot(V, -backLightDir), 0.0001, 1.0), 2.6);
            float thinCrest = smoothstep(-0.06, 0.78, vWaveElev + 0.18 + fold0 * 0.32 + fold1 * 0.24);
            vec3 sssColor = mix(vec3(0.018, 0.78, 0.66), vec3(0.035, 0.46, 0.44), uStormFactor);
            waterBody += sssColor * (sssView * 0.90 + 0.22 * (1.0 - NdotV * 0.45)) * thinCrest * uSubsurfaceIntensity * (1.0 - uStormFactor * 0.20) * 0.60;

            vec3 color = mix(waterBody, finalReflection, fresnel);

            // 8. Slope-Variance (Toksvig) GGX Micro-Facet Sparkling Sun Path (HDR-boosted for Golden Hour Bloom)
            vec3 H = normalize(L + V);
            float NdotH = max(dot(N, H), 0.0001);
            float slopeVar = clamp(dot(microSlope, microSlope) * 0.14, 0.0, 0.075);
            float distBroaden = (1.0 - microFade) * 0.048;
            float ggxSharpAlpha = clamp(mix(0.026, 0.090, uStormFactor) + distBroaden + slopeVar, 0.022, 0.18);
            float ggxBroadAlpha = clamp(mix(0.125, 0.24, uStormFactor) + distBroaden * 0.5, 0.10, 0.30);

            float sunsetWarmth = (1.0 - smoothstep(0.08, 0.34, L.y)) * (1.0 - uStormFactor * 0.75);
            float sparkle = distributionGGX(NdotH, ggxSharpAlpha) * mix(0.014, 0.022, sunsetWarmth);
            float sheen = distributionGGX(NdotH, ggxBroadAlpha) * mix(0.019, 0.030, sunsetWarmth);
            float sunEnergy = (sparkle + sheen) * clamp(NdotL * 1.35 + 0.20, 0.0, 1.0) * (0.30 + 0.70 * fresnel + 0.24);
            vec3 sunTint = mix(mix(vec3(1.0, 0.96, 0.86), vec3(1.0, 0.64, 0.28), sunsetWarmth), vec3(0.62, 0.70, 0.78), uStormFactor);
            color += sunTint * min(sunEnergy, 5.6) * (1.0 - uStormFactor * 0.56);

            // 9. Two-Layer Aerated Ocean Foam (Submerged Turquoise Bubble Apron + Sunlit Micro-Bumped Whitecap Froth)
            vec2 flow1 = uWindDir * (uTime * (0.26 + uWindSpeed * 0.022));
            vec2 flow2 = perpWind * (uTime * 0.18);
            float lace = computeCellularBubbleLace(vWorldPos.xz, flow1, flow2, fineFade);

            // Wind-stretched Langmuir foam streaks aligned downwind
            vec2 windSpace = vec2(dot(vWorldPos.xz, uWindDir), dot(vWorldPos.xz, perpWind));
            vec2 streakUv = vec2(windSpace.x * 0.42 - uTime * (0.18 + uWindSpeed * 0.016), windSpace.y * 1.90);
            float streakLace = valueNoise(streakUv * 2.05) * 0.58 + valueNoise(streakUv * 4.65 + vec2(3.7, 1.9)) * 0.42;
            float combinedLace = mix(lace, streakLace, 0.36);

            // Breaking crest whitecaps + wispy trailing lace
            float temporalFold = max(fold0 * 0.94, fold1 * 0.86);
            float crestSignal = temporalFold + max(vWaveElev - 0.38, 0.0) * 0.055;
            float crestFoam;
            if (uUseWorldFields == 1) {
                vec2 foamUv = (vWorldPos.xz - uFoamOrigin) / max(uFoamWorldSize, 1.0);
                float worldFoam = 0.0;
                if (foamUv.x > 0.0 && foamUv.x < 1.0 && foamUv.y > 0.0 && foamUv.y < 1.0) {
                    worldFoam = texture(uFoamTex, foamUv).r;
                }
                crestFoam = clamp(worldFoam * (0.42 + 0.58 * combinedLace), 0.0, 1.0);
            } else {
                float foamCore = smoothstep(uFoamThreshold + 0.12, uFoamThreshold + 0.42, crestSignal + (lace - 0.52) * 0.24);
                float foamTrail = smoothstep(uFoamThreshold - 0.05, uFoamThreshold + 0.26, crestSignal * 0.88 + (combinedLace - 0.46) * 0.32)
                    * smoothstep(0.36, 0.70, combinedLace) * 0.58;
                crestFoam = clamp(max(foamCore, foamTrail), 0.0, 1.0);
            }

            // Drifting Kelvin V-wake & interactive ripple lace
            float propLace = smoothstep(0.22, 0.62, propWashFoam * (0.48 + lace * 1.18)) * 0.94;
            float armLace = smoothstep(0.24, 0.64, kelvinCrestFoam * (0.46 + lace * 1.16)) * 0.82;
            float rippleLace = smoothstep(0.22, 0.62, touchFoam * (0.52 + lace * 0.95)) * 0.66;
            float wakeFoam = clamp(max(propLace, max(armLace, rippleLace)), 0.0, 1.0);

            // Automatic pixel-exact contact foam wrapping every boulder, boat hull, buoy, crate & beach!
            float contactFoam = 0.0;
            if (uHasSceneRefraction == 1) {
                float contactDist = min(rawWaterDist, refrWaterDist);
                float contactPulse = 0.84 + 0.16 * sin(uTime * 3.4 - contactDist * 9.5 + lace * 3.2);
                float tightRing = 1.0 - smoothstep(0.0, 0.22, contactDist);
                float laceHalo = (1.0 - smoothstep(0.06, 0.66, contactDist)) * smoothstep(0.32, 0.68, combinedLace);
                contactFoam = clamp(max(tightRing * (0.76 + lace * 0.24), laceHalo * 0.80) * contactPulse, 0.0, 1.0);
            }

            // Dual-phase surging coastal swash + bathymetry-refracted breaking roller whitewater
            float shoreFoam = 0.0;
            if (uMode == 1) {
                float swashA = sin(safeDepth * 5.6 - uTime * 2.85 + lace * 1.5) * 0.5 + 0.5;
                float swashB = sin(safeDepth * 8.4 - uTime * 1.95 - streakLace * 1.8 + 2.1) * 0.5 + 0.5;
                float nearShore = 1.0 - smoothstep(0.02, 1.55, safeDepth);
                float edgeBand = 1.0 - smoothstep(0.0, 0.22, safeDepth);
                float breakerRoller = vShoreBreak * (0.62 + 0.52 * lace);
                float breakerBand = exp(-pow(max(abs(safeDepth - 0.86), 0.0001), 2.0) / 0.36) * swashA;
                float surgeSheet = nearShore * max(swashA * 0.92, swashB * 0.62) * smoothstep(0.26, 0.64, combinedLace);
                shoreFoam = clamp(max(max(edgeBand * (0.74 + lace * 0.30), breakerRoller), max(surgeSheet, breakerBand * smoothstep(0.28, 0.66, lace))), 0.0, 1.0);
            }

            float rawFoam = clamp(max(max(crestFoam, max(shoreFoam, contactFoam)), wakeFoam), 0.0, 1.0);

            // Layer 1: Submerged aerated turquoise bubble cloud apron surrounding every whitecap & wake
            float apronMask = smoothstep(0.08, 0.58, rawFoam) * (0.55 + 0.45 * combinedLace);
            vec3 apronCol = mix(vec3(0.18, 0.72, 0.76), vec3(0.30, 0.48, 0.54), uStormFactor);
            color = mix(color, apronCol * (0.72 + 0.34 * NdotL), apronMask * 0.48);

            // Layer 2: Sunlit thick frothy whitecap core with crevice self-shadow & crisp wet-bubble glint
            float foamCap = smoothstep(0.24, 0.80, rawFoam * (0.82 + 0.36 * lace));
            float foamCrevice = 0.84 + 0.16 * lace;
            vec3 foamSunCol = mix(mix(vec3(0.97, 0.99, 1.0), vec3(1.0, 0.86, 0.74), sunsetWarmth * 0.65), vec3(0.76, 0.82, 0.86), uStormFactor);
            vec3 foamShadowCol = mix(vec3(0.56, 0.70, 0.82), vec3(0.38, 0.46, 0.54), uStormFactor);
            vec3 foamShaded = mix(foamShadowCol, foamSunCol, clamp(0.34 + 0.72 * NdotL, 0.0, 1.0)) * foamCrevice;
            float foamSpec = pow(NdotH, 42.0) * 0.24 * (1.0 - uStormFactor * 0.65);
            color = mix(color, foamShaded + sunTint * foamSpec, foamCap * 0.94);

            float totalFoam = max(foamCap, apronMask * 0.42);

            // 10. Crisp Pushed-Back Horizon Fog matching SKY_FRAG seamlessly
            float fogAmt = 1.0 - exp(-pow(max(camDist * 0.0068, 0.0001), 2.0));
            vec3 horizonSky = computeSkyColor(normalize(vec3(vWorldPos.x - uCamPos.x, 0.03, vWorldPos.z - uCamPos.z)), L, uStormFactor);
            color = mix(color, horizonSky, clamp(fogAmt, 0.0, 1.0));

            // Seamless shoreline feathering when using screen-space refraction; full opaque refraction body
            float alpha = 1.0;
            if (uHasSceneRefraction == 1) {
                if (uMode == 1) {
                    float edgeFeather = smoothstep(0.0, 0.06, rawWaterDist);
                    alpha = clamp(max(edgeFeather, totalFoam * 0.92), 0.0, 1.0);
                } else {
                    alpha = 1.0;
                }
            } else if (uMode == 1) {
                float edgeFeather = smoothstep(-0.02, 0.16, vDepth);
                float depthOpacity = 1.0 - exp(-safeDepth * (0.70 / max(uWaterClarity, 0.24)));
                float surfaceAlpha = max(depthOpacity, max(fresnel * 0.86, totalFoam * 0.96));
                alpha = clamp(edgeFeather * max(surfaceAlpha, 0.34), 0.0, 1.0);
            }

            fragColor = vec4(acesToneMap(color * 1.16), alpha);
        }
    """

    // =========================================================================
    // 4. SOLID PROP, PATROL CRUISER GLASS, VOLCANIC ROCK & TANK SHADER
    // =========================================================================
    const val SOLID_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec3 aPos;
        layout(location = 1) in vec3 aNormal;

        uniform mat4 uModel;
        uniform mat4 uViewProj;

        out vec3 vWorldPos;
        out vec3 vNormal;
        out vec3 vLocalPos;

        void main() {
            vLocalPos = aPos;
            vec4 world = uModel * vec4(aPos, 1.0);
            vWorldPos = world.xyz;
            vNormal = normalize(mat3(uModel) * aNormal);
            gl_Position = uViewProj * world;
        }
    """

    val SOLID_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        in vec3 vWorldPos;
        in vec3 vNormal;
        in vec3 vLocalPos;
        out vec4 fragColor;

        uniform vec3 uCamPos;
        uniform vec3 uSunDir;
        uniform vec4 uColor;
        uniform vec3 uAccentColor;
        uniform int uPatternType; // 0=solid, 1=buoy stripes, 2=crate, 3=cruiser hull, 4=tank floor, 5=cabin glass, 6=volcanic rock, 7=emissive nav light
        uniform float uTime;
        uniform float uStormFactor;
        uniform int uClipMode;
        uniform int uCameraUnderwater;
        uniform sampler2D uNormTex0;
        uniform float uTileL0;
        uniform float uCausticIntensity;
        uniform float uWaterClarity;

        $GLSL_TONEMAP_COMMON
        $GLSL_NOISE_COMMON
        $GLSL_SKY_COMMON

        void main() {
            if (uClipMode == 1 && vWorldPos.y < -0.08) discard;

            vec3 N = normalize(vNormal);
            vec3 L = normalize(uSunDir);
            vec3 V = normalize(uCamPos - vWorldPos);
            vec3 H = normalize(L + V);

            if (uPatternType == 7) {
                fragColor = vec4(uColor.rgb, uColor.a);
                return;
            }

            vec3 base = uColor.rgb;
            float specPow = 36.0;
            float specStr = 0.38;

            if (uPatternType == 1) {
                float stripe = step(0.0, sin(vLocalPos.y * 10.5));
                base = mix(uColor.rgb, uAccentColor, stripe);
            } else if (uPatternType == 2) {
                float plank = smoothstep(0.04, 0.12, abs(fract(vLocalPos.y * 3.0 + 0.5) - 0.5));
                float border = step(0.41, max(abs(vLocalPos.x), abs(vLocalPos.z)));
                base = mix(uAccentColor, uColor.rgb * (0.82 + 0.18 * plank), 1.0 - border * 0.55);
            } else if (uPatternType == 3) {
                // Sleek cruiser hull: navy marine boot-stripe along waterline + crisp white topside + warm teak foredeck
                float bootStripe = smoothstep(0.02, 0.08, vLocalPos.y) * (1.0 - smoothstep(0.14, 0.20, vLocalPos.y));
                float teakDeck = smoothstep(0.75, 0.92, N.y) * smoothstep(0.36, 0.44, vLocalPos.y);
                vec3 hullCol = mix(vec3(0.06, 0.16, 0.28), uColor.rgb, smoothstep(0.04, 0.10, vLocalPos.y));
                hullCol = mix(hullCol, uAccentColor, bootStripe);
                base = mix(hullCol, vec3(0.76, 0.58, 0.36), teakDeck * 0.85);
                specPow = 72.0;
                specStr = 0.56;
            } else if (uPatternType == 4) {
                float c1 = abs(sin(vWorldPos.x * 2.4 + uTime * 1.4) * cos(vWorldPos.z * 2.4 - uTime * 1.1));
                float c2 = abs(sin(vWorldPos.x * 3.1 - uTime * 1.1) * cos(vWorldPos.z * 2.9 + uTime * 1.6));
                float caust = pow(clamp(1.0 - c1 * c2, 0.0001, 1.0), 4.0);
                base = base + vec3(0.16, 0.46, 0.58) * caust * 0.65;
            } else if (uPatternType == 5) {
                // Wheelhouse pilot cabin: white frame with glossy dark-tinted wraparound glass windows
                float windowBand = smoothstep(0.16, 0.22, vLocalPos.y) * (1.0 - smoothstep(0.42, 0.48, vLocalPos.y)) * step(N.y, 0.65);
                vec3 skyRefl = computeSkyColor(reflect(-V, N), L, uStormFactor);
                vec3 glassCol = mix(vec3(0.05, 0.11, 0.18), skyRefl, 0.52);
                base = mix(uColor.rgb, glassCol, windowBand);
                specPow = mix(48.0, 140.0, windowBand);
                specStr = mix(0.40, 0.95, windowBand);
            } else if (uPatternType == 6) {
                // Stratified coastal volcanic basalt boulder with crevice darkening, glossy wet splash zone & mossy top
                float grain = fbm2(vWorldPos.xz * 2.1 + vec2(vWorldPos.y * 1.6));
                float strata = sin(vWorldPos.y * 11.0 + grain * 4.2) * 0.5 + 0.5;
                float crevice = valueNoise(vWorldPos.xz * 7.5 + vWorldPos.y * 5.0);
                float wetBase = 1.0 - smoothstep(-0.1, 0.68, vWorldPos.y);
                float moss = smoothstep(0.58, 0.88, N.y) * smoothstep(0.40, 1.20, vWorldPos.y);
                vec3 basalt = mix(uColor.rgb * 0.62, uColor.rgb * 1.08, strata * 0.65 + crevice * 0.35);
                base = mix(basalt, uAccentColor, moss * 0.60);
                base *= mix(1.0, 0.52, wetBase);
                specPow = mix(24.0, 88.0, wetBase);
                specStr = mix(0.16, 0.54, wetBase);
            }

            float sunsetTint = (1.0 - smoothstep(0.08, 0.34, L.y)) * (1.0 - uStormFactor * 0.75);
            vec3 sunLightCol = mix(vec3(0.95, 0.94, 0.90), vec3(1.0, 0.62, 0.32), sunsetTint);
            float diff = max(dot(N, L), 0.0);
            float hemi = N.y * 0.5 + 0.5;
            vec3 ambient = mix(vec3(0.14, 0.24, 0.32), vec3(0.36, 0.48, 0.60), hemi) * (1.0 - uStormFactor * 0.35);
            float spec = pow(max(dot(N, H), 0.0001), specPow) * specStr;
            float fresnel = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 3.0);

            vec3 col = base * (ambient + sunLightCol * diff * 0.90) + sunLightCol * spec;

            // Live 3D FFT-warped RGB Chromatic Caustics projected onto submerged hulls, boulders, buoys & crates!
            if (uPatternType != 4 && vWorldPos.y < 0.04) {
                float subDepth = max(0.0, -vWorldPos.y);
                if (uCausticIntensity > 0.01) {
                    vec4 surfN = texture(uNormTex0, vWorldPos.xz / max(uTileL0, 1.0));
                    vec2 surfSlope = (surfN.rg * 2.0 - 1.0) * 1.45;
                    vec2 caustUv = vWorldPos.xz * 0.62 + vWorldPos.y * 0.18 + L.xz * subDepth * 0.28 + surfSlope * clamp(subDepth * 0.22, 0.05, 0.95);
                    vec2 disp = vec2(0.032, 0.016);
                    vec3 cRgb = vec3(
                        causticPattern(caustUv + disp, uTime * 1.08),
                        causticPattern(caustUv, uTime * 1.08),
                        causticPattern(caustUv - disp, uTime * 1.08)
                    );
                    float topFacing = clamp(N.y * 0.55 + 0.55, 0.15, 1.0);
                    float depthFade = exp(-subDepth * (0.28 / max(uWaterClarity, 0.22)));
                    col += cRgb * sunLightCol * uCausticIntensity * depthFade * topFacing * 0.72;
                }

                // Underwater Beer-Lambert body tint (gentler when camera itself is submerged so underwater hulls shine!)
                float attenRate = (uCameraUnderwater == 1) ? 0.42 : 1.55;
                float subAtten = exp(-subDepth * attenRate);
                col = mix(vec3(0.008, 0.12, 0.24), col, clamp(subAtten, 0.0, 1.0));
            }

            if (uCameraUnderwater == 1 && uPatternType != 4) {
                float camDist = length(vWorldPos - uCamPos);
                float uFog = 1.0 - exp(-camDist * (0.072 / max(uWaterClarity, 0.24)));
                vec3 underFogCol = mix(vec3(0.008, 0.14, 0.26), vec3(0.015, 0.28, 0.38), clamp(uWaterClarity * 0.85, 0.0, 1.0));
                col = mix(col, underFogCol, clamp(uFog, 0.0, 0.95));
            }

            if (uColor.a < 0.95) {
                col += vec3(0.45, 0.80, 0.98) * fresnel * 0.65;
            }
            fragColor = vec4(acesToneMap(col * 1.12), uColor.a);
        }
    """

    // =========================================================================
    // 5. INSTANCED 3D PBF FLUID SPHERE SHADER (Inspect Mode)
    // =========================================================================
    const val PBF_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec3 aPos;
        layout(location = 1) in vec3 aNormal;
        layout(location = 2) in vec4 aInstancePosFoam;

        uniform mat4 uViewProj;
        uniform float uParticleRadius;

        out vec3 vWorldPos;
        out vec3 vNormal;
        out float vFoam;
        out float vHeight;

        void main() {
            float r = uParticleRadius * (1.0 + aInstancePosFoam.w * 0.14);
            vec3 world = aInstancePosFoam.xyz + aPos * r;
            vWorldPos = world;
            vNormal = normalize(aNormal);
            vFoam = aInstancePosFoam.w;
            vHeight = aInstancePosFoam.y;
            gl_Position = uViewProj * vec4(world, 1.0);
        }
    """

    const val PBF_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        in vec3 vWorldPos;
        in vec3 vNormal;
        in float vFoam;
        in float vHeight;
        out vec4 fragColor;

        uniform vec3 uCamPos;
        uniform vec3 uSunDir;

        void main() {
            vec3 N = normalize(vNormal);
            vec3 L = normalize(uSunDir);
            vec3 V = normalize(uCamPos - vWorldPos);
            vec3 H = normalize(L + V);

            float diff = max(dot(N, L), 0.0);
            float fresnel = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 3.0);
            float spec = pow(max(dot(N, H), 0.0001), 64.0);

            vec3 deepAqua = vec3(0.03, 0.34, 0.64);
            vec3 shallowCyan = vec3(0.16, 0.78, 0.88);
            vec3 fluidBase = mix(deepAqua, shallowCyan, clamp(vHeight / 2.6, 0.0, 1.0));
            vec3 foamWhite = vec3(0.92, 0.98, 1.0);

            vec3 albedo = mix(fluidBase, foamWhite, smoothstep(0.18, 0.82, vFoam));
            vec3 col = albedo * (0.42 + 0.65 * diff) + vec3(0.55, 0.90, 1.0) * fresnel * 0.42 + vec3(1.0) * spec * 0.85;
            fragColor = vec4(col, 0.90);
        }
    """

    // =========================================================================
    // 6. VOLUMETRIC SEA SPRAY MIST & RAIN STREAK SHADER
    // =========================================================================
    const val PARTICLE_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec4 aPosSize; // xyz = pos, w = size
        layout(location = 1) in float aAlpha;

        uniform mat4 uViewProj;
        out float vAlpha;

        void main() {
            vAlpha = aAlpha;
            gl_Position = uViewProj * vec4(aPosSize.xyz, 1.0);
            float dist = max(gl_Position.w, 1.0);
            gl_PointSize = clamp(aPosSize.w * 210.0 / dist, 2.5, 34.0);
        }
    """

    val PARTICLE_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        in float vAlpha;
        out vec4 fragColor;

        uniform vec3 uColor;
        uniform int uIsRain;

        $GLSL_NOISE_COMMON

        void main() {
            vec2 c = gl_PointCoord - vec2(0.5);
            if (uIsRain == 1) {
                float streak = exp(-c.x * c.x * 65.0) * (1.0 - smoothstep(0.18, 0.5, abs(c.y)));
                if (streak < 0.05) discard;
                fragColor = vec4(uColor, streak * vAlpha);
            } else {
                float r2 = dot(c, c);
                if (r2 > 0.25) discard;
                float puff = valueNoise(gl_PointCoord * 4.5 + vec2(vAlpha * 3.0));
                float radial = pow(max(1.0 - r2 * 4.0, 0.0001), 1.6);
                float soft = radial * (0.58 + puff * 0.55);
                fragColor = vec4(uColor, clamp(soft * vAlpha, 0.0, 0.85));
            }
        }
    """

    // =========================================================================
    // 7. INSTANCED SUNLIT VOLUMETRIC SPRAY PLUMES & 3D RISING UNDERWATER BUBBLES
    // =========================================================================
    const val SPRAY_BILLBOARD_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec2 aQuadPos;      // [-1..1] billboard quad corners
        layout(location = 1) in vec4 aInstPosSize;  // xyz = world position, w = world radius (m)
        layout(location = 2) in vec4 aInstVelAlpha; // xyz = velocity, w = +alpha (spray) or -alpha (bubble)

        uniform mat4 uViewProj;
        uniform vec3 uCamRight;
        uniform vec3 uCamUp;
        uniform float uTime;

        out vec2 vUv;
        out vec3 vWorldPos;
        out float vSignedAlpha;
        out float vSeed;

        void main() {
            vec3 center = aInstPosSize.xyz;
            float size = aInstPosSize.w;
            vec3 vel = aInstVelAlpha.xyz;
            float signedAlpha = aInstVelAlpha.w;

            vec2 local = aQuadPos;
            vec3 worldPos;

            if (signedAlpha >= 0.0) {
                // Velocity-stretched billowing volumetric spray puff aligned to plume flight axis
                vec2 velProj = vec2(dot(vel, uCamRight), dot(vel, uCamUp));
                float speed2D = length(velProj);
                vec2 dir2D = (speed2D > 0.15) ? (velProj / speed2D) : vec2(0.0, 1.0);
                vec2 perp2D = vec2(-dir2D.y, dir2D.x);
                float stretch = 1.0 + clamp(speed2D * 0.16, 0.0, 0.72);
                vec2 stretched = perp2D * (local.x * size) + dir2D * (local.y * size * stretch);
                worldPos = center + uCamRight * stretched.x + uCamUp * stretched.y;
            } else {
                // Crisp spherical 3D rising underwater bubble
                worldPos = center + (uCamRight * local.x + uCamUp * local.y) * size;
            }

            vUv = local;
            vWorldPos = worldPos;
            vSignedAlpha = signedAlpha;
            vSeed = fract(sin(dot(center.xz, vec2(12.9898, 78.233))) * 43758.5453);
            gl_Position = uViewProj * vec4(worldPos, 1.0);
        }
    """

    val SPRAY_BILLBOARD_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        in vec2 vUv;
        in vec3 vWorldPos;
        in float vSignedAlpha;
        in float vSeed;
        out vec4 fragColor;

        uniform vec3 uCamPos;
        uniform vec3 uSunDir;
        uniform float uStormFactor;
        uniform float uTime;
        uniform sampler2D uSceneDepthTex;
        uniform int uHasDepth;
        uniform vec2 uInvViewport;
        uniform vec2 uNearFar;

        $GLSL_TONEMAP_COMMON
        $GLSL_NOISE_COMMON

        float linearizeDepth(float d, float nearP, float farP) {
            return (nearP * farP) / max(farP - d * (farP - nearP), 0.0001);
        }

        void main() {
            float r2 = dot(vUv, vUv);
            if (r2 > 1.0) discard;

            vec3 L = normalize(uSunDir);
            vec3 V = normalize(uCamPos - vWorldPos);

            // Soft-particle depth fade eliminates hard clipping seams against rocks, hulls & sand
            float softFade = 1.0;
            if (uHasDepth == 1) {
                vec2 screenUv = clamp(gl_FragCoord.xy * uInvViewport, vec2(0.001), vec2(0.999));
                float partZ = linearizeDepth(gl_FragCoord.z, uNearFar.x, uNearFar.y);
                float sceneZ = linearizeDepth(texture(uSceneDepthTex, screenUv).r, uNearFar.x, uNearFar.y);
                softFade = smoothstep(0.0, 0.45, max(sceneZ - partZ, 0.0));
            }

            if (vSignedAlpha < 0.0) {
                // 3D underwater buoyant bubble with crisp Fresnel turquoise rim & pinpoint sun glint
                float alphaBase = -vSignedAlpha;
                float r = sqrt(r2);
                float rim = smoothstep(0.32, 0.92, r) * (1.0 - smoothstep(0.92, 1.0, r));
                float glint = smoothstep(0.36, 0.02, length(vUv - vec2(-0.30, 0.32)));
                vec3 bubCol = vec3(0.42, 0.88, 0.96) * (0.55 + rim * 0.95) + vec3(0.96, 0.99, 1.0) * glint * 1.15;
                float bubAlpha = clamp((rim * 0.65 + glint * 0.85 + 0.10) * alphaBase * softFade, 0.0, 0.88);
                fragColor = vec4(acesToneMap(bubCol), bubAlpha);
                return;
            }

            // Sunlit volumetric sea-spray mist plume with billowing noise & warm backlit Mie rim
            vec2 noiseUv = vUv * 2.15 + vec2(vSeed * 17.3, -uTime * 0.45 + vSeed * 9.1);
            float n1 = valueNoise(noiseUv * 2.2);
            float n2 = valueNoise(noiseUv * 4.9 + vec2(5.2, 2.8));
            float cloud = n1 * 0.62 + n2 * 0.38;

            float radial = pow(max(1.0 - r2, 0.0001), 1.45);
            float density = radial * smoothstep(0.18, 0.82, cloud + radial * 0.45);
            if (density < 0.02) discard;

            float sunsetTint = (1.0 - smoothstep(0.08, 0.34, L.y)) * (1.0 - uStormFactor * 0.75);
            vec3 sunCol = mix(mix(vec3(1.0, 0.98, 0.93), vec3(1.0, 0.70, 0.38), sunsetTint), vec3(0.68, 0.74, 0.80), uStormFactor);
            vec3 shadowCol = mix(vec3(0.46, 0.62, 0.76), vec3(0.28, 0.34, 0.42), uStormFactor);

            // Pseudo-volumetric top-to-bottom sun gradient + forward-scattered backlit silver lining
            float topLit = clamp(vUv.y * 0.45 + 0.58 + (cloud - 0.5) * 0.32, 0.0, 1.0);
            float backLight = pow(clamp(dot(-V, L), 0.0001, 1.0), 3.0) * (1.0 - radial * 0.55) * (1.0 - uStormFactor * 0.65);
            vec3 col = mix(shadowCol, sunCol, topLit) + sunCol * backLight * 0.85;

            float alpha = clamp(density * vSignedAlpha * softFade * 0.84, 0.0, 0.86);
            fragColor = vec4(acesToneMap(col * 1.14), alpha);
        }
    """
}
